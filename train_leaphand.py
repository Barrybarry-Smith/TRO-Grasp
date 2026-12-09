"""Single-GPU TRO training with cached FK, local metrics, and resumable checkpoints."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset, DataLoader

from model.tro_graph import RobotGraph
from utils.hand_model import create_hand_model

ROOT = Path(__file__).resolve().parent


class LeapBatches(Dataset):
    """Same train split, sampling with replacement, and point augmentation as upstream.

    Only target poses, robot names and object points are consumed by RobotGraph.forward.
    Cache fixed target FK rather than recomputing unused initial poses/robot point clouds.
    """
    def __init__(self, cfg, split_name='train'):
        self.batch_size = cfg.batch_size
        assert split_name in ('train', 'validate')
        self.split_name = split_name
        assert list(cfg.robot_names) == ['leaphand']
        assert cfg.object_pc_type == 'random'
        split = json.loads((ROOT / cfg.split_path).read_text())
        train_objects, validation_objects = set(split['train']), set(split['validate'])
        assert train_objects.isdisjoint(validation_objects)
        data = torch.load(ROOT / cfg.dataset_path, map_location='cpu', weights_only=False)
        selected_objects = train_objects if split_name == 'train' else validation_objects
        self.metadata = [m for m in data['metadata'] if m[2] == 'leaphand' and m[1] in selected_objects]
        assert self.metadata and all(m[1] in selected_objects for m in self.metadata)
        self.objects = sorted({m[1] for m in self.metadata})
        self.summary = dict(total_grasps=len(data['metadata']),
                            train_grasps=sum(m[1] in train_objects for m in data['metadata']),
                            train_objects=len(train_objects), selected_split=split_name,
                            selected_grasps=len(self.metadata), selected_objects=len(self.objects),
                            validation_grasps=sum(m[1] in validation_objects for m in data['metadata']),
                            excluded_from_official_split=sum(m[1] not in train_objects | validation_objects for m in data['metadata']))
        hand = create_hand_model('leaphand', torch.device('cpu'))
        self.link_names = list(hand.links_pc)
        q = torch.stack([m[0] for m in self.metadata]).float()
        assert q.shape[1] == hand.dof
        # Batched FK has exactly the same link order as the upstream link point cloud dict.
        pose_chunks = []
        with torch.no_grad():
            for chunk in q.split(256):
                frames = hand.pk_chain.forward_kinematics(chunk)
                transforms = torch.stack([frames[n].get_matrix() for n in self.link_names], dim=1)
                rotations = Rotation.from_matrix(transforms[..., :3, :3].reshape(-1, 3, 3).numpy()).as_rotvec()
                rotations = torch.from_numpy(rotations).float().reshape(len(chunk), len(self.link_names), 3)
                pose_chunks.append(torch.cat([transforms[..., :3, 3], rotations], dim=-1))
        self.poses = torch.cat(pose_chunks)
        # Compare cached batched FK against the original single-grasp computation.
        for i in (0, len(q) // 2, len(q) - 1):
            _, original = hand.get_transformed_links_pc(q[i])
            expected_rot = torch.from_numpy(Rotation.from_matrix(original[:, :3, :3].numpy()).as_rotvec()).float()
            expected = torch.cat([original[:, :3, 3], expected_rot], dim=-1)
            torch.testing.assert_close(self.poses[i], expected, atol=1e-5, rtol=1e-5)
        self.pcs = {}
        for name in self.objects:
            group, obj = name.split('+')
            mesh = trimesh.load_mesh(ROOT / f'data/data_urdf/object/{group}/{obj}/{obj}.stl')
            self.pcs[name] = torch.from_numpy(mesh.sample(65536).astype(np.float32))
        print('DATASET ' + json.dumps(self.summary), flush=True)
        print('Cached FK matches original implementation; links=' + str(len(self.link_names)), flush=True)

    def __len__(self):
        return math.ceil(len(self.metadata) / self.batch_size)

    def __getitem__(self, index):
        if self.split_name == 'train':
            selected = torch.randint(len(self.metadata), (self.batch_size,))
        else:
            start = index * self.batch_size
            selected = torch.arange(start, min(start + self.batch_size, len(self.metadata)))
        clouds = []
        for index in selected.tolist():
            cloud = self.pcs[self.metadata[index][1]][torch.randperm(65536)[:512]]
            clouds.append(cloud + torch.randn_like(cloud) * 0.002)
        return dict(robot_name=['leaphand'] * len(selected),
                    object_pc=torch.stack(clouds), target_vec=self.poses[selected])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def atomic_save(state, path):
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temp)
    os.replace(temp, path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def scheduled_lr(train, completed_steps):
    """LR for the next update, indexed by optimizer updates since schedule origin."""
    s = train.schedule
    elapsed = completed_steps - s.origin_step
    assert elapsed >= 0 and s.total_steps > s.warmup_steps + s.hold_steps + 1
    if elapsed < s.warmup_steps:
        return float(s.start_lr + (train.lr - s.start_lr) * elapsed / s.warmup_steps)
    if elapsed < s.warmup_steps + s.hold_steps:
        return float(train.lr)
    progress = min(1., (elapsed - s.warmup_steps - s.hold_steps) /
                   (s.total_steps - 1 - s.warmup_steps - s.hold_steps))
    return float(s.min_lr + (train.lr - s.min_lr) * (1 + math.cos(math.pi * progress)) / 2)


@torch.no_grad()
def validate(model, dataset, out, step, seed):
    """Fixed held-out grasps, point draws, diffusion times/noise; restore train RNG."""
    before = rng_state()
    was_training = model.training
    try:
        seed_all(seed)
        model.eval()
        totals, count = {}, 0
        for index in range(len(dataset)):
            batch = dataset[index]
            batch['object_pc'] = batch['object_pc'].cuda()
            batch['target_vec'] = batch['target_vec'].cuda()
            losses = model(batch)
            size = len(batch['robot_name'])
            for name, value in losses.items():
                assert torch.isfinite(value), f'Nonfinite validation {name}'
                totals[name] = totals.get(name, 0.) + float(value) * size
            count += size
        assert count == len(dataset.metadata)
        record = dict(event='validation', step=step, grasps=count,
                      **{k: v/count for k, v in totals.items()})
        with (out / 'validation.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        return record
    finally:
        restore_rng(before)
        model.train(was_training)
        model.vqvae.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--benchmark-steps', type=int, default=0)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if args.batch_size:
        cfg.dataset.batch_size = args.batch_size
    out = ROOT / cfg.train.save_dir
    if not args.benchmark_steps:
        assert not (out / 'metrics.jsonl').exists() or cfg.train.resume_from, 'Use a fresh save_dir'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Set CUDA_VISIBLE_DEVICES to one GPU'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    seed_all(cfg.train.seed)
    dataset = LeapBatches(cfg.dataset)
    val_dataset = None
    if cfg.train.get('validation_interval_steps', 0) and not args.benchmark_steps:
        before = rng_state()
        seed_all(cfg.train.validation_seed)
        val_dataset = LeapBatches(cfg.dataset, split_name='validate')
        restore_rng(before)
    assert cfg.model.robot_links.leaphand == len(dataset.link_names)
    loader = DataLoader(dataset, batch_size=None, num_workers=cfg.dataset.num_workers,
                        pin_memory=True, persistent_workers=cfg.dataset.num_workers > 0,
                        worker_init_fn=worker_init,
                        **({'prefetch_factor': 2} if cfg.dataset.num_workers else {}))
    model = RobotGraph(**cfg.model).cuda()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=float(cfg.train.lr), fused=True)
    step_schedule = cfg.train.get('scheduler_type', 'step_lr') == 'warmup_hold_cosine'
    scheduler = None if step_schedule else torch.optim.lr_scheduler.StepLR(optimizer, cfg.train.lr_step, cfg.train.lr_gamma)
    start_epoch, step = 0, 0
    if cfg.train.resume_from:
        state = torch.load(cfg.train.resume_from, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model_state'])
        optimizer.load_state_dict(state['optimizer_state'])
        if scheduler is not None:
            scheduler.load_state_dict(state['scheduler_state'])
        start_epoch, step = state['epoch'], state.get('global_step', 0)
        if 'rng' in state:
            restore_rng(state['rng'])
        del state
    if step_schedule:
        assert cfg.train.schedule.origin_step <= step
        assert cfg.train.schedule.origin_step + cfg.train.schedule.total_steps == cfg.train.epochs * len(loader)
        for group in optimizer.param_groups:
            group['lr'] = scheduled_lr(cfg.train, step)
    model.train()
    model.vqvae.eval()  # Keep frozen encoder batch-norm statistics fixed too.
    if not args.benchmark_steps:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'ckpt').mkdir(exist_ok=True)
        OmegaConf.save(cfg, out / 'config.yaml')
        (out / 'dataset_summary.json').write_text(json.dumps(dataset.summary, indent=2))
        (out / 'pid').write_text(str(os.getpid()) + '\n')
        if val_dataset is not None:
            cache = out / 'validation_inputs.pt'
            if cache.exists():
                saved = torch.load(cache, map_location='cpu', weights_only=False)
                assert saved['object_names'] == [m[1] for m in val_dataset.metadata]
                torch.testing.assert_close(saved['poses'], val_dataset.poses)
                val_dataset.pcs = saved['point_banks']
            else:
                atomic_save(dict(point_banks=val_dataset.pcs, poses=val_dataset.poses,
                                 object_names=[m[1] for m in val_dataset.metadata]), cache)
    print(json.dumps(dict(event='ready', pid=os.getpid(), gpu=torch.cuda.get_device_name(),
                          batch_size=cfg.dataset.batch_size, steps_per_epoch=len(loader),
                          diffusion_examples_per_step=cfg.dataset.batch_size * cfg.model.N_t_training,
                          trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                          resume_from=cfg.train.resume_from, amp_bf16=cfg.model.amp_bf16,
                          start_epoch=start_epoch, global_step=step,
                          optimizer_state_entries=len(optimizer.state),
                          lr=optimizer.param_groups[0]['lr'],
                          scheduler_type=cfg.train.get('scheduler_type', 'step_lr'))), flush=True)
    if val_dataset is not None:
        validate(model, val_dataset, out, step, cfg.train.validation_seed)
    times, bench_losses = [], []
    torch.cuda.reset_peak_memory_stats()
    last = time.perf_counter()
    for epoch in range(start_epoch, cfg.train.epochs):
        epoch_start, epoch_loss = time.perf_counter(), 0.0
        for batch_id, batch in enumerate(loader):
            ready = time.perf_counter()
            batch['object_pc'] = batch['object_pc'].cuda(non_blocking=True)
            batch['target_vec'] = batch['target_vec'].cuda(non_blocking=True)
            if step_schedule:
                for group in optimizer.param_groups:
                    group['lr'] = scheduled_lr(cfg.train, step)
            optimizer.zero_grad(set_to_none=True)
            losses = model(batch)
            loss = losses['loss_total']
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            now = time.perf_counter()
            step += 1
            loss_value = float(loss.detach())
            epoch_loss += loss_value
            record = dict(event='step', epoch=epoch + 1, batch=batch_id + 1, step=step,
                          **{k: float(v.detach()) for k, v in losses.items()},
                          grad_norm=float(grad_norm), lr=optimizer.param_groups[0]['lr'],
                          seconds=now-last, data_wait_seconds=ready-last,
                          samples_per_second=cfg.dataset.batch_size/(now-last),
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            if args.benchmark_steps:
                times.append(now-last)
                bench_losses.append(loss_value)
                print(json.dumps(record), flush=True)
                if len(times) >= args.benchmark_steps:
                    steady = times[2:] or times
                    print('BENCHMARK ' + json.dumps(dict(batch_size=cfg.dataset.batch_size,
                          seconds_per_step=float(np.mean(steady)),
                          samples_per_second=cfg.dataset.batch_size/float(np.mean(steady)),
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                          finite_losses=bool(np.isfinite(bench_losses).all()))), flush=True)
                    return
            else:
                with (out / 'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(record)+'\n')
                if step == 1 or step % cfg.train.log_interval == 0:
                    print(json.dumps(record), flush=True)
                validation_origin = cfg.train.schedule.origin_step if step_schedule else 0
                if val_dataset is not None and (step - validation_origin) % cfg.train.validation_interval_steps == 0:
                    validate(model, val_dataset, out, step, cfg.train.validation_seed)
            last = time.perf_counter()
        if scheduler is not None:
            scheduler.step()
        print(json.dumps(dict(event='epoch', epoch=epoch+1, loss=epoch_loss/len(loader),
                              seconds=time.perf_counter()-epoch_start)), flush=True)
        if not args.benchmark_steps:
            state = dict(epoch=epoch+1, global_step=step, model_state=model.state_dict(),
                         optimizer_state=optimizer.state_dict(),
                         scheduler_state=(dict(kind='warmup_hold_cosine', global_step=step,
                                               schedule=OmegaConf.to_container(cfg.train.schedule, resolve=True))
                                          if step_schedule else scheduler.state_dict()),
                         config=OmegaConf.to_container(cfg, resolve=True),
                         rng=rng_state())
            atomic_save(state, out / 'ckpt/latest.pth')
            if (epoch+1) % cfg.train.save_interval == 0 or epoch+1 == cfg.train.epochs:
                atomic_save(state, out / f'ckpt/{epoch+1}.pth')
            print(f'Checkpoint saved: epoch {epoch+1}', flush=True)
            last = time.perf_counter()


if __name__ == '__main__':
    main()
