"""Generate held-out LEAP grasps using the trained TRO model and original Pyroki IK objective."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxlie
import numpy as np
import torch
from omegaconf import OmegaConf

from model.tro_graph import RobotGraph
from utils.hand_model import create_hand_model
from utils.pyroki_ik_leaphand import PyrokiRetarget

ROOT = Path(__file__).resolve().parent


def cpu_tree(x):
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: cpu_tree(v) for k, v in x.items()}
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--ddim-steps', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--objects', nargs='*')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'generation_summary.json').exists(), 'Use a new output directory'
    checkpoint = ROOT / args.checkpoint
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(state['config'])
    cfg.model.mode = 'test'
    cfg.model.vqvae_pretrain = None  # Restored strictly from this training checkpoint.
    cfg.model.inference_config = {'inference_mode': 'unconditioned'}
    cfg.model.diffusion_config.ddim_steps = args.ddim_steps
    cfg.model.amp_bf16 = False
    cfg.dataset.batch_size = args.samples
    OmegaConf.save(cfg, out/'inference_config.yaml')
    model = RobotGraph(**cfg.model).cuda().eval()
    model.load_state_dict(state['model_state'], strict=True)
    del state
    hand = create_hand_model('leaphand', torch.device('cpu'))
    links = list(hand.links_pc)
    ik = PyrokiRetarget(str(ROOT/'data/data_urdf/robot/leaphand/leap_hand_right_extended.urdf'), links)
    pk_names = hand.pk_chain.get_joint_parameter_names()
    ik_names = list(ik.robot.joints.actuated_names)
    assert set(pk_names) == set(ik_names)
    to_ik = [pk_names.index(n) for n in ik_names]
    to_pk = [ik_names.index(n) for n in pk_names]
    solve = jax.jit(ik.solve_retarget)
    objects = sorted(json.loads((ROOT/'data/CMapDataset_filtered/split_train_validate_objects.json').read_text())['validate'])
    if args.objects:
        assert set(args.objects) <= set(objects)
        objects = args.objects
    manifest = dict(checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    samples_per_object=args.samples, objects=objects, seed=args.seed,
                    inference_mode='unconditioned', ddim_steps=args.ddim_steps, ddim_eta=cfg.model.diffusion_config.ddim_eta,
                    precision='float32/TF32', ik='Pyroki position/limit costs, 64 iterations, dense Cholesky',
                    pytorch_joint_order=pk_names, pyroki_joint_order=ik_names,
                    joint_order_mapping_verified=False, results=[])
    print('SETUP '+json.dumps(manifest), flush=True)
    for object_index, object_name in enumerate(objects):
        q0 = torch.stack([hand.get_initial_q() for _ in range(args.samples)])
        frames = hand.pk_chain.forward_kinematics(q0)
        initial_se3 = torch.stack([frames[n].get_matrix() for n in links], dim=1)
        initial_ik = jnp.asarray(q0.numpy()[:,to_ik])
        if object_index == 0:
            check_xyz = jaxlie.SE3(ik.robot.forward_kinematics(initial_ik)).translation()[:,ik.target_link_index]
            np.testing.assert_allclose(np.asarray(check_xyz), initial_se3[:,:,:3,3].numpy(), atol=1e-5)
            manifest['joint_order_mapping_verified'] = True
        group, obj = object_name.split('+')
        pc = torch.load(ROOT/f'data/PointCloud/object/{group}/{obj}.pt', map_location='cpu', weights_only=False)[:,:3].float()
        assert pc.shape == (512,3)
        pc = pc.unsqueeze(0).repeat(args.samples,1,1)
        batch = dict(robot_name='leaphand', object_name=object_name, initial_q=q0.cuda(),
                     initial_se3=initial_se3.cuda(), object_pc=pc.cuda(),
                     robot_links_pc=[hand.links_pc]*args.samples)
        torch.cuda.synchronize(); start = time.perf_counter()
        with torch.no_grad():
            transforms = model.inference(batch)
        torch.cuda.synchronize(); diffusion_time = time.perf_counter()-start
        assert 0 in transforms
        # The original process_transform keeps these 17 target-link translations unchanged.
        target = torch.stack([transforms[0][n][:,:3,3] for n in links],dim=1).cpu()
        start = time.perf_counter()
        predicted_ik = solve(initial_q=initial_ik, target_pos=jnp.asarray(target.numpy()))
        jax.block_until_ready(predicted_ik)
        ik_time = time.perf_counter()-start
        q = torch.from_numpy(np.array(predicted_ik)[:,to_pk]).float()
        assert torch.isfinite(q).all()
        fk = hand.pk_chain.forward_kinematics(q)
        fitted = torch.stack([fk[n].get_matrix()[:,:3,3] for n in links],dim=1)
        error = (fitted-target).norm(dim=-1).mean(dim=-1)
        lower,upper = hand.pk_chain.get_joint_limits()
        violation = torch.maximum(torch.tensor(lower)-q,q-torch.tensor(upper)).clamp_min(0).amax(dim=-1)
        result = dict(robot_name='leaphand',object_name=object_name, initial_q=q0,
                      initial_se3=initial_se3,predict_q=q,object_pc=pc,
                      predict_transform=cpu_tree(transforms), ik_mean_link_error_m=error,
                      ik_max_joint_limit_violation=violation)
        torch.save(result,out/f'{object_name}.pt')
        record = dict(object_name=object_name,grasps=len(q),diffusion_seconds=diffusion_time,
                      ik_seconds=ik_time,ik_includes_compilation=object_index==0,
                      mean_ik_link_error_m=float(error.mean()),max_joint_limit_violation=float(violation.max()))
        manifest['results'].append(record)
        (out/'generation_progress.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('GENERATED '+json.dumps(record),flush=True)
    manifest['total_grasps'] = sum(r['grasps'] for r in manifest['results'])
    (out/'generation_summary.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('GENERATION_COMPLETE '+str(manifest['total_grasps']),flush=True)


if __name__ == '__main__':
    main()
