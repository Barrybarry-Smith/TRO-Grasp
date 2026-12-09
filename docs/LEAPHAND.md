# LEAP Hand training, inference, evaluation, and visualization

## Checkpoint

Download [`leaphand_epoch500.pth`](https://drive.google.com/file/d/1aj4yr-9cL17w93BdbyYf27lRSbqHrlWP/view?usp=sharing)
and place it in the ignored `ckpt/` directory, next to `vqvae.ckpt` from the
checkpoints linked in the main README:

```text
ckpt/leaphand_epoch500.pth
ckpt/vqvae.ckpt
```

`leaphand_epoch500.pth` is the original full training checkpoint at epoch 500,
global step 19,000. It contains the model (including the frozen VQ-VAE), Adam
optimizer state, scheduler metadata, training configuration, and RNG state.
Its SHA-256 is:

```text
934790bd85029a82901574ec1db85333a7eeaf8e29319434ee935402d3982560
```

The separate `vqvae.ckpt` supports training a new TRO model from scratch.
Dataset files and generated outputs are not part of this repository.
Download and extract the dataset described in the main README into `data/`.

## Environments

Training and inference were run with Python 3.10, NumPy 2.2.6, and PyTorch 2.4.1 + CUDA 12.1.
Isaac Gym Preview 4 evaluation used a separate Python 3.8 environment with
PyTorch 2.4.0 + CUDA 12.4 and NumPy 1.23.5. Follow the main README for the upstream
dependencies and Isaac Gym installation. The evaluator imports Isaac Gym before
PyTorch in each simulation worker.

The full checkpoint contains NumPy RNG state as well as tensors, so its loader
needs a compatible NumPy version. The Isaac Gym evaluator loads generated grasp
files rather than the training checkpoint.

## Inference

Run from the repository root in the training/inference environment:

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORM_NAME=cpu \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
python infer_leaphand.py \
  --checkpoint ckpt/leaphand_epoch500.pth \
  --out evaluations/leaphand/generated \
  --samples 100 --ddim-steps 20 --seed 42
```

This generates 100 grasps for each of the ten validation objects, then performs
Pyroki IK. The LEAP PyTorch and Pyroki joint orders are explicitly mapped by name
and checked using forward kinematics. Use a new output directory for a new run.

## Isaac Gym evaluation

Activate the Isaac Gym environment, then run from the repository root:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MAX_JOBS=4 \
python evaluate_leaphand.py --run evaluations/leaphand
```

The evaluator creates a fresh process per object and writes `results.json`,
`results.csv`, and `vis.pt`. `--resume` reuses completed objects only after checking
their input grasps and controller fractions.

The protocol uses the repository's six sequential directional force tests in zero
gravity, with success defined as final object displacement at most 20 mm. It is
not a tabletop lift test. Friction, controller gains, collision assets, time steps,
and test forces retain the original evaluation settings.

### Selected controller fractions

`utils/controller.py:get_controller_fractions` selects:

```python
if robot_name == 'leaphand':
    return 0.0, 0.15  # outer, inner
else:
    return 0.25, 0.15
```

Outer fraction 0 starts the simulator directly at `predict_q`. Inner fraction
0.15 moves the position target 15% toward the joint limit chosen by the existing
closing-direction logic. Joint directions and exclusions are unchanged.

Forty-five fraction pairs were screened on the same 1,000 epoch-500 grasps. The
finalists were re-evaluated using the original batch size of 100 per object:

| Outer fraction | Inner fraction | Successes | Success rate |
|---:|---:|---:|---:|
| **0.0** | **0.15** | **902/1,000** | **90.2%** |
| 0.0 | 0.10 | 889/1,000 | 88.9% |
| 0.0 | 0.05 | 857/1,000 | 85.7% |
| 0.25 | 0.15 | 751/1,000 | 75.1% |

The original archived baseline was 74.4%; simulation reruns can change borderline
outcomes. These scores describe tuning on this fixed evaluation set, rather than
an independent test-set estimate. The default fractions were verified against the
evaluated targets on all 1,000 grasps. The five other supported hands retained
bitwise-identical controller outputs.

Explicit fractions can be evaluated in a separate output directory using
`--outer-fraction` and `--inner-fraction`. Copy that run's unchanged `generated/`
directory before evaluating it; existing results with other fractions cannot be
reused.

## Viser

Run in an environment containing Viser and the hand-model dependencies:

```bash
CUDA_VISIBLE_DEVICES="" python vis_leaphand.py \
  --run evaluations/leaphand --host 127.0.0.1 --port 8080
```

Open http://localhost:8080. The viewer includes `predict_q`, `outer_q`, and
`inner_q` as individual poses, an overlay, a side-by-side view, and a slider for
the commanded outer-to-inner motion. It also shows simulated outcomes and joint
angles. Controller poses use the fractions recorded with each evaluation.

Use repeatable `--compare-run PATH` arguments to load additional evaluations.
If multiple runs use the same checkpoint, give them distinct `label` fields in
their `results.json` files.

## Reproduce the training schedule

Both configurations use LEAP data, batch size 128, one GPU, cached target FK,
128-dimensional robot-link features, and BF16 autocast for the denoiser.

```bash
# Stage 1: train from scratch through epoch 300.
./run_leaphand.sh

# Stage 2: resume stage 1's epoch-300 checkpoint through epoch 500.
./run_leaphand.sh --config config/train_leaphand_to500.yaml
```

Stage 1 warms up to LR 2e-4, holds, then decays to 2e-5 over 11,400 steps.
Stage 2 restores Adam and continues at LR 2e-5 for another 7,600 steps.
The epoch-300 checkpoint required by stage 2 is created by stage 1; only the final
epoch-500 checkpoint is released.

The launcher uses the active environment's `python`; override `PYTHON_BIN` if
needed. Select a single device with `CUDA_VISIBLE_DEVICES`. For further training
from epoch 500, set `resume_from` to its checkpoint, increase `epochs`, and update
the schedule origin and duration to match the new step range.

## Source hygiene

`.gitignore` excludes datasets, weights, training outputs, evaluation outputs,
logs, caches, and archives. The repository contains reusable source files and
documentation; deployment services, machine-specific orchestration, and generated
experiment artifacts are excluded.
