## Installation
Please make sure you are not in a virtual environment before running this.
```bash
git clone --recurse-submodules https://github.com/szhaovas/openpi.git
cd openpi
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [tmux](https://github.com/tmux/tmux/wiki/Installing).

<!-- FIXME: Might have copyright issues with CPLEX -->
Download [CPLEX_Studio](https://drive.google.com/file/d/1Tktk-vV-HvyuSWAmTTHVikATFeqv5yL7/view?usp=sharing) and 
unzip to pwd.

```bash
# Install libero and qd dependencies
uv venv --python 3.10
uv pip sync requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113

# Install CPLEX_Studio
source .venv/bin/activate
python -m ensurepip
python CPLEX_Studio201/python/setup.py install
```

## Run QD search
```bash
./run_env_search.sh <envgen> <vla>
```
- \<envgen>: The environment generation algorithm. Currently can be `domain_randomization` / `cma_mae` / `cma_es`.
- \<vla>: The vla with which to collect rollouts. Currently can be `pi0_fast` / `pi05` / `openvla_oft`

Some additional fields at the top of `run_env_search.sh` that can be changed:
- `VLA_SERVER_URIs`: The IPs and ports on which to host VLA servers. The number 
 of rollouts is set to the number of URIs by default since we parallelize by 
 rollouts. If you only have access to a single GPU, set this as a single URI 
 (e.g. `0.0.0.0:8000`) and modify `<config.eval.task_eval.num_trials_per_sol>` 
 to the desired number of rollouts (in this case, rollouts will be run 
 sequentially).
- `GPU_IDs`: Defines the CUDA device IDs on which to host VLA servers. This 
should have the same length as `VLA_SERVER_URIs`.

QD search will save the finetuning dataset at `~/.cache/huggingface/lerobot/<envgen>`.

## Finetune (OpenPi)
Compute normalization stats:
```bash
cd openpi
uv run scripts/compute_norm_stats.py --config-name <vla>_libero_<envgen>
```
LoRa SFT:
```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run scripts/train.py <vla>_libero_<envgen> --exp-name=my_experiment --overwrite
```

## Finetune (OpenVLA)
LoRa SFT:
```bash
cd openvla_oft
source .venv/bin/activate
torchrun --standalone --nnodes 1 --nproc-per-node 1 vla_scripts/finetune.py \
  --vla_path openvla/openvla-7b \
  --data_root_dir ~/tensorflow_datasets/<envgen>/libero_spatial_no_noops/1.0.0 \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir checkpoints \
  --use_l1_regression True \
  --use_diffusion False \
  --use_film False \
  --num_images_in_input 2 \
  --use_proprio True \
  --batch_size 4 \
  --learning_rate 5e-4 \
  --num_steps_before_decay 100000 \
  --max_steps 20000 \
  --save_freq 10000 \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 32 \
  --wandb_entity "YOUR_WANDB_ENTITY" \
  --wandb_project "YOUR_WANDB_PROJECT" \
  --run_id_note <envgen> \
  --grad_accumulation_steps 4
```

## Visualization
Terminal 1:
```bash
uv run visualization.py
```
Terminal 2:
```bash
cd openpi
XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py --env LIBERO --port 8000 policy:checkpoint --policy.config <vla>_libero_<envgen> --policy.dir <your_finetuned_checkpoint>
```
<!-- CUDA_VISIBLE_DEVICES=1 uv run scripts/serve_policy.py --env LIBERO --port 8001 policy:checkpoint --policy.config pi0_fast_libero_cma_mae --policy.dir checkpoints/pi0_fast_libero_envgen/cma_mae/29999 -->

This will display an interactive archive heatmap at `localhost:8050`. You can view it in the browser and click on a cell to save rollouts of that cell's solution to `interactive_vids`. If you are on ssh, you can also configure port forwarding to view and interact with heatmap on your own computer.

## Real-robot pi05 server that returns and saves embeddings
`scripts/http_serve_policy.py` is an edited copy of the real-Jaco HTTP server in the `openpi` submodule
(`HenryChen4/openpi`, branch `real`, `scripts/http_serve_policy.py`). The policy and the action conversion are
unchanged. Changes:
- the `/infer` response always also returns `embedding`, the `(1024,)` pi05 embedding of the query (clients that
  only read `actions` keep working);
- an 8-d `state` (eef position, rotation vector, 2 finger joints: the openpi LIBERO layout the
  `pi05_libero_custom_sim` checkpoint was trained on) is passed to the policy unchanged; a 10-d state is still
  converted by `jaco_real2sim_state_conversion`;
- with `--save-dir`, every request is also saved to disk on the server (below); without it nothing is saved.

Run it from the `openpi` submodule so `uv run` uses its environment (only this submodule is needed):
```bash
git submodule update --init openpi
cd openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync --no-install-package av
# The submodule's uv.lock pins av 14.4.0, for which PyPI's index now lists only the source tarball, and building
# it needs FFmpeg 7 headers. The prebuilt wheel (Python 3.11, x86_64 Linux) still downloads by direct URL:
uv pip install https://files.pythonhosted.org/packages/f8/9a/8ffabfcafb42154b4b3a67d63f9b69e68fa8c34cb39ddd5cb813dd049ed4/av-14.4.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
git checkout uv.lock  # uv sync re-locks the stale lockfile (robosuite source); keep the submodule clean
# --no-sync: a plain `uv run` would re-sync, retry the av source build and fail
XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 uv run --no-sync ../scripts/http_serve_policy.py \
  --policy-dir /path/to/checkpoint --policy-config pi05_libero_custom_sim --port 8030 --save-dir ../real_rollouts
```
Drop `--save-dir ../real_rollouts` to only return embeddings without saving. `GET /health` reports the absolute
save directory (`null` when not saving).

When saving, the client adds an optional `episode_name` (any string, default `"no_episode"`) to each `/infer` request;
requests with the same name form one trajectory. Each request is written as
`<save-dir>/<episode_name>/step_XXXX.npz` (characters outside `[A-Za-z0-9._-]` in the name become `_`), holding

| key | contents |
| --- | --- |
| `embedding` | `(1024,)` float32 pi05 hidden state (pre `action_out_proj`, zero-noise pass, first action position) |
| `real_state`, `sim_state` | robot state as sent, and as passed to the policy |
| `sim_actions`, `real_actions` | `(H, 7)` action chunk as predicted, and as converted and returned to the robot |
| `image_0`, `image_1` | received camera images (uint8; `image_1` only if a wrist image was sent) |
| `prompt`, `episode_name`, `step`, `timestamp` | request metadata |

plus `<save-dir>/<episode_name>/metadata.json` (original name, policy config/checkpoint, start time). Steps
continue from existing files, so restarting the server appends to an episode instead of overwriting it. The
server cannot know task success; record it separately per `episode_name`.

## Real-world test environments
`real_world_envs/` holds the 10 sim environments picked for the real-world experiment (5 per task, from the
Jaco sim run `jaco-dr-s008-k25`, sigma 0.08): ones where PREDICT predicted the success rate well and counting did
not. Open `real_world_envs/index.html` in a browser (no server needed) for a table plus, per environment, a
top-down layout, the first camera frame, and one sample success and failure video. The same data:
- `environments.csv`: one row per environment: task, prompt, sim success (k/25), the 9 coordinates that vary
  (bowl 1 = the target bowl in both tasks, bowl 2, plate xy, gripper start xyz) in metres, in the sim world frame
  and, in the `_base` columns, relative to the robot base (sim world minus base `(0, 0.45, 0.91)`, same axes),
  plus PREDICT's K=1 prediction and each method's mean error against the other 25-K rollouts;
- `environments.json`: the full 36-d parameter vectors (`parameter_names` gives the order) in Q-DEG's
  environment-set format, to replay them in the sim;
- `task{t}_env{id}/`: `layout.png`, `initial.png`, `success.mp4`, `failure.mp4`.
