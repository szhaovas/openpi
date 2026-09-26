#!/usr/bin/env bash

ALGO=$1 # cma_mae / domain_randomization / cma_es
VLA_TYPE=$2 # pi0_fast / pi05 / openvla_oft
VLA_SERVER_URIs=(
  "0.0.0.0:8200" # space after each uri string
  "0.0.0.0:8201" # this script assumes ip to be local host
  # "0.0.0.0:8002" 
  # "0.0.0.0:8003" 
) # By default, the number of uris sets cfg.eval.task_eval.num_trials_per_sol
GPU_IDs=(0 0) # should have the same length as VLA_SERVER_URIs

# Build a deduplicated, order-preserving list of GPU ids for CUDA_VISIBLE_DEVICES
declare -A _seen_gpu
UNIQUE_GPU_IDS=()
for id in "${GPU_IDs[@]}"; do
  if [[ -z "${_seen_gpu[$id]}" ]]; then
    _seen_gpu[$id]=1
    UNIQUE_GPU_IDS+=("$id")
  fi
done
UNIQUE_GPU_CSV="$(IFS=,; echo "${UNIQUE_GPU_IDS[*]}")"

# Check if session exists
session_name="${ALGO}-${VLA_TYPE}-43"
if tmux has-session -t "=$session_name" 2>/dev/null; then
    echo "Session $session_name already exists. Attaching..."
    tmux attach-session -t "$session_name"
    exit 0
fi

# Create new session
tmux new-session -d -s "$session_name"

# Spawns a pane for running QD loop
case "$VLA_TYPE" in
    pi0_fast)
        tmux send-keys -t $session_name "
        export VLA_SERVER_URIs="$(IFS=,; echo "${VLA_SERVER_URIs[*]}")"
        export VLA_TYPE="$VLA_TYPE"
        uv run -m src.env_search envgen=$ALGO eval.measure_model.model_cfg.input_dim=2048
        " C-m
        ;;
    pi05 | pi05_jaco)
        tmux send-keys -t $session_name "
        export VLA_SERVER_URIs="$(IFS=,; echo "${VLA_SERVER_URIs[*]}")"
        export VLA_TYPE="$VLA_TYPE"
        uv run -m src.env_search envgen=$ALGO eval.measure_model.model_cfg.input_dim=1024
        " C-m
        ;;
    openvla_oft)
        tmux send-keys -t $session_name "
        export VLA_SERVER_URIs="$(IFS=,; echo "${VLA_SERVER_URIs[*]}")"
        export VLA_TYPE="$VLA_TYPE"
        uv run -m src.env_search envgen=$ALGO eval.measure_model.model_cfg.input_dim=4096
        " C-m
        ;;
    *)
        echo "Unknown VLA: $VLA_TYPE" >&2
        tmux kill-session -t "$session_name"
        exit 1
        ;;
esac

num_servers=${#VLA_SERVER_URIs[@]}
# Spawns num_servers panes each calling serve_policy.py with its own GPU
for server_id in $(seq 0 $((num_servers-1)))
do
  if ((server_id==0)); then
    tmux split-window -h -t "$session_name"
    tmux select-pane -t "$session_name:.1"
    send_to=1
  else
    tmux split-window -v -l 1 -t "$session_name:.1"
    # FIXME: This messes up pane order on the right side, so instead of pane1:port[1], pane2:port[2], ...,
    #   we get pane1:port[1], pane2:port[-1], pane3:port[-2], ..., since new panes always spawn below pane1
    #   instead of at the bottom
    send_to=2
  fi
  case "$VLA_TYPE" in
      pi0_fast)
          tmux send-keys -t "$session_name:0.$send_to" "
            cd openpi
            GIT_LFS_SKIP_SMUDGE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES="${GPU_IDs[$server_id]}" uv run scripts/serve_policy.py --env LIBERO --port "${VLA_SERVER_URIs[$server_id]##*:}" policy:checkpoint --policy.config pi0_fast_libero --policy.dir gs://openpi-assets/checkpoints/pi0_fast_libero
          " C-m
          ;;
      pi05)
          tmux send-keys -t "$session_name:0.$send_to" "
            cd openpi
            GIT_LFS_SKIP_SMUDGE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES="${GPU_IDs[$server_id]}" uv run scripts/serve_policy.py --env LIBERO --port "${VLA_SERVER_URIs[$server_id]##*:}" policy:checkpoint --policy.config pi05_libero --policy.dir gs://openpi-assets/checkpoints/pi05_libero
          " C-m
          ;;
      openvla_oft)
          tmux send-keys -t "$session_name:0.$send_to" "
            cd openvla_oft
            XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES="${GPU_IDs[$server_id]}" uv run -m vla_scripts.ws_vla_server --port "${VLA_SERVER_URIs[$server_id]##*:}"
          " C-m
          ;;
      pi05_jaco)
          tmux send-keys -t "$session_name:0.$send_to" "
            cd openpi
            GIT_LFS_SKIP_SMUDGE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES="${GPU_IDs[$server_id]}" uv run scripts/serve_policy.py --env LIBERO --port "${VLA_SERVER_URIs[$server_id]##*:}" policy:checkpoint --policy.config pi05_libero_custom_sim --policy.dir checkpoints/pi05_jaco_custom_sim
          " C-m
          ;;
      *)
          echo "Unknown VLA: $VLA_TYPE" >&2
          tmux kill-session -t "$session_name"
          exit 1
          ;;
  esac
done

# Make the server panes have equal height
RIGHT_HEIGHT=$(tmux display -p -t "$session_name:.0" '#{pane_height}')
RIGHT_PANE_HEIGHT=$((RIGHT_HEIGHT / num_servers))
for server_id in $(seq 1 $num_servers)
do
  tmux resize-pane -t "$session_name:0.$server_id" -y "$RIGHT_PANE_HEIGHT"
done

# Attach
tmux attach-session -t "$session_name"