import collections
import dataclasses
import logging
import math
import pathlib
from typing import Optional
import sys
import os

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent) + "/LIBERO-PRO")
print(str(pathlib.Path(__file__).resolve().parent))
import imageio
from libero.libero import benchmark
import perturbation
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from dask.distributed import Client, LocalCluster, as_completed
from src.vla_client.websocket_client_policy import WebsocketClientPolicy
import tqdm
import tyro
import json
import yaml


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    vla_server_uris: list[str] = dataclasses.field(
        default_factory=lambda: [
            "0.0.0.0:8208",
            "0.0.0.0:8209",
            "0.0.0.0:8210",
            "0.0.0.0:8211"
        ]
    )
    resize_size: int = 224
    replan_steps: int = 5

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    logging_dir: str = "pi0fast_base2"  # Directory to save logs and videos

    seed: int = 7  # Random Seed (for reproducibility)
    
    evaluation_config_path: str = "LIBERO-PRO/evaluation_config.yaml"

    use_swap: bool = True
    use_object: bool = False
    use_language: bool = False
    use_task: bool = False
    use_environment: bool = False


def eval_libero(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    with open(args.evaluation_config_path, "r", encoding="utf-8") as f:
        evaluation_cfg = yaml.safe_load(f)
    
    evaluation_cfg["bddl_files_path"] = evaluation_cfg.get("bddl_files_path", "") + "/" + args.task_suite_name
    evaluation_cfg["task_suite_name"] = args.task_suite_name

    use_swap = args.use_swap
    use_object = args.use_object
    use_language = args.use_language
    use_task = args.use_task
    use_environment = args.use_environment

    evaluation_cfg["use_swap"] = use_swap
    evaluation_cfg["use_object"] = use_object
    evaluation_cfg["use_language"] = use_language
    evaluation_cfg["use_task"] = use_task
    evaluation_cfg["use_environment"] = use_environment

    # Step 1: Check if only one of the use_xxx flags is True
    if sum([use_swap, use_object, use_language, use_task, use_environment]) > 1:
        # If more than one flag is True, use the temp environment
        bddl_file_path = evaluation_cfg.get("bddl_files_path", "") + args.task_suite_name + "_temp/"

        init_file_path = evaluation_cfg.get("init_file_dir", "") + args.task_suite_name + "_temp/"

        # Check if the directories exist and the log.txt file contents match
        if not os.path.exists(bddl_file_path) or not os.path.exists(init_file_path):
            # If directories don't exist, create them and the log.txt file
            os.makedirs(init_file_path, exist_ok=True)
            os.makedirs(bddl_file_path, exist_ok=True)

            # Create the log.txt dynamically based on current flag values
            log_content = f"{use_swap},{use_object},{use_language},{use_task},{use_environment}"
            with open(os.path.join(bddl_file_path, "log.txt"), "w") as log_file:
                log_file.write(log_content)  # Write the dynamic state to the log file

            perturbation.create_env(configs=evaluation_cfg)
        else:
            # If directories exist, check the contents of the log.txt file
            with open(os.path.join(bddl_file_path, "log.txt"), "r") as log_file:
                log_contents = log_file.read().strip()

            # Define the expected log content based on the current flags
            expected_log = f"{use_swap},{use_object},{use_language},{use_task},{use_environment}"

            # If the log contents don't match, clean up and recreate the environment
            if log_contents != expected_log:
                # Remove existing files in both directories
                for folder in [bddl_file_path, init_file_path]:
                    for root, dirs, files in os.walk(folder, topdown=False):
                        for name in files:
                            os.remove(os.path.join(root, name))
                        for name in dirs:
                            os.rmdir(os.path.join(root, name))
                # Create the environment again
                os.makedirs(init_file_path, exist_ok=True)
                os.makedirs(bddl_file_path, exist_ok=True)

                # Write the updated log content based on current flags
                with open(os.path.join(bddl_file_path, "log.txt"), "w") as log_file:
                    log_file.write(expected_log)  # Write the updated log

                perturbation.create_env(configs=evaluation_cfg)

        # Update task_suite_name with "_temp" suffix
        args.task_suite_name = args.task_suite_name + "_temp"

    # Step 2: Handle the case when only one use_xxx flag is True
    else:
        if use_swap:
            perturb_key = "use_swap"
        elif use_object:
            perturb_key = "use_object"
        elif use_language:
            perturb_key = "use_language"
        elif use_task:
            perturb_key = "use_task"
        elif use_environment:
            perturb_key = "use_environment"
        else:
            perturb_key = "none"

        if perturb_key != "none":
            init_file_path = evaluation_cfg.get("init_file_dir", "") + args.task_suite_name + "_" + evaluation_cfg.get(
                "perturbation_mapping", {}).get(perturb_key, "")
            
            if not os.path.exists(init_file_path):
                perturbation.create_env(configs=evaluation_cfg)

            args.task_suite_name = args.task_suite_name + "_" + evaluation_cfg.get("perturbation_mapping", {}).get(perturb_key, "")

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    logging_dir = pathlib.Path(args.logging_dir)
    logging_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = logging_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    progress_file = logging_dir / "progress.json"
    progress_results = []

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    elif args.task_suite_name == "libero_goal_temp":
        max_steps = 300
    elif args.task_suite_name == "libero_spatial_temp":
        max_steps = 220
    elif args.task_suite_name == "libero_10_temp":
        max_steps = 520
    elif args.task_suite_name == "libero_object_temp":
        max_steps = 280
    elif args.task_suite_name == "libero_goal_lan":
        max_steps = 300
    elif args.task_suite_name == "libero_spatial_lan":
        max_steps = 220
    elif args.task_suite_name == "libero_10_lan":
        max_steps = 520
    elif args.task_suite_name == "libero_object_lan":
        max_steps = 280
    elif args.task_suite_name == "libero_goal_object":
        max_steps = 300
    elif args.task_suite_name == "libero_spatial_object":
        max_steps = 220
    elif args.task_suite_name == "libero_10_object":
        max_steps = 520
    elif args.task_suite_name == "libero_object_object":
        max_steps = 280
    elif args.task_suite_name == "libero_goal_swap":
        max_steps = 300
    elif args.task_suite_name == "libero_spatial_swap":
        max_steps = 220
    elif args.task_suite_name == "libero_10_swap":
        max_steps = 520
    elif args.task_suite_name == "libero_object_swap":
        max_steps = 280
    elif args.task_suite_name == "libero_goal_task":
        max_steps = 300
    elif args.task_suite_name == "libero_spatial_task": 
        max_steps = 220
    elif args.task_suite_name == "libero_10_task":
        max_steps = 520
    elif args.task_suite_name == "libero_object_task":
        max_steps = 280
    elif args.task_suite_name == "libero_goal_env":
        max_steps = 300
    elif args.task_suite_name == "libero_spatial_env":
        max_steps = 220
    elif args.task_suite_name == "libero_10_env":
        max_steps = 520
    elif args.task_suite_name == "libero_object_env":
        max_steps = 280
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    if not args.vla_server_uris:
        raise ValueError("Args.vla_server_uris must contain at least one server URI.")

    # Initialize Dask cluster and schedule one future per trial.
    cluster = LocalCluster(n_workers=len(args.vla_server_uris), threads_per_worker=1)
    dask_client = Client(cluster)

    futures = []
    for task_id in range(num_tasks_in_suite):
        for episode_idx in range(args.num_trials_per_task):
            uri = args.vla_server_uris[(task_id * args.num_trials_per_task + episode_idx) % len(args.vla_server_uris)]
            futures.append(
                dask_client.submit(
                    _evaluate_trial,
                    task_id,
                    episode_idx,
                    args.task_suite_name,
                    uri,
                    args.seed,
                    args.num_steps_wait,
                    args.replan_steps,
                    max_steps,
                    str(logging_dir),
                    pure=False,
                )
            )

    total_trials = 0
    total_successes = 0
    for future in tqdm.tqdm(as_completed(futures), total=len(futures)):
        trial_result = future.result()
        progress_results.append(trial_result)
        total_trials += 1
        total_successes += int(trial_result["success"])
        _save_progress(progress_file, {
            "task_suite_name": args.task_suite_name,
            "num_tasks_in_suite": num_tasks_in_suite,
            "num_trials_per_task": args.num_trials_per_task,
            "logging_dir": str(logging_dir),
            "trial_results": progress_results,
            "total_successes": total_successes,
        })
        logging.info(
            f"Average success rate so far: {total_successes / total_trials * 100:.1f}% "
            f"({total_successes}/{total_trials})"
        )

    dask_client.close()
    cluster.close()
    logging.info(f"Total success rate: {float(total_successes) / float(total_trials)}")
    logging.info(f"Total trials: {total_trials}")


def _save_progress(progress_file, progress):
    with pathlib.Path(progress_file).open("w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)
        f.write("\n")


def _evaluate_trial(
    task_id,
    episode_idx,
    task_suite_name,
    vla_server_uri,
    seed,
    num_steps_wait,
    replan_steps,
    max_steps,
    logging_dir,
):
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_suite_name]()
    task = task_suite.get_task(task_id)
    initial_states = task_suite.get_task_init_states(task_id)
    if episode_idx >= len(initial_states):
        raise ValueError(
            f"Requested episode_idx {episode_idx} but only {len(initial_states)} initial states available for task_id={task_id}."
        )

    env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, seed)
    env.reset()
    action_plan = collections.deque()
    obs = env.set_init_state(initial_states[episode_idx])
    t = 0
    replay_images = []
    done = False

    host, port_str = vla_server_uri.split(":", 1)
    port = int(port_str)
    client = WebsocketClientPolicy(host, port)

    while t < max_steps + num_steps_wait:
        try:
            if t < num_steps_wait:
                obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            replay_images.append(img)

            if not action_plan:
                element = {
                    "observation/image": img,
                    "observation/wrist_image": wrist_img,
                    "observation/state": np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            _quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    ),
                    "prompt": str(task_description),
                }
                action_chunk = client.infer(element)["actions"]
                assert (
                    len(action_chunk) >= replan_steps
                ), f"We want to replan every {replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                action_plan.extend(action_chunk[:replan_steps])

            action = action_plan.popleft()
            obs, reward, done, info = env.step(action.tolist())
            if done:
                break
            t += 1

        except Exception as e:
            logging.error(f"Caught exception in task {task_id} episode {episode_idx}: {e}")
            break

    suffix = "success" if done else "failure"
    task_segment = task_description.replace(" ", "_")
    video_dir = pathlib.Path(logging_dir) / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_path = video_dir / f"rollout_{task_segment}_{task_id}_{episode_idx}_{suffix}.mp4"
    imageio.mimwrite(
        video_path,
        [np.asarray(x) for x in replay_images],
        fps=10,
    )

    return {
        "task_id": task_id,
        "task_name": task.name,
        "episode_idx": episode_idx,
        "video_path": str(video_path),
        "success": bool(done),
    }


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
