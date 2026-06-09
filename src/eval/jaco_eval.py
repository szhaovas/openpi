"""Evaluator for custom Jaco environments"""

import collections
import logging
import math
from enum import Enum
from functools import partial
from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray
from robosuite.utils.transform_utils import (
    axisangle2quat,
    mat2pose,
    pose2mat,
    quat2axisangle,
)

from src.dataset_utils import Trajectory
from src.vla_client.websocket_client_policy import WebsocketClientPolicy

from .libero_eval import LiberoEval

jaco_base_pose = np.array(
    [
        0,
        -0.45,
        0.91,  # copied from env.robots[0].base_pos
        0.0,
        0.0,
        1.0,
        0.0,  # copied from env.robots[0].base_ori
    ]
)  # jaco pose in world frame

open_gripper_state = np.array([1.51, 0.93, 1.51, 0.93])
close_gripper_state = np.array([0.02, -0.83, 0.02, -0.83])

logger = logging.getLogger(__name__)


class EvalMode(Enum):
    sim = 0  # VLA is trained in sim data; evaluates in sim
    real2sim = 1  # VLA is trained in real data; evaluates in sim
    sim2real = 2  # VLA is trained in sim data; evaluates in real


class JacoEval(LiberoEval):
    task_suite = "custom"

    def __init__(self, *args, eval_mode: EvalMode = EvalMode.sim, **kwargs):
        super().__init__(*args, **kwargs)
        self._eval_mode = eval_mode

    @property
    def eval_mode(self):
        return self._eval_mode

    @staticmethod
    def get_default_env_params(task_id: int = 0) -> Tuple[List[float], str]:
        # For now ``env_params`` consists of:
        #   [
        #       akita_black_bowl_1_x, akita_black_bowl_1_y,
        #       akita_black_bowl_2_x, akita_black_bowl_2_y,
        #       plate_1_x, plate_1_y,
        #       light_x, light_y, light_z
        #       camera_x, camera_y, camera_z,
        #       table_r, table_g, table_b,
        #       camera_r1, camera_r2, camera_r3,
        #       light_spec_r, light_spec_g, light_spec_b,
        #   ]

        bowl_starting_xy = [
            [0.1, -0.05, -0.31, -0.11],
            [-0.31, -0.11, 0.1, -0.05],
        ]

        jaco_custom_prompts = [
            "pick up the black bowl from table center and place it on the plate",
            "pick up the black bowl next to the plate and place it on the plate",
        ]

        return (
            bowl_starting_xy[task_id]
            + [
                -0.25,
                0.0,
                1.0,
                1.0,
                4.0,
                0.76,
                -0.45,
                1.83,
                0.5,
                0.5,
                0.5,
                0.0,
                0.0,
                0.0,
                0.3,
                0.3,
                0.3,
            ],
            jaco_custom_prompts[task_id],
        )

    def evaluate_single(
        self, solution: np.ndarray, task_id: int
    ) -> Tuple[
        np.ndarray, float, NDArray[np.floating], List[Trajectory], np.floating
    ]:
        """Exactly the same as LiberoEval.evaluate_single. Only needed to invoke
        modified rollout"""
        if self.eval_mode is EvalMode.sim:
            return super().evaluate_single(solution=solution, task_id=task_id)

        env = self._eval_stubs[task_id](env_params=solution)
        obs = env.reset()
        repaired_solution = env.env.env_params.copy()

        if obs is None:
            logger.warning(
                "Failed to repair environment, skipping evaluation..."
            )
            # Dummy feedbacks; we later filter out obj<0 so what we return
            # doesn't matter.
            return (
                solution.copy(),
                -1,
                np.array([0]),
                [
                    Trajectory(success=False)
                    for _ in range(self.num_trials_per_sol)
                ],
                0,
            )

        spread, similarity = env.env.compute_spread_similarity()

        success_rate = 0
        trajectories = []
        if self._dask_client is not None:
            futures = [
                self._dask_client.submit(
                    real2simrollout,
                    env_params=repaired_solution,
                    vla_server_uri=self.vla_server_uris[trial_id],
                    eval_stub=self._eval_stubs[task_id],
                    prompt=self.get_default_env_params(task_id)[1],
                    max_steps=self.max_steps,
                    num_steps_wait=self.num_steps_wait,
                    replan_steps=self.replan_steps,
                    seed=self._seed + trial_id,
                    pure=False,
                )
                for trial_id in range(self.num_trials_per_sol)
            ]
            results = self._dask_client.gather(futures)

            for succ, traj in results:
                success_rate += succ / self.num_trials_per_sol
                trajectories.append(traj)
        else:
            for trial_id in range(self.num_trials_per_sol):
                succ, traj = real2simrollout(
                    env_params=repaired_solution,
                    vla_server_uri=self.vla_server_uris[0],
                    eval_stub=self._eval_stubs[task_id],
                    prompt=self.get_default_env_params(task_id)[1],
                    max_steps=self.max_steps,
                    num_steps_wait=self.num_steps_wait,
                    replan_steps=self.replan_steps,
                    seed=self._seed + trial_id,
                )

                success_rate += succ / self.num_trials_per_sol
                trajectories.append(traj)

        if self.objective_func == "success_rate":
            objective = success_rate
        elif self.objective_func == "entropy":
            # Maximizes entropy as objective, i.e. we want more uncertain success rates
            success_rate = np.clip(success_rate, 1e-6, 1 - 1e-6)
            entropy = -success_rate * math.log2(success_rate) - (
                1 - success_rate
            ) * math.log2(1 - success_rate)
            objective = 0 if success_rate == 0 else entropy
        elif self.objective_func == "adversarial":
            objective = 0 if success_rate == 0 else 1 - success_rate
        else:
            raise RuntimeError

        if self.measure_func is None:
            measures = np.random.rand(1)
        elif self.measure_func == "spread_similarity":
            measures = np.array([spread, similarity])
        elif self.measure_func == "policy_embedding":
            measures = self._measure_model.compute_measures(trajectories)
            # Average embeddings across all rollouts on this solution
            measures = np.mean(measures, axis=0)
        else:
            raise RuntimeError

        return (
            repaired_solution,
            objective,
            measures,
            trajectories,
            np.linalg.norm(repaired_solution - solution),
        )


def jaco_real2sim_action_conversion(action: np.ndarray) -> np.ndarray:
    """
    For evaluating VLA trained with real-world data in sim.
        - sim actions are in world frame
        - actions in real-world data are in jaco frame
    Converts actions from jaco frame to world frame so the actions output
    by VLA are executed correctly in sim.
    """
    world_jaco_rot = pose2mat((jaco_base_pose[:3], jaco_base_pose[3:7]))[:3, :3]

    assert (
        action.shape[0] == 7
    ), "action array should consist of [dx,dy,dz,rx,ry,rz,g]"
    # real: jaco frame
    # sim: world frame
    # real2sim: T_{WJ} @ w_{J}

    return np.concatenate(
        (
            20 * (world_jaco_rot @ action[:3]),
            20 * (world_jaco_rot @ action[3:6]),
            [action[6]],
        )
    )


def jaco_sim2real_state_conversion(state: np.ndarray) -> np.ndarray:
    """
    For evaluating VLA trained with real-world data in sim.
        - sim states are in world frame
        - states in real-world data are in jaco frame
    Converts states from world frame to jaco frame so VLA sees states in
    its familar frame.
    """
    jaco_world = np.linalg.inv(
        pose2mat((jaco_base_pose[:3], jaco_base_pose[3:7]))
    )

    assert (
        state.shape[0] == 10
    ), "state array should consist of [x,y,z,ax,ay,az,lfj1,lfj2,rfj1,rfj2]"
    # sim: world frame
    # real: jaco frame
    # sim2real: T_{JW} @ w_{W}
    jaco_frame_pose = np.concatenate(
        mat2pose(jaco_world @ pose2mat((state[:3], axisangle2quat(state[3:6]))))
    )

    return np.concatenate(
        (
            jaco_frame_pose[:3],
            quat2axisangle(jaco_frame_pose[3:7]),
            state[6:10],
        )
    )


def real2simrollout(
    env_params: np.ndarray,
    vla_server_uri: str,
    eval_stub: partial,
    prompt: str,
    max_steps: int,
    num_steps_wait: int,
    replan_steps: int,
    seed: int,
) -> Tuple[bool, Trajectory]:
    """Mostly the same as rollout in libero_eval. Calls sim2real convertion on
    state and real2sim convertion on action to work with VLA trained with real
    data."""
    np.random.seed(seed)

    env = eval_stub(env_params=env_params)
    env.seed(seed)
    obs = env.reset()
    if obs is None:
        # TODO: How to handle solutions that fail to evaluate
        return False, Trajectory(success=False)

    ip, port = vla_server_uri.split(":")
    vla_policy = WebsocketClientPolicy(ip, int(port))

    action_plan = collections.deque()
    trajectory = Trajectory(prompt=prompt)
    for t in range(max_steps + num_steps_wait):
        if t < num_steps_wait:
            # Do nothing at the start to wait for env to settle
            obs, reward, done, info = env.step([0.0] * 6 + [-1.0])
            continue

        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(
            obs["robot0_eye_in_hand_image"][::-1, ::-1]
        )
        state = jaco_sim2real_state_conversion(
            np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            )
        )

        if not action_plan:
            element = {
                "observation/image": img,
                "observation/wrist_image": wrist_img,
                "observation/state": state,
                "observation/proprio": obs["robot0_joint_pos"],
                "prompt": prompt,
            }

            inference_obj = vla_policy.infer(element)
            if "embedding" in inference_obj:
                trajectory.embedding.append(
                    inference_obj[
                        "embedding"
                    ].squeeze()  # Since we only roll out one set of env_params we can assume batch size 1
                )

            action_chunk = np.atleast_2d(inference_obj["actions"])
            if len(action_chunk) < replan_steps:
                logger.warning(
                    f"We want to replan every {replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                )
            action_chunk = action_chunk[:replan_steps]
            action_plan.extend(action_chunk)

        action = jaco_real2sim_action_conversion(action_plan.popleft())

        # save step to trajectory
        trajectory.image.append(img)
        trajectory.wrist_image.append(wrist_img)
        trajectory.state.append(state)
        trajectory.proprio.append(obs["robot0_joint_pos"])
        trajectory.action.append(action)

        obs, reward, done, info = env.step(action.tolist())
        if done:
            trajectory.success = True
            break

    vla_policy._ws.close()

    return trajectory.success, trajectory
