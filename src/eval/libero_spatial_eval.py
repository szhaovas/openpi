"""Evaluator for LIBERO-Spatial task suite."""

from typing import List, Tuple

from .libero_eval import LiberoEval


class LiberoSpatialEval(LiberoEval):
    task_suite = "milp_libero_spatial"

    @staticmethod
    def get_default_env_params(task_id: int = 0) -> Tuple[List[float], str]:
        # For now ``env_params`` consists of:
        #   [
        #       akita_black_bowl_1_x, akita_black_bowl_1_y,
        #       akita_black_bowl_2_x, akita_black_bowl_2_y,
        #       cookies_1_x, cookies_1_y,
        #       glazed_rim_porcelain_ramekin_1_x,
        #       glazed_rim_porcelain_ramekin_1_y,
        #       plate_1_x, plate_1_y,
        #       wooden_cabinet_1_x, wooden_cabinet_1_y,
        #       flat_stove_1_x, flat_stove_1_y,
        #       light_x, light_y, light_z,
        #       camera_x, camera_y, camera_z,
        #       table_r, table_g, table_b,
        #       camera_r1, camera_r2, camera_r3,
        #       light_spec_r, light_spec_g, light_spec_b,
        #       akita_black_bowl_1_yaw, akita_black_bowl_2_yaw,
        #       cookies_1_yaw, glazed_rim_porcelain_ramekin_1_yaw,
        #       plate_1_yaw, wooden_cabinet_1_yaw, flat_stove_1_yaw,
        #       cookies_1_r, cookies_1_g, cookies_1_b,
        #       glazed_rim_porcelain_ramekin_1_r,
        #       glazed_rim_porcelain_ramekin_1_g,
        #       glazed_rim_porcelain_ramekin_1_b,
        #       plate_1_r, plate_1_g, plate_1_b,
        #       wooden_cabinet_1_r, wooden_cabinet_1_g,
        #       wooden_cabinet_1_b,
        #       flat_stove_1_r, flat_stove_1_g, flat_stove_1_b,
        #       gripper_x, gripper_y, gripper_z,
        #   ]
        # These starting params are derived from default libero-spatial; make sure
        # task_order_index=0 when loading benchmark_dict
        bowl_starting_xy = [
            [-0.05, 0.20, -0.18, 0.32],
            [-0.18, 0.32, 0.13, -0.07],
            [-0.075, 0.0, 0.01, 0.31],
            [0.07, 0.03, 0.03, -0.27],
            [0.08, -0.15, 0.03, -0.27],
            [-0.20, 0.20, 0.07, 0.03],
            [0.13, -0.07, -0.41, -0.14],
            [-0.41, -0.14, 0.03, -0.27],
            [0.01, 0.31, -0.18, 0.32],
            [0.03, -0.27, -0.41, -0.14],
        ]

        libero_spatial_prompts = [
            "pick up the black bowl between the plate and the ramekin and place it on the plate",
            "pick up the black bowl next to the ramekin and place it on the plate",
            "pick up the black bowl from table center and place it on the plate",
            "pick up the black bowl on the cookie box and place it on the plate",
            "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
            "pick up the black bowl on the ramekin and place it on the plate",
            "pick up the black bowl next to the cookie box and place it on the plate",
            "pick up the black bowl on the stove and place it on the plate",
            "pick up the black bowl next to the plate and place it on the plate",
            "pick up the black bowl on the wooden cabinet and place it on the plate",
        ]

        return (
            bowl_starting_xy[task_id]
            + [
                0.07,
                0.03,
                -0.20,
                0.20,
                0.06,
                0.20,
                # Fixture XY positions.
                0.03,
                -0.27,
                -0.41,
                -0.14,
                # Light source XYZ
                1.0,
                1.0,
                4.0,
                # Camera XYZ
                0.66,
                0,
                1.61,
                # Table RGB
                0.5,
                0.5,
                0.5,
                # Camera Rotation
                0.0,
                0.0,
                0.0,
                # Light reflective RGB
                0.3,
                0.3,
                0.3,
                # Normalized movable-object and fixture yaw angles.
                0.75,
                0.75,
                0.75,
                0.75,
                0.75,
                0.9285714285714286,
                0.5,
                # Neutral RGB material tints for cookies, ramekin, plate,
                # cabinet, and stove.
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                # Stock Panda gripper site position.
                -0.208464660565824,
                0.0,
                1.173279475729641,
            ],
            libero_spatial_prompts[task_id],
        )
