import pickle as pkl
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html, no_update
from dask.distributed import Client, LocalCluster
from ribs.archives import ArchiveBase, GridArchive
from ribs.visualize import grid_archive_heatmap
from tqdm import tqdm

from src.dataset_utils import TempDataset
from src.easy_utils import (
    extract_scheduler_nevals,
    patch_pkl_load,
    safe_pkl_dump,
)
from src.env_search import save_heatmap
from src.eval import LiberoSpatialEval
from src.measures import PCAMeasure
from src.myribs.archives import LoggingArchive


def show_interactive_archive(
    archive: GridArchive,
    vla_server_uris: List[str],
    logdir: str = "rollouts",
):
    if len(vla_server_uris) > 1:
        cluster = LocalCluster(
            processes=True,
            n_workers=len(vla_server_uris),
            threads_per_worker=1,
        )
        client = Client(cluster)
    else:
        client = None

    evaluator = LiberoSpatialEval(
        objective_func="success_rate",
        measure_func=None,
        num_trials_per_sol=len(vla_server_uris),
        vla_server_uris=vla_server_uris,
        dask_client=client,
        camera_heights=224,
        camera_widths=224,
        # replan_steps=1,  # Uncomment when no action chunking
        repair_config={"time_limit": 1500, "seed": 42},
    )

    fig = plt.figure(figsize=(8, 6))
    grid_archive_heatmap(archive, vmin=0, vmax=1, cmap="viridis")
    plt.tight_layout()

    def onclick(event):
        occupied, data = archive.retrieve_single([event.xdata, event.ydata])

        if occupied:
            print(
                f"Recorded objective: {data['objective']}; Recorded measures: {data['measures']}"
            )
            _, objective, _, trajectories, _ = evaluator.evaluate_single(
                solution=data["solution"], task_id=data["task_id"]
            )
            print(f"Evaluated success rate: {objective}")

            for traj in trajectories:
                rollout_dataset = TempDataset(dataset_dir=Path(logdir))
                rollout_dataset.write_episode(trajectory=traj)
        else:
            print("Archive cell not occupied")

    fig.canvas.mpl_connect("button_press_event", onclick)
    plt.show()


def _plotly_grid_archive_heatmap(
    archive: GridArchive, shape: Dict[str, int] = {"width": 600, "height": 600}
) -> go.Figure:
    x_dim, y_dim = archive.dims
    colors = np.full((y_dim, x_dim), np.nan)
    index_batch = archive.data("index")
    objective_batch = archive.data("objective")
    grid_index_batch = archive.int_to_grid_index(index_batch)
    colors[grid_index_batch[:, 1], grid_index_batch[:, 0]] = objective_batch

    x_bounds = archive.boundaries[0]
    y_bounds = archive.boundaries[1]

    fig = go.Figure(
        data=go.Heatmap(
            z=colors,
            x=x_bounds,
            y=y_bounds,
            colorbar={"title": "Ent. success"},
            colorscale="Viridis",
        )
    )
    fig.update_layout(**shape)
    fig.update_xaxes(title="Spread")
    fig.update_yaxes(title="Similarity")

    return fig


def host_interactive_archive(
    archive: GridArchive,
    vla_server_uris: List[str],
    port: int = 8050,
    logdir: str = "rollouts",
):
    """Similar to :func:`show_interactive_archive`, except it hosts the
    interactive plot at localhost:<port> to allow generating the plot on a
    remote machine and then viewing it on your local machine (e.g. if you only
    have access to ssh). After configuring port forwarding between your local
    machine and ``port`` on the remote machine, you will be able to view and
    interact with the plot on your local machine's browser.

    Args:
        archive: Archive to be displayed.
        vla_server_uris: A list of <ip>:<port> where this function can query
            VLA servers. Each environment is rolled out one time on each URI,
            so the number of URIs provided.
        port: The port on which to display the plot.
        logdir: Name of the directory in which rollout information (such as
            videos) will be stored.
    """
    if len(vla_server_uris) > 1:
        cluster = LocalCluster(
            processes=True,
            n_workers=len(vla_server_uris),
            threads_per_worker=1,
        )
        client = Client(cluster)
    else:
        client = None

    evaluator = LiberoSpatialEval(
        objective_func="success_rate",
        measure_func=None,
        num_trials_per_sol=len(vla_server_uris),
        vla_server_uris=vla_server_uris,
        dask_client=client,
        camera_heights=224,
        camera_widths=224,
        # replan_steps=1,  # Uncomment when no action chunking
        repair_config={"time_limit": 1500, "seed": 42},
    )

    app = Dash(__name__)

    app.layout = html.Div(
        [
            dcc.Graph(
                id="archive-heatmap",
                figure=_plotly_grid_archive_heatmap(archive),
            ),
            html.Div(
                id="dummy-output", style={"display": "none"}
            ),  # hidden dummy output
        ],
        style={"display": "flex", "justifyContent": "center"},
    )

    @app.callback(
        Output("dummy-output", "children"),
        Input("archive-heatmap", "clickData"),
    )
    def onclick(clickData):
        if clickData is None:
            return no_update

        occupied, data = archive.retrieve_single(
            [clickData["points"][0]["x"], clickData["points"][0]["y"]]
        )

        if occupied:
            print(
                f"Recorded objective: {data['objective']}; Recorded measures: {data['measures']}"
            )
            _, objective, _, trajectories, _ = evaluator.evaluate_single(
                solution=data["solution"], task_id=data["task_id"]
            )
            print(f"Evaluated success rate: {objective}")

            for traj in trajectories:
                rollout_dataset = TempDataset(dataset_dir=Path(logdir))
                rollout_dataset.write_episode(trajectory=traj)
        else:
            print("Archive cell not occupied")

        return None

    app.run(host="0.0.0.0", port=port, debug=True)


def success_rates_on_envs(
    env_archive: ArchiveBase,
    vla_server_uris: List[str],
    logdir: str = "success_rates",
):
    logpath = Path(logdir)
    assert not logpath.is_dir()

    if len(vla_server_uris) > 1:
        cluster = LocalCluster(
            processes=True,
            n_workers=len(vla_server_uris),
            threads_per_worker=1,
        )
        client = Client(cluster)
    else:
        client = None

    evaluator = LiberoSpatialEval(
        objective_func="success_rate",
        measure_func=None,
        num_trials_per_sol=len(vla_server_uris),
        vla_server_uris=vla_server_uris,
        dask_client=client,
        camera_heights=224,
        camera_widths=224,
        # replan_steps=1,  # Uncomment when no action chunking
        repair_config={"time_limit": 1500, "seed": 42},
    )

    success_rates_archive = LoggingArchive(
        solution_dim=env_archive.solution_dim,
        starting_cells=2 * len(env_archive),
        extra_fields={
            "task_id": (
                (),
                np.int32,
            )
        },
    )

    for env_id, cell in enumerate(tqdm(env_archive)):
        task_id = cell["task_id"]

        rollout_dataset = TempDataset(dataset_dir=logpath / f"env{env_id}")

        _, objective, _, trajectories, _ = evaluator.evaluate_single(
            solution=cell["solution"], task_id=task_id
        )

        success_rates_archive.add_single(
            solution=cell["solution"],
            objective=objective,
            measures=cell["measures"],
            task_id=task_id,
        )

        tqdm.write(f"env{env_id}(task{task_id}) success rate: {objective}")

        for traj in trajectories:
            rollout_dataset.write_episode(trajectory=traj)

        safe_pkl_dump(success_rates_archive, logpath / "success_rates.pkl")


def sample_test_envs(env_archive: ArchiveBase, p: float) -> LoggingArchive:
    assert 0 < p <= 1

    archive_data = env_archive.data(
        ["solution", "measures", "objective", "task_id"]
    )
    feasible_env_idx = np.where(archive_data["objective"] > 1e-6)[0]
    num_test_envs = round(len(feasible_env_idx) * p)

    test_env_idx = np.random.choice(
        feasible_env_idx, size=num_test_envs, replace=False
    )

    test_env_archive = LoggingArchive(
        solution_dim=env_archive.solution_dim,
        starting_cells=2 * num_test_envs,
        extra_fields={
            "task_id": (
                (),
                np.int32,
            )
        },
    )
    test_env_archive.add(
        solution=archive_data["solution"][test_env_idx],
        measures=archive_data["measures"][test_env_idx],
        objective=archive_data["objective"][test_env_idx],
        task_id=archive_data["task_id"][test_env_idx],
    )

    return test_env_archive


def redraw_heatmap_pca(
    experiment_logdir: str,
    measure_model_ckpt: str,
) -> np.ndarray:
    """Redraws QD archive heatmaps for an experiment log at ``experiment_logdir``,
    using a new measure model loaded from ``measure_model_ckpt``. Useful for
    visualizing archive heatmap progression for domain randomization experiments
    that don't use measure models.

    Args:
        experiment_logdir: The experiment logging directory for which to redraw
            the heatmaps. Old heatmaps will be overwritten.
        measure_model_ckpt: The checkpoint from which to reload the measure
            model.

    Returns:
        coverages: An array containing the updated coverage for each redrawn
            heatmap. The coverages come sorted by the number of evaluations.
            You can use them to manually overwrite summary.txt if needed.
    """
    measure_model = PCAMeasure(ckpt_path=measure_model_ckpt)

    all_nevals = extract_scheduler_nevals(experiment_logdir)

    all_coverages = []
    for filename, nevals in all_nevals.items():
        with open(file=filename, mode="rb") as f:
            archive = pkl.load(f).archive

        new_measure_archive = GridArchive(
            solution_dim=archive.solution_dim,
            dims=[100, 100],  # update if needed
            ranges=[[0, 1], [0, 1]],  # update if needed
        )

        measures = measure_model.compute_measures_from_embeddings(
            archive.data("embedding")
        )

        new_measure_archive.add(
            solution=archive.data("solution"),
            objective=archive.data("objective"),
            measures=measures,
        )

        all_coverages.append(new_measure_archive.stats.coverage)

        save_heatmap(
            new_measure_archive, f"{experiment_logdir}/heatmap_{nevals:08d}.png"
        )

    all_coverages = np.array(all_coverages)
    return all_coverages[np.argsort(list(all_nevals.values()))]


def tally_traj_by_task(traj_dataset: TempDataset) -> Dict[str, List]:
    traj_id_by_task = {
        prompt: [] for prompt in LiberoSpatialEval.get_prompts_in_suite()
    }
    for traj_id, traj in enumerate(tqdm(traj_dataset)):
        assert traj.prompt is not None
        traj_id_by_task[traj.prompt].append(traj_id)

    return traj_id_by_task


def success_rates_by_task(success_rates_akv: ArchiveBase) -> List:
    success_rates, task_id = success_rates_akv.data(
        ["objective", "task_id"], return_type="tuple"
    )
    return [
        np.mean(success_rates[task_id == tid])
        for tid in range(LiberoSpatialEval.get_num_tasks_in_suite())
    ]


if __name__ == "__main__":
    from src.eval import JacoEval

    # with open(
    #     file="pi0fast_envs/cma_es.pkl",
    #     mode="rb",
    # ) as f:
    #     with patch_pkl_load():
    #         env_archive = pkl.load(f)

    #     # env_archive = LoggingArchive(
    #     #     solution_dim=len(JacoEval.get_default_env_params()[0]),
    #     #     starting_cells=10,
    #     #     extra_fields={
    #     #         "task_id": (
    #     #             (),
    #     #             np.int32,
    #     #         )
    #     #     },
    #     # )

    #     # for i in range(10):
    #     #     env_params, _ = JacoEval.get_default_env_params(i % 2)
    #     #     env_params[0] = 0
    #     #     env_params[1] = 0
    #     #     # env_params[0] = 0.5
    #     #     env_params[1] = 0.3
    #     #     env_archive.add_single(
    #     #         solution=env_params, objective=0, measures=i, task_id=i % 2
    #     #     )

    #     success_rates_on_envs(
    #         env_archive,
    #         [
    #             "0.0.0.0:8004",
    #             "0.0.0.0:8005",
    #             "0.0.0.0:8006",
    #             "0.0.0.0:8007",
    #         ],
    #         "success_rates-cma_mae-pi0fast-cma_es",
    #     )

    # np.set_printoptions(suppress=True, precision=4)
    # dataset = TempDataset(
    #     Path("outputs/cma_mae/2026-05-10_235156/succ_dataset")
    # )
    # __import__("pdb").set_trace()

    # with open(
    #     file="adv-testenvs-cma_mae.pkl",
    #     mode="rb",
    # ) as f:
    #     with patch_pkl_load():
    #         cma_mae_test_envs = pkl.load(f)
    #         cma_mae_test_envs_data = cma_mae_test_envs.data(["solution", "measures", "objective", "task_id"])

    # with open(
    #     file="adv-testenvs-domain_randomization.pkl",
    #     mode="rb",
    # ) as f:
    #     with patch_pkl_load():
    #         domain_randomization_test_envs = pkl.load(f)
    #         domain_randomization_test_envs_data = domain_randomization_test_envs.data(["solution", "measures", "objective", "task_id"])

    # sub_test_env_archive = LoggingArchive(
    #     solution_dim=cma_mae_test_envs.solution_dim,
    #     starting_cells=1000,
    #     extra_fields={
    #         "task_id": (
    #             (),
    #             np.int32,
    #         )
    #     },
    # )

    # for tid in range(LiberoSpatialEval.get_num_tasks_in_suite()):
    #     cma_mae_idx = np.where(cma_mae_test_envs_data["task_id"] == tid)[0]
    #     domain_randomization_idx = np.where(domain_randomization_test_envs_data["task_id"] == tid)[0]
    #     num_test_envs = min(len(cma_mae_idx), len(domain_randomization_idx))
    #     print(num_test_envs)

    #     cma_mae_sampled_idx = np.random.choice(
    #         cma_mae_idx, size=num_test_envs, replace=False
    #     )

    #     sub_test_env_archive.add(
    #         solution=cma_mae_test_envs_data["solution"][cma_mae_sampled_idx],
    #         measures=cma_mae_test_envs_data["measures"][cma_mae_sampled_idx],
    #         objective=cma_mae_test_envs_data["objective"][cma_mae_sampled_idx],
    #         task_id=cma_mae_test_envs_data["task_id"][cma_mae_sampled_idx],
    #     )

    #     domain_randomization_sampled_idx = np.random.choice(
    #         domain_randomization_idx, size=num_test_envs, replace=False
    #     )

    #     sub_test_env_archive.add(
    #         solution=domain_randomization_test_envs_data["solution"][domain_randomization_sampled_idx],
    #         measures=domain_randomization_test_envs_data["measures"][domain_randomization_sampled_idx],
    #         objective=domain_randomization_test_envs_data["objective"][domain_randomization_sampled_idx],
    #         task_id=domain_randomization_test_envs_data["task_id"][domain_randomization_sampled_idx],
    #     )

    # safe_pkl_dump(
    #     sub_test_env_archive, Path("even_combined_adv_test_envs.pkl")
    # )

    # rlinf-pi05
    # domain_randomization: 88.69
    # cma_es: 87.5
    # cma_mae: 78.48

    # with open(
    #     "success_rates-cma_mae-pi0fast-cma_es/success_rates.pkl",
    #     mode="rb",
    # ) as f:
    #     with patch_pkl_load():
    #         success_rates = pkl.load(f)
    #         print(success_rates_by_task(success_rates))
    #         print(np.mean(success_rates.data("objective")))

    # traj_by_task = tally_traj_by_task(TempDataset(Path("results/domain_randomization-pi05/finetune_dataset")))
    # import json
    # with open("traj_by_task.json", mode="w") as f:
    #     json.dump(traj_by_task, f, indent=4)
    # print([len(val) for val in traj_by_task.values()])

    # logdir = Path("results/cma_mae-pi05")
    # with open(logdir / "scheduler_00003200.pkl", mode="rb") as f:
    #     with patch_pkl_load():
    #         env_archive = pkl.load(f).result_archive
    # solution, fail_traj_idx, succ_traj_idx, task_id = env_archive.data(
    #     ["solution", "fail_traj_idx", "succ_traj_idx", "task_id"],
    #     return_type="tuple",
    # )
    # env_idx = np.where(fail_traj_idx == 1340)[0][0]

    # evaluator = LiberoSpatialEval(
    #     objective_func="success_rate",
    #     num_trials_per_sol=10,
    #     vla_server_uris=[
    #         "0.0.0.0:8016",
    #     ],
    #     repair_config={"time_limit": 1500, "seed": 42},
    #     camera_heights=224,
    #     camera_widths=224,
    # )

    # _, success_rate, _, trajectories, _ = evaluator.evaluate_single(
    #     solution[env_idx], task_id[env_idx]
    # )

    # print(success_rate)

    # temp = TempDataset(Path(f"cmamae1340_ifelse_{success_rate}"))

    # for traj in trajectories:
    #     temp.write_episode(traj)

    # traj_by_task = tally_traj_by_task(TempDataset(Path("results/cma_mae-openvla/42/succ_dataset")))
    # import json
    # with open("traj_by_task.json", mode="w") as f:
    #     json.dump(traj_by_task, f, indent=4)

    # from sklearn.metrics import pairwise_distances

    # from src.easy_utils import update_csv_column

    # log_dir = Path("outputs/domain_randomization/2026-05-11_001037")
    # checkpoints = extract_scheduler_nevals(str(log_dir))

    # avg_embdists = []
    # for scheduler_pkl, nevals in tqdm(checkpoints.items()):
    #     with open(scheduler_pkl, mode="rb") as f:
    #         with patch_pkl_load():
    #             scheduler = pkl.load(f)

    #     embeddings = scheduler.result_archive.data("embedding")
    #     avg_emb_dist = pairwise_distances(
    #         X=embeddings, metric="euclidean"
    #     ).sum() / (
    #         embeddings.shape[0] * (embeddings.shape[0] - 1)
    #     )  # exclude zeroes along the diagonal

    #     avg_embdists.append(avg_emb_dist)

    # avg_embdists = np.array(avg_embdists)
    # avg_embdists = avg_embdists[np.argsort(list(checkpoints.values()))]

    # update_csv_column(
    #     log_dir / "summary.csv",
    #     "Avg.EmbDist",
    #     avg_embdists.tolist(),
    #     Path("summary.csv"),
    # )

    # from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # from src.easy_utils import suppress_tqdm

    # dataset = LeRobotDataset("domain_randomization")
    # base_dataset = LeRobotDataset("jaco_custom_sim")
    # for traj_start, traj_end in tqdm(
    #     zip(
    #         base_dataset.episode_data_index["from"].numpy(),
    #         base_dataset.episode_data_index["to"].numpy(),
    #     ),
    #     total=len(base_dataset.episode_data_index["from"]),
    #     desc="Adding vanilla trajs",
    # ):
    #     with suppress_tqdm():
    #         for step_id in range(traj_start, traj_end):
    #             dataset.add_frame(
    #                 frame={
    #                     "image": np.transpose(
    #                         base_dataset[step_id]["image"].numpy() * 255,
    #                         (1, 2, 0),  # chw -> hwc
    #                     ).astype("uint8"),
    #                     "wrist_image": np.transpose(
    #                         base_dataset[step_id]["wrist_image"].numpy() * 255,
    #                         (1, 2, 0),  # chw -> hwc
    #                     ).astype("uint8"),
    #                     "state": base_dataset[step_id]["state"].numpy(),
    #                     "actions": base_dataset[step_id]["actions"].numpy(),
    #                 },
    #                 task=base_dataset[step_id]["task"],
    #             )

    #         dataset.save_episode()

    task10_dataset = TempDataset(Path("task10_dataset"))
    
    from src.dataset_utils import filter_lerobot_dataset_by_task, Trajectory

    filtered_lerobot_dataset = filter_lerobot_dataset_by_task(
        repo_id="physical-intelligence/libero",
        task_prompts=["pick up the black bowl on the wooden cabinet and place it on the plate"],
    )
    for traj_start, traj_end in tqdm(
        zip(
            filtered_lerobot_dataset.episode_data_index["from"].numpy(),
            filtered_lerobot_dataset.episode_data_index["to"].numpy(),
        ),
        total=len(filtered_lerobot_dataset.episode_data_index["from"]),
        desc="Adding vanilla trajs",
    ):
        trajectory = Trajectory(
            prompt=filtered_lerobot_dataset[int(traj_start)]["task"],
            success=True,
        )
        for step_id in range(traj_start, traj_end):
            trajectory.image.append(
                np.transpose(
                    filtered_lerobot_dataset[step_id]["image"].numpy() * 255,
                    (1, 2, 0),  # chw -> hwc
                ).astype("uint8")
            )
            trajectory.wrist_image.append(
                np.transpose(
                    filtered_lerobot_dataset[step_id]["wrist_image"].numpy()
                    * 255,
                    (1, 2, 0),  # chw -> hwc
                ).astype("uint8")
            )
            trajectory.state.append(
                filtered_lerobot_dataset[step_id]["state"].numpy()
            )
            trajectory.action.append(
                filtered_lerobot_dataset[step_id]["actions"].numpy()
            )

        task10_dataset.write_episode(trajectory)