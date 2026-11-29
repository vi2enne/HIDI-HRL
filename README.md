# HIDI: Hierarchical Reinforcement Learning with Uncertainty-Guided Diffusional Subgoals

PyTorch implementation of *Hierarchical Reinforcement Learning with Uncertainty-Guided Diffusional Subgoals*
by Vivienne Huiling Wang, Tinghuai Wang and Joni Pajarinen (ICML 2025, [arXiv:2505.21750](https://arxiv.org/abs/2505.21750)).

**Project page:** <https://vi2enne.github.io/HIDI-page/>, with an explainer video and an interactive demo.

> [!IMPORTANT]
> **Disclaimer:** Please note that this codebase represents an **early/development version** of the code for *Hierarchical Reinforcement Learning with Uncertainty-Guided Diffusional Subgoals*. Unfortunately, the exact snapshot used for the final camera-ready results is no longer available due to refactoring. While this version implements the core methodology described in the paper, reproducing the exact metrics in the tables may require minor hyperparameter tuning.

HIDI trains the high-level policy of a goal-conditioned hierarchical agent as a conditional diffusion model over
subgoals. A sparse Gaussian-process prior regularises the diffusion model and quantifies uncertainty, and
subgoals are selected from both the diffusion policy and the GP predictive mean.

## Installation

```
pip install -r requirements.txt
```
`requirements.txt` lists the tested versions (Python 3.10). mujoco-py additionally needs the
[MuJoCo 2.1.0](https://github.com/deepmind/mujoco/releases/tag/2.1.0) binaries in `~/.mujoco/mujoco210`.

## Usage

```
scripts/train.sh ALGO TASK REWARD_SHAPING SEED [extra main.py arguments]
scripts/train.sh hidi ant_maze_u sparse 1
scripts/train.sh hidi reacher3d sparse 1 --epsilon 0          # HIDI-A
scripts/train.sh higl ant_maze_w dense 1                       # baseline
```
- ALGO: `hidi`, or the baselines `higl`, `hrac`, `hiro`, `saga`.
- TASK: `point_maze`, `ant_maze_u`, `ant_maze_w`, `ant_maze_u_stoch`, `reacher3d`, `pusher`, with the
  environment settings of the paper (maze tasks use relative subgoals, Reacher and Pusher absolute ones).
- `MAX_TIMESTEPS` (default 5e6) and `VERSION` set the training length and the run name.

Results are written to `results/` (success rate per evaluation), `logs/` (TensorBoard) and `fig/` (generated and
reached subgoals of the first evaluation episode). TensorBoard logs the loss terms (`hidi/dm_loss`,
`hidi/dpg_loss`, `hidi/gp_loss`), the GP evidence and hyperparameters, the fraction of GP-mean subgoals
(`hidi/gp_selected_frac`) and the distance between generated and reached subgoals of Table 1
(`eval/subgoal_distance`).

The ablations of Sec. 4.2 are HIDI-A, `--epsilon 0`, and HIDI-B, `--epsilon 0 --psi 0`; the Baseline is
`--algo higl`. The Ant Fall and Ant FourRooms tasks are not included.

## Checkpoint and resume

With `--checkpoint_dir DIR --stop_at UNIX_TIME`, a run saves its complete training state (networks,
optimisers, GP, replay buffers with their original dtypes, landmark structures, counters, and the states of all
random-number generators, those of the environment included) at the first episode boundary after `UNIX_TIME`
and exits; the same command with `--resume` continues from it. This allows a run to be split over jobs with a
short time limit. A finished run writes `DIR/COMPLETE`, also when it never saved a checkpoint, after which
`--resume` exits at once.

`--seed` seeds every generator of the environment, including that of the robot model, which `env.seed()` alone
does not reach. On the CPU, a run that is stopped and resumed logs exactly the same scalars as an uninterrupted
run with the same seed; on a GPU, nondeterministic kernels can make runs differ slightly.

## Tests

```
python -m pytest tests/test_hidi.py -q      # or: python tests/test_hidi.py; no MuJoCo needed
python tests/check_hidi_run.py logs/        # checks the TensorBoard scalars of a run
```

## Citation

```bibtex
@inproceedings{wang2025hidi,
  title     = {Hierarchical Reinforcement Learning with Uncertainty-Guided Diffusional Subgoals},
  author    = {Wang, Vivienne Huiling and Wang, Tinghuai and Pajarinen, Joni},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  year      = {2025}
}
```

## Acknowledgements

The hierarchical RL framework is based on [HIGL](https://github.com/junsu-kim97/HIGL) (NeurIPS 2021), which builds
on [HRAC](https://github.com/trzhang0116/HRAC) (NeurIPS 2020) and [Map-planner](https://github.com/FangchenLiu/map_planner)
(NeurIPS 2019). The diffusion model in `agents/` is adapted from
[Diffusion-QL](https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL) (ICLR 2023, Apache-2.0).

## License

MIT, see `LICENSE`. Parts of the code are adapted from HIGL (MIT) and Diffusion-QL (Apache-2.0); their notices are in `THIRD_PARTY_NOTICES.md`.
