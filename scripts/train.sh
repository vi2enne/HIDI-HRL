#!/bin/bash
# Train HIDI (arXiv:2505.21750) or a baseline on one of the paper's tasks.
#
# Usage: scripts/train.sh ALGO TASK REWARD_SHAPING SEED [extra main.py arguments...]
#   ALGO:           hidi | higl | hrac | hiro | saga
#   TASK:           point_maze | ant_maze_u | ant_maze_w | ant_maze_u_stoch | reacher3d | pusher
#   REWARD_SHAPING: sparse | dense   (reacher3d and pusher always use sparse rewards)
# Environment variables:
#   PYTHON (default: python), MAX_TIMESTEPS (default: 5e6), VERSION (default: <reward>),
#   MAIN (default: main.py; an absolute path allows running from another directory, since
#   results/, fig/ and opts.pkl are written to the current directory)
#
# HIDI ablations of Sec. 4.2:
#   HIDI-A (no subgoal selection):        --epsilon 0
#   HIDI-B (no selection, no GP prior):   --epsilon 0 --psi 0
#   Baseline:                             ALGO=higl
set -eo pipefail

if [ $# -lt 4 ]; then
    sed -n '2,19p' "$0"
    exit 1
fi
ALGO=$1
TASK=$2
REWARD=$3
SEED=$4
shift 4

PYTHON=${PYTHON:-python}
MAIN=${MAIN:-main.py}
MAX_TIMESTEPS=${MAX_TIMESTEPS:-5e6}
VERSION=${VERSION:-${REWARD}}

LANDMARKS=(--landmark_sampling fps --n_landmark_coverage 20 --use_novelty_landmark --novelty_algo rnd
           --n_landmark_novelty 20)
FETCH=(--absolute_goal --delta 1.0 --reward_shaping sparse --manager_propose_freq 5
       --ctrl_noise_sigma 0.1 --man_noise_sigma 0.2 --train_ctrl_policy_noise 0.1 --train_man_policy_noise 0.2
       --ctrl_rew_scale 0.1 --r_margin_pos 0.01 --r_margin_neg 0.012 --close_thr 0.02 --clip_v -15
       --goal_thr -5 "${LANDMARKS[@]}")

case "$TASK" in
    point_maze)
        ENV_ARGS=(--env_name PointMaze-v1 --reward_shaping "$REWARD" --delta 0.5 --adj_factor 0.7 "${LANDMARKS[@]}") ;;
    ant_maze_u)
        ENV_ARGS=(--env_name AntMaze-v1 --reward_shaping "$REWARD" "${LANDMARKS[@]}") ;;
    ant_maze_w)
        ENV_ARGS=(--env_name AntMazeW-v2 --reward_shaping "$REWARD" --landmark_sampling fps
                  --n_landmark_coverage 60 --use_novelty_landmark --novelty_algo rnd --n_landmark_novelty 60) ;;
    ant_maze_u_stoch)
        ENV_ARGS=(--env_name AntMaze-v1 --reward_shaping "$REWARD" --stochastic_xy --stochastic_sigma 0.05
                  "${LANDMARKS[@]}") ;;
    reacher3d)
        ENV_ARGS=(--env_name Reacher3D-v0 "${FETCH[@]}") ;;
    pusher)
        ENV_ARGS=(--env_name Pusher-v0 "${FETCH[@]}") ;;
    *)
        echo "unknown task: $TASK" >&2
        exit 1 ;;
esac

exec "$PYTHON" -u "$MAIN" --algo "$ALGO" --seed "$SEED" --max_timesteps "$MAX_TIMESTEPS" --version "$VERSION" \
    "${ENV_ARGS[@]}" "$@"
