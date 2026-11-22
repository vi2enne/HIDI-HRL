"""Check the TensorBoard scalars of a training run.

Usage: python tests/check_hidi_run.py LOG_DIR [--algo hidi] [--epsilon 0.1] [--psi 0.5] [thresholds]

Prints the last value of every scalar. Fails if a loss or HIDI scalar is not
finite or an expected scalar is missing. For hidi it also checks, over the
second half of the run, that every module has a learning signal:
- the fraction of GP-mean subgoals is at most a few times epsilon (Eq. 15);
- each term of the actor loss (L_dm, L_dpg, L_gp and the landmark loss) has a
  share of at least --min_share of the gradient on the policy parameters;
- the diffusion samples have not collapsed (--min_sample_std_ratio);
- the GP explains its data (--min_gp_r2) and its posterior is narrower than
  its prior (--max_gp_var_ratio).
It also prints the critic value of the GP-mean subgoal relative to the policy's
subgoal (hidi/gp_q_gain), the size of the GP-mean subgoal and the GP data.
With --smoke (short test runs) these signal values are printed but not checked.
"""
import argparse
import glob
import math
import os
import statistics
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REQUIRED = ["data/manager_critic_loss", "data/controller_critic_loss", "eval/avg_ep_rew", "eval/subgoal_distance",
            "data/train_success"]
REQUIRED_HIDI = ["hidi/dm_loss", "hidi/dpg_loss", "hidi/gp_nll", "hidi/gp_lengthscale", "hidi/gp_selected_frac",
                 "hidi/share_dm", "hidi/share_dpg", "hidi/sample_std_ratio", "hidi/gp_r2", "hidi/gp_var_ratio"]
REQUIRED_HIDI_GP_LOSS = ["hidi/gp_loss", "hidi/gp_pred_std", "hidi/share_gp"]


def late_median(acc, tag):
    """Median over the second half of the logged values."""
    values = [e.value for e in acc.Scalars(tag)]
    return statistics.median(values[len(values) // 2:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_dir")
    parser.add_argument("--algo", default="hidi")
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--psi", type=float, default=0.5)
    parser.add_argument("--min_share", type=float, default=0.05)
    parser.add_argument("--min_sample_std_ratio", type=float, default=0.05)
    parser.add_argument("--min_gp_r2", type=float, default=0.1)
    parser.add_argument("--max_gp_var_ratio", type=float, default=0.95)
    parser.add_argument("--smoke", action="store_true", help="print the learning signals without checking them")
    args = parser.parse_args()

    event_files = glob.glob(os.path.join(args.log_dir, "**", "events.out.tfevents.*"), recursive=True)
    if not event_files:
        sys.exit("no event files under {}".format(args.log_dir))
    run_dir = os.path.dirname(sorted(event_files)[-1])
    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags()["scalars"]

    problems = []
    for tag in sorted(tags):
        values = [e.value for e in acc.Scalars(tag)]
        bad = sum(not math.isfinite(v) for v in values)
        print("{:32s} n={:5d} last={:.5g} nonfinite={}".format(tag, len(values), values[-1], bad))
        if bad and (tag.startswith("hidi/") or "loss" in tag or tag.startswith("eval/")):
            problems.append("{} has {} non-finite values".format(tag, bad))
    required = list(REQUIRED)
    if args.algo == "hidi":
        required += REQUIRED_HIDI + (REQUIRED_HIDI_GP_LOSS if args.psi > 0 else [])
    for tag in required:
        if tag not in tags:
            problems.append("missing scalar {}".format(tag))

    if args.algo == "hidi":
        if "hidi/gp_failures" in tags:
            print("GP numerical failures:", acc.Scalars("hidi/gp_failures")[-1].value)
        if "hidi/gp_selected_frac" in tags and args.epsilon > 0:
            # Decisions taken before the GP is first fitted are diffusion samples, so use the second half.
            values = [e.value for e in acc.Scalars("hidi/gp_selected_frac")]
            late = values[len(values) // 2:]
            frac = sum(late) / len(late)
            print("GP-mean subgoal fraction over the second half: {:.3f} (epsilon {})".format(frac, args.epsilon))
            if not frac < 2.5 * args.epsilon:
                problems.append("GP-mean subgoal fraction {:.3f} far above epsilon {}".format(frac, args.epsilon))

        print("Learning signals (medians over the second half):")
        for term in ("dm", "dpg", "gp", "ld"):
            tag = "hidi/share_" + term
            if tag in tags:
                share = late_median(acc, tag)
                print("  gradient share of {:4s} {:.3f}".format(term, share))
                if share < args.min_share and not args.smoke:
                    problems.append("gradient share of {} is {:.3f} < {}".format(term, share, args.min_share))
        checks = [("hidi/sample_std_ratio", args.min_sample_std_ratio, "min", "diffusion samples collapsed"),
                  ("hidi/gp_r2", args.min_gp_r2, "min", "GP does not explain its data"),
                  ("hidi/gp_var_ratio", args.max_gp_var_ratio, "max", "GP posterior is as wide as its prior")]
        for tag, bound, kind, message in checks:
            if tag in tags:
                value = late_median(acc, tag)
                print("  {:26s} {:.3f} ({} {})".format(tag, value, kind, bound))
                if ((kind == "min" and value < bound) or (kind == "max" and value > bound)) and not args.smoke:
                    problems.append("{}: {} = {:.3f}".format(message, tag, value))
        for tag in ("hidi/gp_confidence", "hidi/gp_q_gain", "hidi/gp_mean_norm", "hidi/gp_data_success",
                    "hidi/gp_success_batch"):
            if tag in tags:
                print("  {:26s} {:.3f}".format(tag, late_median(acc, tag)))

    if problems:
        print("FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("OK", run_dir)


if __name__ == "__main__":
    main()
