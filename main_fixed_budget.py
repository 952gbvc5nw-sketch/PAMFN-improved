"""CLI for the final frozen Rubric Factor fixed-budget diagnostic."""

import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", required=True)
    parser.add_argument(
        "--action", required=True,
        choices=("Ball", "Clubs", "Hoop", "Ribbon"),
    )
    parser.add_argument(
        "--method", required=True, choices=("base", "factor_aux")
    )
    parser.add_argument("--formal_root", default="results/rubric_rg_seed0")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument(
        "--max_steps", type=int, default=None,
        help="smoke-only cap; omit for the formal original budget",
    )
    args = parser.parse_args()
    if args.seed != 0:
        parser.error("this final diagnostic is restricted to seed 0")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    # Import torch-owning modules only after the physical GPU is selected.
    from pipeline_fixed_budget import go_fixed_budget

    checkpoint = os.path.join(
        args.formal_root, args.action, args.method, "fulltrain_final.pt"
    )
    if not os.path.isfile(checkpoint):
        parser.error("formal VSFT checkpoint not found: " + checkpoint)
    go_fixed_budget(
        formal_checkpoint=checkpoint,
        output_dir=args.output_dir,
        task=args.action,
        method=args.method,
        seed=args.seed,
        split_seed=args.split_seed,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
