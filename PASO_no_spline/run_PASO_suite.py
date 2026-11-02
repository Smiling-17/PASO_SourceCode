import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main_PASO.py"
ALL_VARIANTS = (
    "full",
    "observation_only",
    "dynamics_only",
    "no_warp",
    "no_local",
    "no_context",
    "fixed_gain",
    "no_recovery",
    "no_gate_supervision",
)


def parse_args():
    parser = argparse.ArgumentParser("Launch reproducible PASO experiment suites")
    parser.add_argument("--experiments", nargs="+", choices=["single", "joint", "lodo"], default=["single"])
    parser.add_argument("--sizes", nargs="+", choices=["M"], default=["M"])
    parser.add_argument("--variants", nargs="+", choices=list(ALL_VARIANTS), default=["full"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--hust_root", required=True)
    parser.add_argument("--mit_root", required=True)
    parser.add_argument("--tju_root", required=True)
    parser.add_argument("--xjtu_root", required=True)
    parser.add_argument("--hust_format", choices=["pkl", "csv"], default="csv")
    parser.add_argument("--xjtu_format", choices=["mat", "raw_csv_full"], default="raw_csv_full")
    parser.add_argument("--split_mode", choices=["paper", "battery"], default="battery")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--paper_split_manifest", default=None)
    parser.add_argument("--cache_hash_mode", choices=["metadata", "sha256"], default="metadata")
    parser.add_argument("--cache_dir", default="PASO_no_spline/cache")
    parser.add_argument("--output_dir", default="PASO_no_spline/results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lambda_observation", type=float, default=0.25)
    parser.add_argument("--lambda_dynamics", type=float, default=0.50)
    parser.add_argument("--lambda_gate", type=float, default=0.05)
    parser.add_argument("--beta_nll", type=float, default=0.5)
    parser.add_argument("--gate_warmup_epochs", type=int, default=10)
    parser.add_argument("--quick_debug", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--overwrite_run", action="store_true")
    return parser.parse_args()


def experiment_specs(experiments):
    specs = []
    if "single" in experiments:
        specs.extend([("single", "HUST", 0, None), ("single", "MIT", 0, None)])
        specs.extend(("single", "TJU", batch, None) for batch in range(3))
        specs.extend(("single", "XJTU", batch, None) for batch in range(6))
    if "joint" in experiments:
        specs.append(("joint", "HUST", 0, None))
    if "lodo" in experiments:
        specs.extend(("lodo", "HUST", 0, holdout) for holdout in ("HUST", "MIT", "TJU", "XJTU"))
    return specs


def main():
    args = parse_args()
    common = [
        "--hust_root", args.hust_root,
        "--mit_root", args.mit_root,
        "--tju_root", args.tju_root,
        "--xjtu_root", args.xjtu_root,
        "--hust_format", args.hust_format,
        "--xjtu_format", args.xjtu_format,
        "--split_mode", args.split_mode,
        "--split_seed", str(args.split_seed),
        "--cache_hash_mode", args.cache_hash_mode,
        "--cache_dir", args.cache_dir,
        "--output_dir", args.output_dir,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--lambda_observation", str(args.lambda_observation),
        "--lambda_dynamics", str(args.lambda_dynamics),
        "--lambda_gate", str(args.lambda_gate),
        "--beta_nll", str(args.beta_nll),
        "--gate_warmup_epochs", str(args.gate_warmup_epochs),
    ]
    if args.quick_debug:
        common.append("--quick_debug")
    if args.paper_split_manifest:
        common.extend(["--paper_split_manifest", args.paper_split_manifest])
    if args.overwrite_run:
        common.append("--overwrite_run")

    commands = []
    for experiment, dataset, batch, holdout in experiment_specs(args.experiments):
        for size in args.sizes:
            for variant in args.variants:
                for seed in args.seeds:
                    command = [
                        sys.executable,
                        str(MAIN),
                        "--experiment", experiment,
                        "--dataset", dataset,
                        "--batch", str(batch),
                        "--size", size,
                        "--variant", variant,
                        "--seed", str(seed),
                    ] + common
                    if holdout is not None:
                        command.extend(["--holdout_dataset", holdout])
                    commands.append(command)

    print("PASO suite runs:", len(commands), flush=True)
    failures = []
    for index, command in enumerate(commands, start=1):
        print("[{}/{}] {}".format(index, len(commands), " ".join(command)), flush=True)
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=str(ROOT.parent), check=False)
        if result.returncode:
            failures.append({"index": index, "returncode": result.returncode, "command": command})
            if not args.continue_on_error:
                raise SystemExit(result.returncode)
    if failures:
        print("Failed runs:", failures, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
