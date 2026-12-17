"""Run a queue of PASO jobs inside one time-limited session (e.g. a 12 h Kaggle CPU session).

Each job is a dict of ``main_PASO.py`` options plus a unique ``job_id``. For every job the
queue looks for that job's earlier state in ``--state_dirs`` (outputs of earlier sessions):

* ``complete``  -> results are copied to this session's output and the job is skipped;
* ``suspended`` -> the run continues from its ``checkpoint_last.pth`` (``--resume_from``);
* otherwise     -> the run starts fresh.

Every run receives the remaining session budget through ``--max_train_minutes`` so that it
suspends cleanly instead of being killed. This file only orchestrates runs; it does not
change the model, the data pipeline or any training hyperparameter.

Usage:
    python kaggle/run_queue.py --jobs jobs.json --output_dir /kaggle/working/results \
        --state_dirs /kaggle/input/paso-state-1/results --session_minutes 700
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
RESERVED_KEYS = {"job_id", "notes"}


def _find_run(root, job_id):
    base = Path(root) / str(job_id)
    if not base.exists():
        return None, None
    best = None
    for status_path in base.rglob("run_status.json"):
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rank = {"complete": 2, "suspended": 1}.get(status.get("status"), 0)
        if best is None or rank > best[0]:
            best = (rank, status_path.parent, status.get("status"))
    if best is None:
        return None, None
    return best[1], best[2]


def _command(job, output_dir, remaining_minutes, resume_from):
    command = [sys.executable, str(CODE_ROOT / "main_PASO.py")]
    for key, value in job.items():
        if key in RESERVED_KEYS or value is None or value is False:
            continue
        flag = "--{}".format(key)
        if value is True:
            command.append(flag)
        else:
            command.extend([flag, str(value)])
    command.extend(["--output_dir", str(output_dir), "--max_train_minutes", "{:.1f}".format(remaining_minutes)])
    if resume_from is not None:
        command.extend(["--resume_from", str(resume_from)])
    return command


def main():
    parser = argparse.ArgumentParser("PASO session queue")
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--state_dirs", nargs="*", default=[])
    parser.add_argument("--session_minutes", type=float, default=700.0)
    parser.add_argument("--min_start_minutes", type=float, default=45.0)
    args = parser.parse_args()

    start = time.time()
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    ids = [job["job_id"] for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("job_id values must be unique")

    report = []
    for job in jobs:
        job_id = job["job_id"]
        previous_dir, previous_status = None, None
        for state_root in args.state_dirs:
            run_dir, status = _find_run(state_root, job_id)
            if run_dir is not None and (previous_status != "complete"):
                previous_dir, previous_status = run_dir, status
        job_output = output_root / job_id
        if previous_status == "complete":
            if not job_output.exists():
                shutil.copytree(previous_dir, job_output / "carried")
            report.append({"job_id": job_id, "status": "complete (carried over)"})
            continue

        remaining = args.session_minutes - (time.time() - start) / 60.0
        if remaining < args.min_start_minutes:
            report.append({"job_id": job_id, "status": "not started (session budget)",
                           "previous": previous_status})
            continue
        command = _command(job, job_output, remaining, previous_dir if previous_status == "suspended" else None)
        print("[queue] {} | {:.0f} min left | {}".format(job_id, remaining, " ".join(command)), flush=True)
        result = subprocess.run(command, cwd=str(CODE_ROOT))
        run_dir, status = _find_run(output_root, job_id)
        report.append({"job_id": job_id, "returncode": result.returncode, "status": status,
                       "run_dir": str(run_dir) if run_dir else None})
        (output_root / "queue_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if status == "suspended":
            break

    (output_root / "queue_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
