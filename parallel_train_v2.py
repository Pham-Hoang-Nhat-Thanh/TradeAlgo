from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints_v2"
WORKERS = 8
FOLDS = 7
SEEDS = 3


def missing_jobs() -> list[tuple[str, int, int]]:
    jobs = []
    for variant in ("expanding", "contractive"):
        for fold in range(FOLDS):
            for seed in range(SEEDS):
                checkpoint = CHECKPOINTS / f"SPY_{variant}_fold{fold}_seed{seed}.zip"
                if not checkpoint.is_file():
                    jobs.append((variant, fold, seed))
    return jobs


def run_jobs(jobs: list[tuple[str, int, int]]) -> float:
    started = time.perf_counter()
    completed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(run_job, job): job for job in jobs}
        for future in as_completed(futures):
            job, elapsed = future.result()
            completed += 1
            variant, fold, seed = job
            print(
                f"completed {completed}/{len(jobs)}: {variant} fold={fold} seed={seed} "
                f"wall_seconds={elapsed:.2f}",
                flush=True,
            )
    return time.perf_counter() - started


def run_job(job: tuple[str, int, int]) -> tuple[tuple[str, int, int], float]:
    variant, fold, seed = job
    command = [
        "taskset", "-c", "0-9", sys.executable, str(ROOT / "train_worker.py"),
        "--variant", variant, "--fold", str(fold), "--seed", str(seed),
        "--device", "cuda", "--torch_threads", "1",
    ]
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })
    log_path = Path("/tmp") / f"tradealgo_{variant}_fold{fold}_seed{seed}_v2.log"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT, check=True)
    return job, time.perf_counter() - started


def main() -> None:
    jobs = missing_jobs()
    if not jobs:
        print("No missing expanding or contractive checkpoints.")
        return

    existing_expanding = sorted(
        (CHECKPOINTS / f"SPY_expanding_fold{fold}_seed{seed}.zip").stat().st_mtime
        for fold in range(FOLDS)
        for seed in range(SEEDS)
        if (CHECKPOINTS / f"SPY_expanding_fold{fold}_seed{seed}.zip").is_file()
    )
    baseline_seconds = statistics.median(
        later - earlier for earlier, later in zip(existing_expanding, existing_expanding[1:])
    ) if len(existing_expanding) > 1 else None
    for variant in ("expanding", "contractive"):
        variant_jobs = [job for job in jobs if job[0] == variant]
        if not variant_jobs:
            continue
        print(
            f"Training {len(variant_jobs)} {variant} models with up to {WORKERS} workers; "
            "all workers are pinned to the same 10-CPU set.",
            flush=True,
        )
        wall_seconds = run_jobs(variant_jobs)
        if variant == "expanding" and baseline_seconds:
            baseline_total = baseline_seconds * len(variant_jobs)
            speedup = baseline_total / wall_seconds
            print(
                f"expanding aggregate speedup={speedup:.2f}x "
                f"(old median={baseline_seconds:.1f}s/model; wall={wall_seconds:.1f}s)",
                flush=True,
            )
            if speedup < 4:
                raise RuntimeError("Expanding throughput did not meet the 4x target; contractive training was not started.")


if __name__ == "__main__":
    main()
