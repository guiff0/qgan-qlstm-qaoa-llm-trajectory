"""Parallel driver for the confirmatory study: scripts.run_full_study with a better scheduler.

    python -m scripts.study_runner --base-seed 53 --n-runs 10 --workers 8 --config config/default_config.yaml \
        --no-prepare --experiment-id EXP-...          (same arguments as scripts.run_full_study, plus the three below)

What it changes (scripts/run_full_study.py itself is a frozen pre-registration file and is not edited; this module
replaces its scheduling function at run time):

  * Several runs of the SAME condition may run at once. run_full_study allowed one run per condition, so once the
    two classical conditions were done, only 2 quantum runs ran however many workers were asked for. The reason it
    gave -- two runs of one condition could claim the same run_id in the same second -- is removed in
    src/utils/run_identity.py (the run_id is now claimed atomically by creating its log file), and starts of the same
    condition are also spaced by --stagger seconds. Each run already has its own checkpoint (the file name carries a
    hash of config + seed) and the results CSV is written under a file lock.
  * Memory guard: a new run starts only while at least --min-free-gb of RAM is free (checked again every minute).
  * Threads per run = logical CPUs / runs that can actually run at once, so the last few runs get more threads.
  * logs/full_study_status.json is rewritten after EVERY finished run (run_full_study wrote it only at the start of
    a pass, so 'completed' stayed at 0 for the whole pass).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from scripts import run_full_study as rfs

OPTS = {"max_per_condition": 0, "min_free_gb": 3.0, "stagger_s": 3.0}


def available_ram_gb():
    """Free physical memory in GB, or None when it cannot be read."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullAvailPhys / 1024 ** 3
            return None
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 ** 2
    except Exception:  # noqa: BLE001
        return None
    return None


def _status(models, seeds, lock, active) -> None:
    try:
        with lock:
            rfs.write_status(models, seeds, "running",
                             {"running_now": [{"model": m, "seed": s} for m, s in sorted(active.values(), key=str)],
                              "written_by": "scripts.study_runner (after every finished run)"})
    except Exception as exc:  # noqa: BLE001  -- bookkeeping must never stop the study
        print(f"[status] could not write {rfs.STATUS_FILE}: {exc!r}", flush=True)


def _run_pass_parallel(models, n_runs, base_seed, config, workers: int) -> int:
    seeds = [base_seed + i for i in range(n_runs)]
    todo = rfs.remaining(models, seeds)
    lock = threading.Lock()
    cap = OPTS["max_per_condition"] or workers
    if rfs.DASH is not None:
        rfs.DASH.workers = workers
    ram = available_ram_gb()
    print(f"[workers] {len(todo)} runs, up to {workers} at a time (up to {cap} of one condition), "
          f"starts of one condition at least {OPTS['stagger_s']:.0f} s apart; a run starts only with "
          f">= {OPTS['min_free_gb']:.1f} GB RAM free (now {'unknown' if ram is None else f'{ram:.1f} GB'})", flush=True)
    pending, active, results = list(todo), {}, []
    last_start: dict[str, float] = {}
    ram_note = False

    def run_and_report(model, seed, env):
        ok = rfs._run_one(model, seed, config, env, lock)
        return ok

    with ThreadPoolExecutor(max_workers=workers) as ex:
        while pending or active:
            i = 0
            while len(active) < workers and i < len(pending):
                model, seed = pending[i]
                if sum(1 for m, _ in active.values() if m == model) >= cap:
                    i += 1
                    continue
                if active:
                    free = available_ram_gb()
                    if free is not None and free < OPTS["min_free_gb"]:
                        if not ram_note:
                            print(f"[workers] {free:.1f} GB RAM free (< {OPTS['min_free_gb']:.1f} GB): holding the next "
                                  f"start until memory frees up ({len(active)} running)", flush=True)
                            ram_note = True
                        break
                ram_note = False
                gap = time.time() - last_start.get(model, 0.0)
                if gap < OPTS["stagger_s"]:
                    time.sleep(OPTS["stagger_s"] - gap)
                pending.pop(i)
                n_par = max(1, min(workers, len(pending) + len(active) + 1))
                env = rfs.worker_env(n_par)
                env["PIPELINE_CONCURRENT_JOBS"] = str(n_par)
                fut = ex.submit(run_and_report, model, seed, env)
                active[fut] = (model, seed)
                last_start[model] = time.time()
            if not active:
                break
            done, _ = wait(list(active), timeout=60, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    results.append(bool(fut.result()))
                except Exception as exc:  # noqa: BLE001
                    m, s = active[fut]
                    print(f"[workers] {m} seed {s}: driver error {exc!r}", flush=True)
                    results.append(False)
                del active[fut]
            if done:
                _status(models, seeds, lock, active)
    return 0 if all(results) else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--max-per-condition", type=int, default=0, help="0 = no limit beyond --workers")
    ap.add_argument("--min-free-gb", type=float, default=3.0)
    ap.add_argument("--stagger", type=float, default=3.0)
    own, rest = ap.parse_known_args(argv)
    OPTS.update(max_per_condition=own.max_per_condition, min_free_gb=own.min_free_gb, stagger_s=own.stagger)
    rfs._run_pass_parallel = _run_pass_parallel        # run_full_study looks this name up when each pass starts
    sys.argv = [sys.argv[0]] + rest
    r = rfs.main()
    return r if isinstance(r, int) else 0


if __name__ == "__main__":
    sys.exit(main())
