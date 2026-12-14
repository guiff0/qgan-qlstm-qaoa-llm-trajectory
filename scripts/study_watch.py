"""Read-only status view of a running study, from a second window, without touching the run.

    python -m scripts.study_watch                 # one status block for the experiment in logs/full_study_status.json
    python -m scripts.study_watch --watch 120     # a new block every 120 s (Ctrl+C stops the view, not the study)
    .\\run_study_color.ps1 -Watch                  # the same, in color

It reads logs/full_study_status.json (which scripts.study_runner rewrites after every finished run), the per-run logs in
logs/study/<experiment>/ and logs/study/<experiment>/failures.log, and prints the same block as the driver's dashboard.
A run counts as running when its log exists, it is still in the status file's 'remaining' list, and no failure was
recorded for it after its latest attempt started.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTEMPT_RE = re.compile(r"===== attempt started (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) =====")
FAIL_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s+(.*?) seed (\d+) exit")


def slug(model: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", model.lower())).strip("_")


def _ts(t: str) -> float:
    return time.mktime(time.strptime(t, "%Y-%m-%d %H:%M:%S"))


def last_attempt_start(path: str):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            starts = ATTEMPT_RE.findall(fh.read())
    except OSError:
        return None
    return _ts(starts[-1]) if starts else None


def failures(path: str) -> dict:
    out = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = FAIL_RE.match(line)
                if m:
                    out[(m.group(2), int(m.group(3)))] = _ts(m.group(1))
    except OSError:
        pass
    return out


def build(root: str = ROOT, experiment_id: str | None = None):
    from scripts.study_dashboard import StudyDashboard
    st = json.load(open(os.path.join(root, "logs", "full_study_status.json"), encoding="utf8"))
    exp = experiment_id or st.get("experiment_id")
    models, seeds = st["models"], st["seeds"]
    todo = [(r["model"], int(r["seed"])) for r in st.get("remaining", [])]
    study_dir = os.path.join(root, "logs", "study", exp) if exp else os.path.join(root, "logs", "study")
    log_path = lambda m, s: os.path.join(study_dir, f"{slug(m)}_seed{s}.log")   # noqa: E731
    failed = failures(os.path.join(study_dir, "failures.log"))
    D = StudyDashboard(models, seeds, lambda: todo, log_path, experiment_id=exp)
    firsts = []
    for m in models:
        for s in seeds:
            try:
                with open(log_path(m, s), encoding="utf-8", errors="replace") as fh:
                    found = ATTEMPT_RE.search(fh.read(4096))
                if found:
                    firsts.append(_ts(found.group(1)))
            except OSError:
                pass
    if firsts:
        D.t0 = min(firsts)                             # elapsed = since the first run of this experiment started
    for m, s in todo:
        t = last_attempt_start(log_path(m, s))
        if t is None:
            continue
        if failed.get((m, s), 0) >= t:
            continue                                   # its latest attempt already failed; it is queued for a retry
        D.active[(m, s)] = t
    D.workers = len(D.active) or None
    D.max_parallel_seen = len(D.active)
    return D, st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--watch", type=float, default=0.0, help="seconds between blocks; 0 = print once")
    a = ap.parse_args(argv)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    while True:
        try:
            D, st = build(ROOT, a.experiment)
            print(f"[watch] read-only view; status file updated {st.get('updated_utc', '?')} UTC; "
                  f"state '{st.get('state', '?')}'", flush=True)
            if D.active:
                D.snapshot()
            else:
                from scripts.study_dashboard import _emit
                _emit("\n".join(D.summary_lines()) + "\nrunning now: none found")
        except (OSError, ValueError, KeyError) as exc:
            print(f"[watch] cannot read the study status yet: {exc!r}", flush=True)
        if not a.watch:
            return 0
        time.sleep(a.watch)


if __name__ == "__main__":
    sys.exit(main())
