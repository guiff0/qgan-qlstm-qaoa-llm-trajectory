r"""
Console dashboard for scripts/run_full_study.py (append-only output, safe in PowerShell and when redirected).

What it prints
  * a header every time the picture changes:
        [study] 8 conditions x 10 seeds = 80 runs; 80 remaining
        overall [######----------------------]  20/80  25%  elapsed 6.2 h  ETA 18.7 h
        QGAN-LLM                      ###.......  3/10
  * a banner when each run starts and when it ends (OK / FAIL, minutes, what it was doing when it failed)
  * every `interval` seconds, one block listing each ACTIVE run with its subtask, taken from the per-run
    log that src/utils/stage_log.py already writes ("[time] START <stage>" / "DONE <stage> (41.2 s)"):
        run 3/80  QGAN-LLM (ent-L6 full-d4) seed 46   running 3.1 h
            subtask 7: attacks (FGSM/PGD/CW)  since 03:41:07 (12.3 min)   | 6 subtasks done
            last progress: Epoch 14/50 ... 28%
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import threading
import time

STAGE_RE = re.compile(r"\[(?P<t>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]\s+(?P<ev>START|DONE|FAILED)\s+(?P<name>.*?)"
                      r"(?:\s+\((?:after )?(?P<dur>[\d.]+ (?:s|min|h))\))?\s*$")
BAR_RE = re.compile(r"\d+%\|")
# tqdm writes cursor-movement codes (ESC[A = "cursor up") into the run logs for its nested bars. Printed back on the
# console they move the cursor and overwrite the lines above, which garbled the status block. They are removed
# from everything read from a log and from everything the dashboard prints.
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
EPOCH_RE = re.compile(r"epochs?:\s*(?P<pct>\d+)%\|[^|]*\|\s*(?P<i>\d+)/(?P<n>\d+)")


def clean(text: str) -> str:
    """Remove terminal control sequences and stray control characters (keeps newlines)."""
    text = ANSI_RE.sub("", text)
    return "".join(ch for ch in text if ch in "\n\t" or ch >= " ")


def bar(done: int, total: int, width: int = 28, fill: str = "#", empty: str = "-", partial: float = 0.0) -> str:
    """[###>>>-----]  done/total  pct%   '#' = finished runs, '>' = the finished share of the runs in progress."""
    total = max(total, 1)
    n = int(round(width * min(done, total) / total))
    p = int(round(width * min(done + max(partial, 0.0), total) / total)) - n
    if partial > 0 and n < width:
        p = max(p, 1)                                  # runs in progress are always visible, however early
    p = max(0, min(p, width - n))
    pct = 100 * done // total if not partial else int(100 * min(done + partial, total) / total)
    return f"[{fill * n}{'>' * p}{empty * (width - n - p)}] {done:>3}/{total}  {pct:>3}%"


def fmt_dur(sec: float) -> str:
    if sec < 120:
        return f"{sec:.0f} s"
    if sec < 7200:
        return f"{sec / 60:.1f} min"
    return f"{sec / 3600:.1f} h"


_EMIT_LOCK = threading.Lock()


def _emit(text: str) -> None:
    """Write a multi-line block in one call, under a lock, so blocks from different threads never interleave."""
    text = "\n".join(clean(line.replace("\r", " ")) for line in text.split("\n"))
    with _EMIT_LOCK:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()


ATTEMPT_MARK = "===== attempt started"


def read_tail(path: str, nbytes: int = 8 * 1024 * 1024) -> str:
    """Last `nbytes` of a run log, cut to the LATEST attempt (a retried run appends to the same log)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - nbytes))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return text.rsplit(ATTEMPT_MARK, 1)[-1]          # starts with " <time> =====" when the log has an attempt mark


def _ts(t: str) -> float:
    try:
        return time.mktime(time.strptime(t, "%Y-%m-%d %H:%M:%S"))
    except (TypeError, ValueError):
        return 0.0


def parse_log(path: str) -> dict:
    """Subtask state of the LATEST attempt in a run log.

    open      innermost stage still running: (name, start time "YYYY-mm-dd HH:MM:SS")
    outer     the stages it is nested in (e.g. "quantum resilience suite (total)")
    n_done    finished stages; occurrence = how many times this stage name has started (a stage that runs twice,
              such as the CTR series for the clean and the attacked circuit, shows "2nd")
    progress  the last progress bar written AFTER the open stage started (an older bar belongs to an earlier stage
              and is not shown); "" when the stage has no progress bar
    stages    [(name, start_ts, end_ts)] of finished stages, for typical durations
    first_ts / last_ts   first START and last event of the attempt; log_age = seconds since the log was written
    The whole attempt is read (an attempt log is ~0.3 MB), so early DONE lines are never cut off and the count
    does not drop as the log grows."""
    raw_text = read_tail(path)
    am = re.match(r"\s*(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", raw_text)
    attempt_ts = _ts(am.group(1)) if am else 0.0
    text = ANSI_RE.sub("", raw_text)
    crashed = ("Traceback (most recent call last)" in text) or ("KeyboardInterrupt" in text)
    stack, n_done, failed, finished, starts = [], 0, None, [], {}
    first_ts = last_ts = 0.0
    open_pos = 0
    pos = 0
    norm = text.replace("\r", "\n")
    for line in norm.splitlines(keepends=True):
        pos += len(line)
        m = STAGE_RE.search(line.rstrip("\n"))
        if not m:
            continue
        ev, name, t = m.group("ev"), m.group("name").strip(), m.group("t")
        tt = _ts(t)
        first_ts = first_ts or tt
        last_ts = tt or last_ts
        if ev == "START":
            starts[name] = starts.get(name, 0) + 1
            stack.append((name, t, starts[name]))
            open_pos = pos
        elif ev == "DONE":
            n_done += 1
            for k in range(len(stack) - 1, -1, -1):          # close the innermost open stage of that name
                if stack[k][0] == name:
                    finished.append((name, _ts(stack[k][1]), tt, stack[k][2]))
                    del stack[k]
                    break
            open_pos = pos
        else:
            failed = name
            stack = [x for x in stack if x[0] != name]
            open_pos = pos
    tail = norm[open_pos:]
    # a log line can follow a progress bar without a newline ("...g=3.9e+00]2026-12-13 23:35:33,610 | INFO ...")
    segs = [re.split(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", clean(c))[0].strip()
            for c in tail.replace("\n", "\r").split("\r")]
    bars = [c for c in segs if BAR_RE.search(c)]
    epochs = [EPOCH_RE.search(c) for c in segs]
    epochs = [m for m in epochs if m]
    training = None
    if epochs and not stack:
        e = epochs[-1]
        training = f"epoch {e.group('i')}/{e.group('n')} ({e.group('pct')}%)"
    batch = [c for c in bars if not EPOCH_RE.search(c)]
    try:
        age = time.time() - os.path.getmtime(path)
    except OSError:
        age = None
    inner = stack[-1] if stack else None
    return {"open": (inner[0], inner[1]) if inner else None, "occurrence": inner[2] if inner else 0,
            "outer": [x[0] for x in stack[:-1]], "n_done": n_done, "failed_stage": failed,
            "progress": (batch[-1] if training and batch else (bars[-1] if bars else ""))[:110], "stages": finished,
            "training": training, "attempt_ts": attempt_ts, "crashed": crashed,
            "first_ts": first_ts, "last_ts": last_ts, "log_age": age}


def _slug_of_log(path: str) -> str:
    return re.sub(r"_seed\d+\.log$", "", os.path.basename(path))


_REF_CACHE: dict = {}


def reference_profile(log_path: str, root: str = None) -> dict:
    """Typical COMPLETE run of the same condition, from logs of earlier experiments under logs/study/ (same file name
    <condition slug>_seed<N>.log). A log counts only when its latest attempt ran to the end: no traceback or Ctrl+C,
    no failed or open stage, and as many finished subtasks as the most complete log (an interrupted run, e.g. one
    stopped during training, would otherwise make a 3.5 h run look like 20 min).

    n_subtasks     subtasks of a complete run
    minutes        attempt start -> last event, median over complete runs
    stage_minutes  (stage, occurrence) -> (min, max) duration
    offsets        (stage, occurrence) -> median minutes from attempt start to that stage's start (for "% through")
    """
    slug = _slug_of_log(log_path)
    if slug in _REF_CACHE:
        return _REF_CACHE[slug]
    root = root or ROOT
    here = os.path.abspath(log_path)
    cands = [p for p in glob.glob(os.path.join(root, "logs", "study", "**", f"{slug}_seed*.log"), recursive=True)
             if os.path.abspath(p) != here and os.path.dirname(os.path.abspath(p)) != os.path.dirname(here)]
    cands = sorted(cands, key=lambda p: os.path.getmtime(p), reverse=True)[:40]
    infos = []
    for p in cands:
        info = parse_log(p)
        if info["failed_stage"] or info["open"] or info["crashed"] or not info["stages"]:
            continue
        infos.append(info)
    prof = {"stage_minutes": {}, "offsets": {}}
    if not infos:
        _REF_CACHE[slug] = prof
        return prof
    full = max(i["n_done"] for i in infos)
    infos = [i for i in infos if i["n_done"] == full][:8]
    tot, per, off = [], {}, {}
    for info in infos:
        start = info["attempt_ts"] or info["first_ts"]
        if start and info["last_ts"] > start:
            tot.append((info["last_ts"] - start) / 60)
        for name, a, b, occ in info["stages"]:
            if a and b >= a:
                per.setdefault((name, occ), []).append((b - a) / 60)
                if start:
                    off.setdefault((name, occ), []).append((a - start) / 60)
    med = lambda v: sorted(v)[len(v) // 2]   # noqa: E731
    prof["n_subtasks"] = full
    if tot:
        prof["minutes"] = med(tot)
    prof["stage_minutes"] = {k: (min(v), max(v)) for k, v in per.items()}
    prof["offsets"] = {k: med(v) for k, v in off.items()}
    _REF_CACHE[slug] = prof
    return prof


def _ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


RUN_ID_RE = re.compile(r"run_id=([A-Za-z0-9_.\-]+)")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_STAGES = ("calibrate", "freeze", "main", "feature_map", "matrix", "hypothesis", "temporal", "screen")


def read_run_id(path: str, nbytes: int = 262144) -> str | None:
    """run_id of the LATEST attempt, from the line src.experiments.run_all writes at the start of the run
    ("Starting training run for <model> (run_id=<slug>_<UTC>)"). None until the run has reached that line."""
    try:
        with open(path, "rb") as f:
            head = f.read(nbytes).decode("utf-8", errors="replace")
    except OSError:
        return None
    m = RUN_ID_RE.findall(head.rsplit(ATTEMPT_MARK, 1)[-1])
    return m[-1] if m else None


def feature_map_files(root: str = ROOT) -> list[str]:
    """Canonical feature_map_advantage files, excluding __ history copies."""
    result = []
    base = os.path.join(root, "results", "feature_map_advantage.json")
    if os.path.isfile(base):
        result.append(base)
    result += [f for f in sorted(glob.glob(os.path.join(root, "results", "feature_map_advantage_q*.json")))
               if "__" not in os.path.basename(f)]
    return result


def pipeline_lines(root: str = ROOT, experiment_id: str = None) -> list[str]:
    """Where the study is in its stages, and the three-arm feature-map / matrix results found on disk.
    The three-arm stages are run by scripts.run_study (stages feature_map and matrix), AFTER the main runs."""
    out = []
    try:
        with open(os.path.join(root, "results", "study_driver_state.json"), encoding="utf8") as fh:
            state = json.load(fh)
    except (OSError, ValueError):
        state = {}
    _fm_files = feature_map_files(root)
    _fm_files_present = bool(_fm_files)
    marks = []
    for st in PIPELINE_STAGES:
        entry = state.get(st) or {}
        s = entry.get("status")
        # A record from another experiment -- or one with no experiment id at all, which scripts.run_study writes for
        # freeze/calibrate -- says nothing about this run (results/study_driver_state.json is committed to git, so it
        # can come from another machine). Show it as pending. calibrate is a property of the config, so its 'ok' stays.
        if experiment_id and entry.get("experiment_id") != experiment_id and not (st == "calibrate" and s == "ok"):
            s = None
        if st == "feature_map" and s is None and _fm_files_present:
            marks.append("feature_map=ok (file on disk)")
        else:
            marks.append(f"{st}={'ok' if s == 'ok' else s or 'pending'}")
    out.append("  stages: " + "  ".join(marks))
    files = _fm_files
    if not files:
        out.append("  three-arm feature-map (linear / classical RF / quantum): not run yet (stage feature_map, after the main runs)")
    for fp in files:
        label = os.path.basename(fp)[len("feature_map_advantage_"):-len(".json")] or "(unsuffixed)"
        try:
            with open(fp, encoding="utf8") as fh:
                rows = json.load(fh).get("per_run", [])
            seeds = {r.get("seed") for r in rows}
            arms = {r.get("arm") for r in rows if r.get("arm")}
            out.append(f"  three-arm feature-map {label}: {len(seeds)} seed(s) x {len(arms) or '?'} arm(s) = {len(rows)} rows")
        except (OSError, ValueError):
            out.append(f"  three-arm feature-map {label}: file present but unreadable")
    wfiles = [f for f in sorted(glob.glob(os.path.join(root, "results", "walk_forward_q*.json"))) if "__" not in os.path.basename(f)]
    if not wfiles:
        out.append("  walk-forward windows (3 arms, same seeds): not run yet (python -m scripts.run_walk_forward)")
    for fp in wfiles:
        try:
            with open(fp, encoding="utf8") as fh:
                dd = json.load(fh)
            sm = dd.get("summary", {})
            out.append(f"  walk-forward {os.path.basename(fp)[13:-5]}: {sm.get('n_windows_run')} window(s); quantum beats both controls in "
                       f"{sm.get('windows_quantum_beats_both')}")
        except (OSError, ValueError):
            out.append(f"  walk-forward {os.path.basename(fp)}: unreadable")
    mx = os.path.join(root, "results", "three_arm_matrix.json")
    out.append("  three-arm matrix: " + ("results/three_arm_matrix.json present" if os.path.isfile(mx) else "not run yet (stage matrix)"))
    return out


class StudyDashboard:
    def __init__(self, models, seeds, remaining_fn, log_path_fn, interval: float = 120.0, experiment_id=None,
                 extra_lines_fn=None):
        self.experiment_id = experiment_id
        self.extra_lines_fn = extra_lines_fn if extra_lines_fn is not None else pipeline_lines
        self.models, self.seeds = list(models), list(seeds)
        self.remaining_fn, self.log_path_fn = remaining_fn, log_path_fn
        self.interval, self.t0 = interval, time.time()
        self.n_start = len(self.remaining_fn())
        self.active: dict[tuple, float] = {}     # (model, seed) -> start time
        self.durations: dict[str, list] = {}      # model -> seconds of runs finished OK in this session
        self.workers = None                        # set by the driver: runs allowed at once
        self.max_parallel_seen = 0
        self.failures: list[tuple] = []          # (model, seed, one-line diagnosis) of attempts that failed
        self._lock, self._stop = threading.Lock(), threading.Event()

    # ---- overall picture ------------------------------------------------------------------------
    def summary_lines(self, per_condition: bool = True, with_pipeline: bool = True) -> list[str]:
        """Experiment id, overall progress (done / total / remaining), per-condition counts, stage + three-arm status."""
        todo = self.remaining_fn()
        total = len(self.models) * len(self.seeds)
        done = total - len(todo)
        done_now = self.n_start - len(todo)
        elapsed = time.time() - self.t0
        with self._lock:
            n_running = len(self.active)
            act = dict(self.active)
        fracs = {k: self._fraction(k[0], k[1], t) for k, t in act.items()}
        eta = "all runs done" if not todo else self._eta(todo)
        lines = [f"[experiment] {self.experiment_id or 'legacy (no experiment id)'}",
                 f"[study] {len(self.models)} conditions x {len(self.seeds)} seeds = {total} runs; {len(todo)} remaining",
                 f"overall {bar(done, total, partial=sum(fracs.values()))}  elapsed {fmt_dur(elapsed)}  {eta}",
                 f"  required {total} | done {done} | remaining {len(todo)} (running now {n_running}, queued {max(len(todo) - n_running, 0)})"]
        if per_condition:
            left = {}
            for m, _ in todo:
                left[m] = left.get(m, 0) + 1
            for m in self.models:
                part = [f for (mm, _), f in fracs.items() if mm == m]
                n_done = len(self.seeds) - left.get(m, 0)
                n_queued = left.get(m, 0) - len(part)
                # every run of the condition is in exactly one bucket: done + running + queued = seeds
                extra = f"   done {n_done} | running {len(part)}"
                if part:
                    extra += f" (~{100 * sum(part) / len(part):.0f}% through)"
                extra += f" | queued {n_queued}"
                lines.append(f"  {m:<34}{bar(n_done, len(self.seeds), 10, partial=sum(part))}{extra}")
            if busy_note := self._queue_note(todo, act):
                lines.append(busy_note)
        if with_pipeline and self.extra_lines_fn:
            try:
                try:
                    lines += self.extra_lines_fn(experiment_id=self.experiment_id)   # filter stale stage records
                except TypeError:          # a custom extra_lines_fn without that keyword
                    lines += self.extra_lines_fn()
            except Exception:      # noqa: BLE001  -- a display bug must never stop a 12-day study
                pass
        done_set = {(m, s) for m in self.models for s in self.seeds} - set(todo)
        pending = [f for f in self.failures if (f[0], f[1]) not in done_set]
        if pending:
            lines.append(f"retry queue ({len(pending)} failed attempt(s), retried on the next pass):")
            lines += [f"  ! {m} seed {s}: {why.removeprefix('why: ')[:150]}" for m, s, why in pending[-5:]]
        return lines

    def _typical_minutes(self, model: str):
        """Minutes one run of `model` takes: median of the runs finished in this session, else earlier experiments."""
        own = sorted(self.durations.get(model, []))
        if own:
            return own[len(own) // 2] / 60, "this session"
        seed = self.seeds[0] if self.seeds else 0
        prof = reference_profile(self.log_path_fn(model, seed))
        if prof.get("minutes"):
            return prof["minutes"], "earlier runs"
        return None, None

    def _queue_note(self, todo, act) -> str:
        """Why queued runs wait: when every worker is busy, short runs (classical, ~1.5 min) queue behind long ones."""
        queued = [(m, s) for m, s in todo if (m, s) not in act]
        if not queued or not self.workers or len(act) < self.workers:
            return ""
        return (f"  queued runs start as soon as one of the {self.workers} running runs finishes "
                f"(all {self.workers} worker slots are busy)")

    def _fraction(self, model: str, seed: int, started: float) -> float:
        """How far a running run is, 0..0.99, measured by the STEP it has reached, not by the clock, so a slower machine
        (1 thread per run) shows slower progress instead of hitting 99% early:
            (typical minutes before the current step + minutes in it, capped at that step's typical length)
            / typical minutes of a complete run.
        During generator training (before the first step): elapsed, capped at the typical start of the first step.
        Without any reference run: finished subtasks / typical number; else elapsed / typical minutes."""
        try:
            log = self.log_path_fn(model, seed)
            prof = reference_profile(log)
            total = prof.get("minutes")
            info = parse_log(log)
            offs = prof.get("offsets") or {}
            if total and offs:
                if info["open"]:
                    key = (info["open"][0], info["occurrence"])
                    if key in offs:
                        lo, hi = prof["stage_minutes"].get(key, (0.0, 0.0))
                        inside = max(time.time() - _ts(info["open"][1]), 0) / 60
                        return max(0.0, min((offs[key] + min(inside, hi)) / total, 0.99))
                done_keys = [(n, o) for n, _, _, o in info["stages"] if (n, o) in offs]
                if done_keys:
                    last = max(offs[k] + prof["stage_minutes"].get(k, (0, 0))[1] for k in done_keys)
                    return max(0.0, min(last / total, 0.99))
                first = min(offs.values())
                el = (time.time() - (info["attempt_ts"] or started)) / 60
                return max(0.0, min(min(el, first) / total, 0.99))
            if prof.get("n_subtasks"):
                return max(0.0, min(info["n_done"] / prof["n_subtasks"], 0.99))
            mins, _ = self._typical_minutes(model)
            if mins:
                return max(0.0, min((time.time() - started) / 60 / mins, 0.99))
        except Exception:  # noqa: BLE001  -- display only
            pass
        return 0.0

    def _eta(self, todo) -> str:
        """Remaining wall-clock time from typical run times per condition (a classical run takes ~0.5 min and a
        quantum run several hours, so 'elapsed / runs done' is useless here), spread over the runs that execute at
        once. Approximate: assumes the current degree of parallelism holds."""
        with self._lock:
            act = dict(self.active)
        work, longest, unknown = 0.0, 0.0, set()
        for m, s in todo:
            mins, _ = self._typical_minutes(m)
            if mins is None:
                unknown.add(m)
                continue
            if (m, s) in act:
                left = max(mins * (1 - self._fraction(m, s, act[(m, s)])), 1.0)
            else:
                left = mins
            work += left
            longest = max(longest, left)
        par = max(1, min(self.workers or len(act) or 1, len(todo)))
        if self.max_parallel_seen:
            par = max(1, min(par, self.max_parallel_seen))
        if not work and unknown:
            return "ETA n/a (no finished run of " + ", ".join(sorted(unknown)) + " yet)"
        est = max(work / par, longest) * 60
        note = f" + unknown for {', '.join(sorted(unknown))}" if unknown else ""
        return f"ETA ~{fmt_dur(est)}{note} (typical run times, {par} at a time)"

    def header(self, per_condition: bool = True) -> None:
        _emit("\n" + "\n".join(self.summary_lines(per_condition)))

    # ---- per-run banners ------------------------------------------------------------------------
    def run_started(self, model: str, seed: int, log: str) -> None:
        with self._lock:
            self.active[(model, seed)] = time.time()
            self.max_parallel_seen = max(self.max_parallel_seen, len(self.active))
            idx = len(self.models) * len(self.seeds) - len(self.remaining_fn()) + len(self.active)
        _emit("\n" + "=" * 78 + f"\n>>> START  run {idx}/{len(self.models) * len(self.seeds)}  "
              f"{model}  seed {seed}\n    experiment: {self.experiment_id or 'legacy'}   "
              f"run_id: assigned when the run starts (shown in the next status block)\n    log: {log}\n" + "=" * 78)

    def run_finished(self, model: str, seed: int, ok: bool, rc: int, log: str, diagnosis: str = "") -> None:
        with self._lock:
            t = self.active.pop((model, seed), time.time())
            if ok:
                self.durations.setdefault(model, []).append(time.time() - t)
        info = parse_log(log)
        verdict = "OK  " if ok else "FAIL"
        lines = [f"<<< {verdict}  {model}  seed {seed}  exit {rc}  in {fmt_dur(time.time() - t)}  "
                 f"({info['n_done']} subtasks done)",
                 f"    experiment: {self.experiment_id or 'legacy'}   run_id: {read_run_id(log) or 'n/a'}"]
        if not ok:
            if diagnosis:
                lines.append(f"    {diagnosis}")
                self.failures.append((model, seed, diagnosis))
            lines.append(f"    log: {log}")
        _emit("\n" + "-" * 78 + "\n" + "\n".join(lines) + "\n" + "-" * 78)
        self.header()

    # ---- live subtasks --------------------------------------------------------------------------
    def snapshot(self) -> None:
        with self._lock:
            act = dict(self.active)
        if not act:
            return
        # ONE write for the whole block: several threads and the run logs share one console, and separate print()
        # calls interleave there (that is what garbled the old block).
        out = ["", "~" * 30 + f" status {time.strftime('%H:%M:%S')} " + "~" * 30] + self.summary_lines(per_condition=True)
        out.append("running now:")
        for (model, seed), t in sorted(act.items(), key=lambda kv: kv[1]):
            log = self.log_path_fn(model, seed)
            info = parse_log(log)
            prof = reference_profile(log)
            of = f" of ~{prof['n_subtasks']}" if prof.get("n_subtasks") else ""
            out.append(f"  {model} seed {seed}   running {fmt_dur(time.time() - t)}   run_id: {read_run_id(log) or 'starting...'}")
            if info["open"]:
                name, since = info["open"]
                occ = f" ({_ordinal(info['occurrence'])} time)" if info["occurrence"] > 1 else ""
                typ = prof.get("stage_minutes", {}).get((name, info["occurrence"]))
                typ_s = (f"   typically {typ[0]:.0f}-{typ[1]:.0f} min" if typ and typ[1] - typ[0] >= 1
                         else (f"   typically ~{typ[0]:.0f} min" if typ else ""))
                run_for = fmt_dur(max(time.time() - _ts(since), 0)) if _ts(since) else "?"
                out.append(f"      subtask {info['n_done'] + 1}{of}: {name}{occ}   since {since[11:]} ({run_for}){typ_s}"
                           f"   | {info['n_done']} done")
                if info["outer"]:
                    out.append(f"      inside: {' > '.join(info['outer'])}")
            elif info.get("training"):
                out.append(f"      generator training: {info['training']}   | {info['n_done']}{of} subtasks done")
            else:
                out.append(f"      between subtasks   | {info['n_done']}{of} subtasks done")
            if info["progress"]:
                out.append(f"      progress: {info['progress']}")
            elif info["open"]:
                age = info["log_age"]
                el = max(time.time() - _ts(info["open"][1]), 0) / 60 if _ts(info["open"][1]) else None
                verdict = ""
                if typ and el is not None:
                    verdict = ("  (normal: within the typical time for this step)" if el <= typ[1] * 1.5
                               else "  (longer than usual: check that python.exe is still using CPU in Task Manager)")
                out.append("      progress: this step writes no progress bar"
                           + (f"; log last written {fmt_dur(age)} ago" if age is not None else "") + verdict)
        _emit("\n".join(out) + "\n")

    def start_monitor(self) -> None:
        def loop():
            while not self._stop.wait(self.interval):
                try:
                    self.snapshot()
                except Exception:      # noqa: BLE001  -- a display bug must never stop a 12-day study
                    pass
        threading.Thread(target=loop, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
