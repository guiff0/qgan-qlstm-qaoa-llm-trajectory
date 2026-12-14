"""Non-regression tests for the study tooling added on 13 Dec 2026.

Covered (each block names the bug it guards against):
  * src/utils/run_identity.unique_run_id     -- concurrent runs of one condition must never share a run_id
  * scripts/study_runner                     -- several runs of one condition at once, caps, RAM guard, stagger,
                                                status file after every run, thread count, argument hand-off
  * scripts/study_dashboard                  -- stale stage records, whole-log subtask count, nested stages,
                                                repeated stages, stale progress bars, typical-time ETA
  * scripts/checkpoint_set                   -- Reuse / Retrain: only the selected checkpoints move, with companions
  * scripts/adf_check                        -- staleness check and the unit-root results on known series
  * scripts/walk_forward_table_e3            -- Table E3 uses seed MEANS (Table 45 estimand) and the repo's DM wins
  * run_study_color.ps1                      -- launcher wiring that cannot be executed here (static checks)
  * freeze                                   -- none of the new files is a frozen pre-registration file
Everything runs in a temporary folder in a few seconds; no study run, data file or network access is needed.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import threading
import time
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# --------------------------------------------------------------------------------------------- run_identity
def _claim(log_dir):
    from src.utils.run_identity import unique_run_id
    return unique_run_id("QGAN-LLM", log_dir)


def test_run_id_unique_across_concurrent_processes(tmp_path):
    with ProcessPoolExecutor(8) as ex:
        ids = list(ex.map(_claim, [str(tmp_path)] * 24))
    assert len(set(ids)) == 24, "two runs of one condition got the same run_id"


def test_run_id_is_claimed_by_creating_its_log(tmp_path):
    rid = _claim(str(tmp_path))
    assert (tmp_path / f"{rid}.log").exists()
    assert _claim(str(tmp_path)) != rid


def test_run_id_skips_existing_artifacts(tmp_path):
    from src.utils import run_identity as ri
    first = ri.unique_run_id("QGAN-LLM", str(tmp_path))
    (tmp_path / f"{first}.json").write_text("{}")
    assert ri.unique_run_id("QGAN-LLM", str(tmp_path)) != first


# --------------------------------------------------------------------------------------------- study_runner
def _fake_rfs(durations=None, fail=()):
    """A stand-in for scripts.run_full_study with the functions study_runner uses."""
    m = types.SimpleNamespace()
    m.DASH, m.STATUS_FILE = None, "status.json"
    m.done, m.running, m.max_par, m.per_cond, m.envs, m.starts, m.status_writes = set(), [], [0], {}, [], [], []
    lk = threading.Lock()
    durations = durations or {}

    def remaining(models, seeds):
        return [(md, s) for s in seeds for md in models if (md, s) not in m.done]

    def worker_env(w):
        return {"OMP_NUM_THREADS": str(max(1, 8 // max(1, w)))}

    def _run_one(model, seed, config, env, lock):
        with lk:
            m.running.append(model)
            m.max_par[0] = max(m.max_par[0], len(m.running))
            m.per_cond[model] = max(m.per_cond.get(model, 0), m.running.count(model))
            m.envs.append(env["OMP_NUM_THREADS"])
            m.starts.append((model, time.time()))
        time.sleep(durations.get(model, 0.05))
        with lk:
            m.running.remove(model)
            if (model, seed) not in fail:
                m.done.add((model, seed))
        return (model, seed) not in fail

    def write_status(models, seeds, state, extra=None):
        m.status_writes.append((len(remaining(models, seeds)), dict(extra or {})))

    m.remaining, m.worker_env, m._run_one, m.write_status = remaining, worker_env, _run_one, write_status
    return m


@pytest.fixture
def runner(monkeypatch):
    from scripts import study_runner as sr
    monkeypatch.setattr(sr, "available_ram_gb", lambda: 64.0)
    monkeypatch.setitem(sr.OPTS, "stagger_s", 0.0)
    monkeypatch.setitem(sr.OPTS, "max_per_condition", 0)
    monkeypatch.setitem(sr.OPTS, "min_free_gb", 3.0)
    return sr


MODELS = ["QGAN-LLM", "Classical GAN-LLM", "Classical GAN-LLM (matched)", "QGAN-LLM (no noise)"]


def test_same_condition_runs_in_parallel(runner, monkeypatch):
    fake = _fake_rfs({"QGAN-LLM": 0.2, "QGAN-LLM (no noise)": 0.2})
    monkeypatch.setattr(runner, "rfs", fake)
    assert runner._run_pass_parallel(MODELS, 10, 53, None, 8) == 0
    assert fake.max_par[0] == 8
    assert fake.per_cond["QGAN-LLM"] >= 3, "only one run per condition again: quantum runs would go 2 at a time"
    assert not fake.remaining(MODELS, list(range(53, 63)))


def test_workers_cap_and_per_condition_cap(runner, monkeypatch):
    fake = _fake_rfs({"QGAN-LLM": 0.1, "QGAN-LLM (no noise)": 0.1})
    monkeypatch.setattr(runner, "rfs", fake)
    monkeypatch.setitem(runner.OPTS, "max_per_condition", 2)
    runner._run_pass_parallel(MODELS, 6, 53, None, 5)
    assert fake.max_par[0] <= 5
    assert max(fake.per_cond.values()) <= 2


def test_status_file_written_after_every_run(runner, monkeypatch):
    fake = _fake_rfs()
    monkeypatch.setattr(runner, "rfs", fake)
    runner._run_pass_parallel(MODELS, 3, 53, None, 4)
    assert len(fake.status_writes) >= 3, "status file only written at the start of a pass"
    assert fake.status_writes[-1][0] == 0          # the last write already shows the pass complete


def test_failed_run_returns_nonzero(runner, monkeypatch):
    fake = _fake_rfs(fail={("QGAN-LLM", 54)})
    monkeypatch.setattr(runner, "rfs", fake)
    assert runner._run_pass_parallel(MODELS, 2, 53, None, 4) == 1


def test_ram_guard_holds_starts(runner, monkeypatch):
    fake = _fake_rfs({"QGAN-LLM": 0.15})
    monkeypatch.setattr(runner, "rfs", fake)
    monkeypatch.setattr(runner, "available_ram_gb", lambda: 1.0)       # below the 3 GB threshold
    monkeypatch.setattr(runner, "wait", _short_wait(runner.wait))
    runner._run_pass_parallel(["QGAN-LLM"], 3, 53, None, 8)
    assert fake.max_par[0] == 1, "a new run started although memory was short"
    assert not fake.remaining(["QGAN-LLM"], [53, 54, 55]), "the study must still finish one run at a time"


def _short_wait(real_wait):
    def w(fs, timeout=None, return_when=None):
        return real_wait(fs, timeout=0.05 if timeout else None, return_when=return_when)
    return w


def test_stagger_between_starts_of_one_condition(runner, monkeypatch):
    fake = _fake_rfs({"QGAN-LLM": 0.3})
    monkeypatch.setattr(runner, "rfs", fake)
    monkeypatch.setitem(runner.OPTS, "stagger_s", 0.1)
    runner._run_pass_parallel(["QGAN-LLM"], 3, 53, None, 3)
    t = sorted(ts for _, ts in fake.starts)
    assert all(b - a >= 0.09 for a, b in zip(t, t[1:]))


def test_threads_grow_when_few_runs_remain(runner, monkeypatch):
    fake = _fake_rfs()
    monkeypatch.setattr(runner, "rfs", fake)
    runner._run_pass_parallel(["QGAN-LLM"], 2, 53, None, 8)
    assert set(fake.envs) == {"4"}, "2 runs on 8 CPUs should get 4 threads each, not 1"


def test_main_patches_driver_and_strips_own_arguments(monkeypatch):
    from scripts import study_runner as sr
    seen = {}
    fake = types.SimpleNamespace(main=lambda: seen.setdefault("argv", list(sys.argv)), _run_pass_parallel=None)
    monkeypatch.setattr(sr, "rfs", fake)
    sr.main(["--workers", "8", "--min-free-gb", "5", "--max-per-condition", "3", "--stagger", "2", "--no-prepare"])
    assert fake._run_pass_parallel is sr._run_pass_parallel
    assert seen["argv"][1:] == ["--workers", "8", "--no-prepare"]
    assert sr.OPTS["min_free_gb"] == 5 and sr.OPTS["max_per_condition"] == 3 and sr.OPTS["stagger_s"] == 2


def test_runner_matches_real_driver_interface():
    """study_runner relies on these names in scripts/run_full_study.py; a rename there must fail here, not mid-study."""
    from scripts import run_full_study as rfs
    for name in ("_run_one", "remaining", "worker_env", "write_status", "STATUS_FILE", "DASH", "main", "_run_pass_parallel"):
        assert hasattr(rfs, name), name
    import inspect
    assert list(inspect.signature(rfs._run_one).parameters) == ["model", "seed", "config", "env", "lock"]
    assert "_run_pass_parallel(" in inspect.getsource(rfs.main), "main no longer calls _run_pass_parallel by name"


# --------------------------------------------------------------------------------------------- dashboard
def _stage(t, ev, name, dur=""):
    return f"[2026-12-13 {t}] {ev:<6} {name}" + (f"  ({dur})" if dur else "") + "\n"


def _log(tmp_path, body, name="qgan_llm_seed53.log", sub="EXP-NOW"):
    d = tmp_path / "logs" / "study" / sub
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text("===== attempt started 2026-12-13 20:00:00 =====\n" + body, encoding="utf-8")
    return str(p)


def test_subtask_count_survives_large_logs(tmp_path):
    from scripts import study_dashboard as sd
    body = "".join(_stage("20:00:01", "START", f"s{i}") + ("x" * 3000 + "\n") + _stage("20:00:02", "DONE", f"s{i}", "1.0 s")
                   for i in range(40))
    info = sd.parse_log(_log(tmp_path, body))
    assert info["n_done"] == 40, "early DONE lines were cut off by a short tail read"


def test_nested_and_repeated_stages(tmp_path):
    from scripts import study_dashboard as sd
    body = (_stage("21:19:16", "START", "quantum resilience suite (total)")
            + _stage("21:19:16", "START", "resilience: CTR dense decoherence series")
            + _stage("22:44:22", "DONE", "resilience: CTR dense decoherence series", "85.1 min")
            + _stage("22:44:22", "START", "resilience: CTR dense decoherence series"))
    info = sd.parse_log(_log(tmp_path, body))
    assert info["open"][0] == "resilience: CTR dense decoherence series"
    assert info["occurrence"] == 2
    assert info["outer"] == ["quantum resilience suite (total)"]
    assert info["n_done"] == 1


def test_progress_bar_from_an_earlier_stage_is_not_shown(tmp_path):
    from scripts import study_dashboard as sd
    body = (_stage("20:40:53", "START", "attacks") + "\rPGD steps: 100%|##########| 40/40\n"
            + _stage("21:09:21", "DONE", "attacks", "28.5 min") + _stage("21:19:16", "START", "CTR series"))
    assert sd.parse_log(_log(tmp_path, body))["progress"] == ""
    body2 = body + "\rCTR: 40%|####      | 4/10\n"
    assert sd.parse_log(_log(tmp_path, body2))["progress"].startswith("CTR: 40%")


def test_only_latest_attempt_counts(tmp_path):
    from scripts import study_dashboard as sd
    p = _log(tmp_path, _stage("20:01:00", "START", "attacks") + _stage("20:11:00", "FAILED", "attacks", "after 10 min")
             + "===== attempt started 2026-12-13 20:40:00 =====\n" + _stage("20:40:53", "START", "attacks"))
    info = sd.parse_log(p)
    assert info["failed_stage"] is None and info["open"][0] == "attacks"


def test_reference_profile_and_eta_use_typical_run_times(tmp_path, monkeypatch):
    from scripts import study_dashboard as sd
    monkeypatch.setattr(sd, "ROOT", str(tmp_path))
    sd._REF_CACHE.clear()
    _log(tmp_path, _stage("20:00:00", "START", "a") + _stage("23:30:00", "DONE", "a", "3.5 h"), sub="EXP-OLD")
    cur = _log(tmp_path, _stage("22:00:00", "START", "a"))
    prof = sd.reference_profile(cur)
    assert prof["n_subtasks"] == 1 and abs(prof["minutes"] - 210) < 1
    models, seeds = ["QGAN-LLM", "Classical GAN-LLM"], list(range(53, 57))
    todo = [("QGAN-LLM", s) for s in seeds]
    D = sd.StudyDashboard(models, seeds, lambda: todo,
                          lambda m, s: str(tmp_path / "logs" / "study" / "EXP-NOW" / f"{'qgan_llm' if m == 'QGAN-LLM' else 'c'}_seed{s}.log"),
                          experiment_id="EXP-NOW", extra_lines_fn=lambda **k: [])
    D.workers = 4
    D.durations["Classical GAN-LLM"] = [30.0] * 4
    eta = D._eta(todo)
    assert "3.5 h" in eta, f"ETA must come from the typical 3.5 h quantum run, got: {eta}"


def test_pipeline_lines_hide_other_experiments(tmp_path):
    from scripts import study_dashboard as sd
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "study_driver_state.json").write_text(json.dumps({
        "calibrate": {"status": "ok", "experiment_id": None},
        "freeze": {"status": "failed", "experiment_id": None},
        "hypothesis": {"status": "failed", "experiment_id": "EXP-OTHER"},
        "main": {"status": "ok", "experiment_id": "EXP-NOW"}}))
    line = sd.pipeline_lines(root=str(tmp_path), experiment_id="EXP-NOW")[0]
    assert "freeze=pending" in line and "hypothesis=pending" in line
    assert "calibrate=ok" in line and "main=ok" in line


def test_dashboard_passes_its_experiment_id(tmp_path):
    from scripts import study_dashboard as sd
    got = {}
    D = sd.StudyDashboard(["A"], [1], lambda: [("A", 1)], lambda m, s: str(tmp_path / "x.log"), experiment_id="EXP-NOW",
                          extra_lines_fn=lambda experiment_id=None: (got.setdefault("id", experiment_id), [])[1])
    D.summary_lines()
    assert got["id"] == "EXP-NOW"


# --------------------------------------------------------------------------------------------- checkpoint_set
def _ckpt(d, stem, cond, seed, synth=True, ident=True):
    (d / f"{stem}.ckpt").write_bytes(b"x")
    if ident:
        (d / f"{stem}.ckpt.id.json").write_text(json.dumps({"condition": cond, "seed": seed}))
    if synth:
        (d / f"{stem}.synth.npy").write_bytes(b"y")


def test_checkpoint_archive_moves_only_selected(tmp_path):
    from scripts import checkpoint_set as cs
    d = tmp_path / "models"
    d.mkdir()
    _ckpt(d, "qgan_llm_aaa", "QGAN-LLM", 53)
    _ckpt(d, "qgan_llm_bbb", "QGAN-LLM (no noise)", 53)
    _ckpt(d, "qgan_llm_ccc", "QGAN-LLM", 70)                    # other seed: stays
    _ckpt(d, "qgan_llm_old", "?", 0, ident=False)               # unidentified: stays
    res = cs.archive(str(d), ["QGAN-LLM", "QGAN-LLM (no noise)"], [53], dest=str(tmp_path / "arch"))
    assert res["n_checkpoints"] == 2
    assert not (d / "qgan_llm_aaa.ckpt").exists() and not (d / "qgan_llm_aaa.synth.npy").exists()
    assert (tmp_path / "arch" / "qgan_llm_aaa.ckpt.id.json").exists()
    assert (d / "qgan_llm_ccc.ckpt").exists() and (d / "qgan_llm_old.ckpt").exists()
    man = json.load(open(tmp_path / "arch" / "manifest.json"))
    assert len(man["files"]) == 6


def test_checkpoint_list_counts(tmp_path, capsys, monkeypatch):
    from scripts import checkpoint_set as cs
    d = tmp_path / "models"
    d.mkdir()
    _ckpt(d, "qgan_llm_aaa", "QGAN-LLM", 53)
    monkeypatch.setattr(cs, "ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)              # cs.main changes the working directory; restore it after the test
    cs.main(["--list", "--conditions", "QGAN-LLM", "--seeds", "53-54", "--models-dir", str(d)])
    out = capsys.readouterr().out
    assert "1 of 2" in out and "missing seeds: [54]" in out


def test_parse_seeds():
    from scripts.checkpoint_set import parse_seeds
    assert parse_seeds("53-55,60") == [53, 54, 55, 60]


# --------------------------------------------------------------------------------------------- adf_check
def test_adf_staleness(tmp_path):
    from scripts import adf_check as ac
    raw = tmp_path / "raw.csv"
    proc = tmp_path / "proc"
    proc.mkdir()
    out = tmp_path / "adf.json"
    for f in [raw] + [proc / f"y_{s}.npy" for s in ("train", "val", "test")]:
        f.write_bytes(b"x")
    assert ac.is_stale(str(out), str(raw), str(proc))
    out.write_text("{}")
    os.utime(raw, (time.time() - 100, time.time() - 100))
    for s in ("train", "val", "test"):
        os.utime(proc / f"y_{s}.npy", (time.time() - 100, time.time() - 100))
    assert not ac.is_stale(str(out), str(raw), str(proc))


def test_adf_known_series(tmp_path):
    pytest.importorskip("statsmodels")
    from scripts import adf_check as ac
    rng = np.random.default_rng(0)
    res = {}
    walk = np.cumsum(rng.normal(size=3000))
    ac._adf("walk", walk, res, regression="c", autolag="AIC")
    ac._adf("diff", np.diff(walk), res, regression="c", autolag="AIC")
    assert res["walk"]["p"] > 0.05, "a random walk must not reject the unit root"
    assert res["diff"]["p"] < 0.001, "its differences must reject it"


# --------------------------------------------------------------------------------------------- Table E3
def test_table_e3_uses_seed_means(tmp_path):
    from scripts import walk_forward_table_e3 as e3
    per = []
    for seed, sk in zip(range(5), [1e-5, 2e-5, 3e-5, 4e-5, 100e-5]):
        for arm in ("linear", "classical_rf", "quantum"):
            per.append({"window": 1, "arm": arm, "seed": seed, "skill": sk})
    src = tmp_path / "wf.json"
    src.write_text(json.dumps({"per_run": per, "summary": {"windows": [
        {"window": 1, "test_start": 0, "test_end": 10, "n_seeds": 5, "quantum_beats": {"linear": 0, "classical_rf": 0}}]}}))
    t = e3.build(str(src))
    w = t["windows"][0]
    assert abs(w["quantum_mean"] - 22e-5) < 1e-12 and abs(w["quantum_median"] - 3e-5) < 1e-12
    assert w["seeds_quantum_beats_inputs"] == 0, "wins must come from the repository's DM test, not raw skill"


# --------------------------------------------------------------------------------------------- launcher (static)
PS1 = os.path.join(ROOT, "run_study_color.ps1")


@pytest.fixture
def ps1():
    if not os.path.exists(PS1):
        pytest.skip("run_study_color.ps1 not present")
    return open(PS1, encoding="utf-8").read()


def test_launcher_uses_new_scheduler_and_guard(ps1):
    assert '"scripts.study_runner"' in ps1
    assert "scripts\\.(run_full_study|study_runner)" in ps1, "the double-driver guard must know both drivers"


def test_launcher_generators_option(ps1):
    assert re.search(r'\[ValidateSet\("Reuse",\s*"Retrain"\)\]', ps1)
    assert '"scripts.checkpoint_set", "--archive"' in ps1 and '"scripts.checkpoint_set", "--list"' in ps1
    i = ps1.index('if ($Generators -eq "Retrain")')
    assert "$Fresh = $true" in ps1[i:i + 800], "Retrain must start a new experiment"


def test_launcher_embedded_python_has_no_double_quotes(ps1):
    # Windows PowerShell 5 strips embedded double quotes from native arguments, which broke python -c snippets
    for block in re.findall(r'python -c @"\r?\n(.*?)\r?\n"@', ps1, re.S):
        assert '"' not in block


def test_launcher_runs_adf_and_e3(ps1):
    assert '"scripts.adf_check", "--if-stale"' in ps1 and '"scripts.walk_forward_table_e3"' in ps1


# --------------------------------------------------------------------------------------------- freeze
NEW_FILES = ["scripts/study_runner.py", "scripts/study_watch.py", "scripts/study_dashboard.py", "scripts/checkpoint_set.py", "scripts/adf_check.py",
             "scripts/walk_forward_table_e3.py", "src/utils/run_identity.py", "run_study_color.ps1"]


def test_new_tooling_is_not_frozen():
    recs = sorted(glob.glob(os.path.join(ROOT, "results", "preregistration_*.json")))
    if not recs:
        pytest.skip("no pre-registration record in this checkout")
    frozen = set(json.load(open(recs[-1], encoding="utf8"))["file_sha256"])
    assert not frozen & set(NEW_FILES), "editing these files would now need a recorded deviation"


# --------------------------------------------------------------------------------------------- dashboard: tqdm output
TRAIN_LOG = ("Starting training run for QGAN-LLM (run_id=qgan_llm_20261214T041852Z)\n"
             "  epoch 9 batches: 100%|##########| 20/20 [00:15<00:00,  1.37batch/s]\x1b[A\x1b[A\n"
             "[2026-12-13 21:01:54] START  entanglement tomography\n"
             "[2026-12-13 21:01:54] DONE   entanglement tomography  (0.0 s)\n"
             "QGAN-LLM (12q) epochs:  33%|###3      | 10/30 [02:30<05:04, 15.23s/epoch]\x1b[A\n"
             "  epoch 10 batches:  15%|#5        | 3/20 [00:05<00:28,  1.69s/batch, d=4.2e-02]\x1b[A\x1b[A")


def test_training_progress_is_shown_without_control_codes(tmp_path):
    from scripts import study_dashboard as sd
    info = sd.parse_log(_log(tmp_path, TRAIN_LOG))
    assert info["training"] == "epoch 10/30 (33%)", "generator training must be visible before the first subtask"
    assert info["progress"].startswith("epoch 10 batches:")
    assert "\x1b" not in info["progress"]


def test_status_block_contains_no_cursor_movement(tmp_path, capsys):
    from scripts import study_dashboard as sd
    log = _log(tmp_path, TRAIN_LOG)
    D = sd.StudyDashboard(["QGAN-LLM"], [53], lambda: [("QGAN-LLM", 53)], lambda m, s: log,
                          experiment_id="EXP-NOW", extra_lines_fn=lambda **k: [])
    D.active[("QGAN-LLM", 53)] = time.time() - 120
    D.snapshot()
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\r" not in out, "escape codes in the status block overwrite the lines above"
    assert "generator training: epoch 10/30 (33%)" in out


def test_emit_strips_control_sequences(capsys):
    from scripts import study_dashboard as sd
    sd._emit("a\x1b[A\x1b[2Kb\rc")
    assert capsys.readouterr().out == "ab c\n"


# --------------------------------------------------------------------------------------------- study_watch
def test_watch_finds_running_and_skips_failed(tmp_path):
    from scripts import study_watch as sw
    exp = "EXP-W"
    d = tmp_path / "logs" / "study" / exp
    d.mkdir(parents=True)
    (tmp_path / "logs" / "full_study_status.json").write_text(json.dumps({
        "models": ["QGAN-LLM", "Classical GAN-LLM (matched)"], "seeds": [53, 54], "experiment_id": exp,
        "remaining": [{"model": "QGAN-LLM", "seed": 53}, {"model": "QGAN-LLM", "seed": 54},
                      {"model": "Classical GAN-LLM (matched)", "seed": 54}]}))
    (d / "qgan_llm_seed53.log").write_text("===== attempt started 2026-12-13 23:18:52 =====\n" + TRAIN_LOG)
    (d / "qgan_llm_seed54.log").write_text("===== attempt started 2026-12-13 23:18:58 =====\n")
    (d / "failures.log").write_text("2026-12-13 23:30:00  QGAN-LLM seed 54 exit 1 after 11 min  why: x\n")
    D, _ = sw.build(str(tmp_path))
    assert set(D.active) == {("QGAN-LLM", 53)}
    assert sw.slug("Classical GAN-LLM (matched)") == "classical_gan_llm_matched"
    assert sw.slug("QGAN-LLM (no noise)") == "qgan_llm_no_noise"


def test_launcher_has_watch_mode(ps1):
    assert "[switch]$Watch" in ps1 and "scripts.study_watch" in ps1
    assert ps1.index("if ($Watch)") < ps1.index("Another driver already running"), "the view must not hit the double-driver guard"


# --------------------------------------------------------------------------------------------- dry run
def test_checkpoint_archive_dry_run_moves_nothing(tmp_path, capsys, monkeypatch):
    from scripts import checkpoint_set as cs
    d = tmp_path / "models"
    d.mkdir()
    _ckpt(d, "qgan_llm_aaa", "QGAN-LLM", 53)
    monkeypatch.setattr(cs, "ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cs.main(["--archive", "--dry-run", "--conditions", "QGAN-LLM", "--seeds", "53", "--models-dir", str(d)])
    assert "would archive 1 of 1" in capsys.readouterr().out
    assert (d / "qgan_llm_aaa.ckpt").exists() and not (d / "archive").exists()


def test_adf_check_only_computes_nothing(tmp_path, capsys, monkeypatch):
    from scripts import adf_check as ac
    monkeypatch.setattr(ac, "ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    raw, proc = tmp_path / "raw.csv", tmp_path / "proc"
    proc.mkdir()
    for f in [raw] + [proc / f"y_{s}.npy" for s in ("train", "val", "test")]:
        f.write_bytes(b"x")
    assert ac.main(["--raw", str(raw), "--processed", str(proc), "--out", str(tmp_path / "o.json"), "--check-only"]) == 0
    assert "would run" in capsys.readouterr().out and not (tmp_path / "o.json").exists()


def test_launcher_dry_run_changes_nothing(ps1):
    i = ps1.index("if ($DryRun) {\n    Say \"[dry-run]") if "if ($DryRun) {\n    Say \"[dry-run]" in ps1 else ps1.index('Say "[dry-run]')
    launch = ps1.index("& python @py 2>&1")
    assert i < launch and "exit (" in ps1[i:launch], "the dry run must exit before the real launch"
    assert '"--dry-run"' in ps1 and '"--check-only"' in ps1
    assert "-and -not $DryRun" in ps1, "the dry run must be allowed while a study is running"
    j = ps1.index('if ($Fresh) {')
    assert "$DryRun" in ps1[j:j + 400], "the dry run must not archive results"


# --------------------------------------------------------------------------------------------- partial progress
def test_bar_shows_runs_in_progress():
    from scripts.study_dashboard import bar
    b = bar(0, 10, 10, partial=4 * 0.5)            # 4 runs half way
    assert b.startswith("[##--------]") is False and b.startswith("[>>--------]")
    assert b.endswith(" 20%")
    assert bar(4, 10, 10).startswith("[####------]")   # no runs in progress: unchanged


def test_condition_line_counts_running_runs(tmp_path, monkeypatch):
    from scripts import study_dashboard as sd
    models, seeds = ["QGAN-LLM"], [53, 54, 55, 56]
    D = sd.StudyDashboard(models, seeds, lambda: [("QGAN-LLM", s) for s in seeds], lambda m, s: str(tmp_path / f"q{s}.log"),
                          experiment_id="EXP-NOW", extra_lines_fn=lambda **k: [])
    monkeypatch.setattr(D, "_typical_minutes", lambda m: (200.0, "test"))
    now = time.time()
    D.active = {("QGAN-LLM", 53): now - 100 * 60, ("QGAN-LLM", 54): now - 100 * 60}
    line = [l for l in D.summary_lines() if l.strip().startswith("QGAN-LLM")][0]
    assert "done 0 | running 2 (~50% through) | queued 2" in line and "[>" in line
    overall = [l for l in D.summary_lines() if l.startswith("overall")][0]
    assert ">" in overall, "the overall bar must move while runs are in progress"


def test_launcher_bar_regex_accepts_progress_marks(ps1):
    assert "'\\[[#>\\-]{5,}\\]'" in ps1 and "'\\[(#*)(>*)(-*)\\]'" in ps1


# --------------------------------------------------------------------------------------------- % through
def _full_run_log(minutes_total=210.0):
    """A complete reference run: training (no stages) 9 min, attacks 21 min, a 100-min step, finish."""
    return ("[2026-11-25 21:08:00] START  attacks (FGSM/PGD/CW)\n[2026-11-25 21:29:00] DONE   attacks (FGSM/PGD/CW)  (21 min)\n"
            "[2026-11-25 21:29:00] START  resilience: CTR dense decoherence series\n"
            "[2026-11-25 23:09:00] DONE   resilience: CTR dense decoherence series  (100 min)\n"
            "[2026-11-26 00:29:00] START  latency measurement\n[2026-11-26 00:29:00] DONE   latency measurement  (0.1 s)\n")


def _write(tmp_path, sub, name, attempt, body):
    d = tmp_path / "logs" / "study" / sub
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(f"===== attempt started {attempt} =====\n" + body, encoding="utf-8")
    return str(p)


def test_interrupted_runs_are_not_used_as_reference(tmp_path, monkeypatch):
    from scripts import study_dashboard as sd
    monkeypatch.setattr(sd, "ROOT", str(tmp_path))
    sd._REF_CACHE.clear()
    _write(tmp_path, "EXP-OLD", "qgan_llm_seed53.log", "2026-11-25 20:59:00", _full_run_log())
    # a run stopped by Ctrl+C after 12 minutes of training, with only quick stages finished
    _write(tmp_path, "EXP-KILLED", "qgan_llm_seed54.log", "2026-12-13 23:18:36",
           "[2026-12-13 23:20:00] START  entanglement tomography\n[2026-12-13 23:20:00] DONE   entanglement tomography  (0.0 s)\n"
           "Traceback (most recent call last):\nKeyboardInterrupt\n")
    cur = _write(tmp_path, "EXP-NOW", "qgan_llm_seed53.log", "2026-12-13 23:31:40", "")
    prof = sd.reference_profile(cur)
    assert abs(prof["minutes"] - 210) < 1, "an interrupted run made the typical run look ~20 min long"
    assert prof["n_subtasks"] == 3


def test_percent_through_follows_the_step_not_the_clock(tmp_path, monkeypatch):
    from scripts import study_dashboard as sd
    monkeypatch.setattr(sd, "ROOT", str(tmp_path))
    sd._REF_CACHE.clear()
    _write(tmp_path, "EXP-OLD", "qgan_llm_seed53.log", "2026-11-25 20:59:00", _full_run_log())
    started = time.time() - 40 * 60
    t_attack = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 60))
    cur = _write(tmp_path, "EXP-NOW", "qgan_llm_seed53.log", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
                 f"[{t_attack}] START  attacks (FGSM/PGD/CW)\n")
    D = sd.StudyDashboard(["QGAN-LLM"], [53], lambda: [("QGAN-LLM", 53)], lambda m, s: cur, extra_lines_fn=lambda **k: [])
    f = D._fraction("QGAN-LLM", 53, started)
    # 40 min on the clock, but only 1 min into the attacks, which start ~9 min into a 210-min run: ~5%, not 19%
    assert 0.03 < f < 0.08, f


def test_progress_text_is_cut_before_a_glued_log_line(tmp_path):
    from scripts import study_dashboard as sd
    p = _log(tmp_path, "QGAN-LLM (12q) epochs:  7%|7  | 2/30 [00:40<09:20, 20s/epoch]2026-12-13 23:35:33,610 | INFO | x\n")
    assert sd.parse_log(p)["progress"].endswith("20s/epoch]")


def test_condition_counts_add_up(tmp_path):
    from scripts import study_dashboard as sd
    seeds = list(range(53, 63))
    todo = [("Q", s) for s in seeds] + [("C", s) for s in range(57, 63)]
    D = sd.StudyDashboard(["Q", "C"], seeds, lambda: todo, lambda m, s: str(tmp_path / f"{m}{s}.log"),
                          extra_lines_fn=lambda **k: [])
    D.workers = 4
    D.active = {("Q", s): time.time() for s in (53, 54, 55, 56)}
    lines = D.summary_lines()
    q = [l for l in lines if l.strip().startswith("Q ")][0]
    c = [l for l in lines if l.strip().startswith("C ")][0]
    assert "done 0 | running 4" in q and "queued 6" in q          # 0 + 4 + 6 = 10
    assert "done 4 | running 0 | queued 6" in c                     # 4 + 0 + 6 = 10
    assert any("worker slots are busy" in l for l in lines)
