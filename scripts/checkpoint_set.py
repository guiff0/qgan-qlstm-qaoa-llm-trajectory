"""List or archive the trained-generator checkpoints of a study, so the next launch either REUSES them or RETRAINS.

    python -m scripts.checkpoint_set --list                        # what exists for the 4 conditions x seeds 53-62
    python -m scripts.checkpoint_set --archive                     # move them to models/archive/<time>/ (nothing is deleted)
    python -m scripts.checkpoint_set --archive --conditions "QGAN-LLM,QGAN-LLM (no noise)" --seeds 53-62

How a run decides: src/baselines/*.py resumes from models/<prefix>_<fingerprint>.ckpt when one exists for the same
config and seed ("training already complete -- skipping to evaluation"). With the checkpoint moved away, the run trains
the generator from epoch 0. The matching .ckpt.id.json (condition + seed, written by src/utils/checkpoint_identity.py)
identifies a checkpoint; the .synth.npy next to it caches the synthetic rows drawn from that generator and is moved
with it, so retrained runs also regenerate their synthetic data. Checkpoints without an .id.json are listed as
'unidentified' and never moved.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONDITIONS = ["QGAN-LLM", "Classical GAN-LLM", "Classical GAN-LLM (matched)", "QGAN-LLM (no noise)"]


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def find(models_dir: str, conditions, seeds) -> dict:
    """{'matched': [(ckpt path, condition, seed)], 'unidentified': [ckpt path]}"""
    want = {(c, int(s)) for c in conditions for s in seeds}
    matched, unidentified = [], []
    for ck in sorted(glob.glob(os.path.join(models_dir, "*.ckpt"))):
        idf = ck + ".id.json"
        if not os.path.isfile(idf):
            unidentified.append(ck)
            continue
        try:
            ident = json.load(open(idf, encoding="utf8"))
        except (OSError, ValueError):
            unidentified.append(ck)
            continue
        key = (ident.get("condition"), int(ident.get("seed", -1)))
        if key in want:
            matched.append((ck, key[0], key[1]))
    return {"matched": matched, "unidentified": unidentified}


def companions(ckpt: str) -> list[str]:
    """The checkpoint and every file that belongs to it: <stem>.ckpt, .ckpt.id.json, .ckpt.tmp, and <stem>.synth.npy."""
    stem = ckpt[: -len(".ckpt")]
    files = [ckpt, ckpt + ".id.json", ckpt + ".tmp", stem + ".synth.npy"]
    return [f for f in files if os.path.exists(f)]


def archive(models_dir: str, conditions, seeds, dest: str | None = None) -> dict:
    found = find(models_dir, conditions, seeds)
    dest = dest or os.path.join(models_dir, "archive", "pre_retrain_" + time.strftime("%Y%m%dT%H%M%S"))
    moved = []
    for ck, cond, seed in found["matched"]:
        os.makedirs(dest, exist_ok=True)
        for f in companions(ck):
            target = os.path.join(dest, os.path.basename(f))
            shutil.move(f, target)
            moved.append({"from": f, "to": target, "condition": cond, "seed": seed})
    if moved:
        with open(os.path.join(dest, "manifest.json"), "w", encoding="utf8") as fh:
            json.dump({"archived_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "conditions": list(conditions),
                       "seeds": list(seeds), "files": moved,
                       "restore": "move these files back to models/ to reuse the generators again"}, fh, indent=1)
    return {"dest": dest if moved else None, "moved": moved, "n_checkpoints": len(found["matched"]),
            "unidentified": found["unidentified"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--archive", action="store_true")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    ap.add_argument("--seeds", default="53-62")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--dry-run", action="store_true", help="with --archive: list what would move, move nothing")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    conditions = [c.strip() for c in a.conditions.split(",") if c.strip()]
    seeds = parse_seeds(a.seeds)
    total = len(conditions) * len(seeds)
    if a.list:
        found = find(a.models_dir, conditions, seeds)
        have = {(c, s) for _, c, s in found["matched"]}
        print(f"[checkpoints] {len(have)} of {total} generator checkpoints present in {a.models_dir}/ "
              f"(those runs REUSE the trained generator; the other {total - len(have)} train from epoch 0)", flush=True)
        for c in conditions:
            got = sorted(s for cc, s in have if cc == c)
            print(f"  {c:<30} {len(got):>2}/{len(seeds)}" + (f"   missing seeds: {sorted(set(seeds) - set(got))}"
                                                            if len(got) < len(seeds) else ""), flush=True)
        if found["unidentified"]:
            print(f"  {len(found['unidentified'])} older checkpoint(s) without .id.json are ignored "
                  f"(other configs; never reused for these runs unless their fingerprint matches)", flush=True)
        return 0
    if a.dry_run:
        found = find(a.models_dir, conditions, seeds)
        files = [f for ck, _, _ in found["matched"] for f in companions(ck)]
        print(f"[checkpoints] DRY RUN: would archive {len(found['matched'])} of {total} checkpoint(s) ({len(files)} files) "
              f"to {os.path.join(a.models_dir, 'archive', 'pre_retrain_<time>')}; nothing moved", flush=True)
        return 0
    res = archive(a.models_dir, conditions, seeds)
    if res["moved"]:
        print(f"[checkpoints] archived {res['n_checkpoints']} checkpoint(s) ({len(res['moved'])} files) to {res['dest']}; "
              f"those runs will RETRAIN their generators. Restore by moving the files back.", flush=True)
    else:
        print("[checkpoints] nothing to archive: no checkpoint of these conditions and seeds is present "
              "(every run will train its generator)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
