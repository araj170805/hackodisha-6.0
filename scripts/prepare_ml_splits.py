#!/usr/bin/env python3
"""Filter missing-hand frames, trim 25% start/end rest padding, log <15-frame rejects, and split by signer."""

from __future__ import annotations

import copy
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAKES_DIR = ROOT / "takes"
SIGNERS_CSV = ROOT / "ml" / "data" / "signers_real.csv"
OUT_DIR = ROOT / "ml" / "data" / "processed"
REJECT_LOG = ROOT / "ml" / "rejected_takes.log"
MIN_HAND_FRAMES = 15


def main() -> None:
    with SIGNERS_CSV.open("r", encoding="utf-8", newline="") as f:
        split_map = {r["signer_code"].strip(): r["split"].strip().lower() for r in csv.DictReader(f)}

    by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    rejected_lines: list[str] = []
    total_parsed = 0
    per_signer_kept: Counter[str] = Counter()
    per_class_kept: Counter[str] = Counter()

    for path in sorted(TAKES_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for idx, take in enumerate(payload.get("takes", [])):
            total_parsed += 1
            meta = take.get("metadata", {})
            signer = str(meta.get("signerId", "")).strip()
            sign = str(meta.get("signLabel", "")).strip()
            raw_frames = take.get("frames", [])

            if len(raw_frames) < 10:
                rejected_lines.append(
                    f"{path.name}\tindex={idx}\tsigner={signer}\tsign={sign}\traw_frames={len(raw_frames)}\treason=lt_10_raw_frames"
                )
                continue

            # Step 1: Filter out frames where neither hand is detected
            hand_frames = [fr for fr in raw_frames if fr.get("leftHand") or fr.get("rightHand")]

            # Step 4: Fallback - discard take if < 15 frames remain after filtering
            if len(hand_frames) < MIN_HAND_FRAMES:
                rejected_lines.append(
                    f"{path.name}\tindex={idx}\tsigner={signer}\tsign={sign}\thand_frames={len(hand_frames)}\treason=lt_{MIN_HAND_FRAMES}_hand_frames"
                )
                continue

            # Step 2: Trim first 25% and last 25% rest padding -> middle 50% active segment
            n = len(hand_frames)
            trim = n // 4
            active_frames = hand_frames[trim : n - trim]

            split = split_map.get(signer)
            if split not in by_split:
                raise ValueError(f"Signer '{signer}' in {path.name} missing from {SIGNERS_CSV}")

            cleaned_take = copy.copy(take)
            cleaned_take["frames"] = active_frames
            by_split[split].append(cleaned_take)
            per_signer_kept[signer] += 1
            per_class_kept[sign] += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, takes in by_split.items():
        export = {
            "schemaVersion": "1.0.0",
            "exportedAt": "2026-12-13T17:33:00Z",
            "deviceInfo": {"userAgent": "prepare_ml_splits.py", "platform": "win32"},
            "takes": takes,
        }
        (OUT_DIR / f"{split}.json").write_text(json.dumps(export), encoding="utf-8")

    REJECT_LOG.write_text("\n".join(rejected_lines) + ("\n" if rejected_lines else ""), encoding="utf-8")

    print(f"Total takes parsed: {total_parsed}")
    print(f"Rejected takes: {len(rejected_lines)}")
    print(f"Split counts: train={len(by_split['train'])}, val={len(by_split['val'])}, test={len(by_split['test'])}")
    print(f"Per-signer kept: {dict(sorted(per_signer_kept.items()))}")
    print(f"Per-class kept: {dict(sorted(per_class_kept.items()))}")


if __name__ == "__main__":
    main()
