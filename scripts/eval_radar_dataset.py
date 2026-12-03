"""Score our radar DSP on the Zenodo mmWave vital-signs dataset (Phase 4).

    python scripts/eval_radar_dataset.py C:/Users/you/Downloads/radar_dataset/db_records.zip
    python scripts/eval_radar_dataset.py <zip> --posture Lying --limit 20

Writes two CSVs to logs/radar_eval/:
    windows_<posture>.csv   one row per 20 s window (reference vs our DSP)
    subjects_<posture>.csv  one row per recording (the per-subject error table)
and prints the overall summary. Reads straight from the zip; nothing is extracted.
See cvem/radar/evaluation.py for how the references are derived.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvem.radar.evaluation import evaluate_recording, summarise   # noqa: E402
from cvem.radar.replay import list_recordings, load_recording     # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip_path", help="path to db_records.zip")
    ap.add_argument("--posture", default="Sitting", choices=["Sitting", "Lying"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N recordings (0 = all)")
    ap.add_argument("--out", default=os.path.join("logs", "radar_eval"))
    args = ap.parse_args()

    names = list_recordings(args.zip_path, args.posture)
    if args.limit:
        names = names[: args.limit]
    os.makedirs(args.out, exist_ok=True)

    all_rows, per_rec = [], []
    for i, name in enumerate(names, 1):
        rows = evaluate_recording(load_recording(args.zip_path, name))
        all_rows.extend(rows)
        s = summarise(rows)
        per_rec.append({"recording": name, **s})
        print(f"[{i}/{len(names)}] {name}: HR MAE {s['hr_mae_bpm']:.1f} bpm, BR MAE {s['br_mae_per_min']:.1f}/min")

    win_path = os.path.join(args.out, f"windows_{args.posture.lower()}.csv")
    with open(win_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(all_rows[0]).keys()))
        w.writeheader()
        w.writerows(asdict(r) for r in all_rows)
    sub_path = os.path.join(args.out, f"subjects_{args.posture.lower()}.csv")
    with open(sub_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rec[0].keys()))
        w.writeheader()
        w.writerows(per_rec)

    for label, subset in (("all", all_rows),
                          ("rest", [r for r in all_rows if r.recording.endswith("Rest")]),
                          ("post-exercise", [r for r in all_rows if r.recording.endswith("Post-exercise")])):
        s = summarise(subset)
        print(f"{label:>14}: HR within 6 bpm {s['hr_within_6']:.0%} (MAE {s['hr_mae_bpm']:.1f}, n={s['hr_windows']}) | "
              f"BR within 2/min {s['br_within_2']:.0%} (MAE {s['br_mae_per_min']:.1f}, n={s['br_windows']})")
    print(f"wrote {win_path} and {sub_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
