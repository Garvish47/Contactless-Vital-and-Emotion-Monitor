"""Score our EEG arousal index on the SAM 40 stress dataset (Fp1 only).

    python scripts/eval_eeg_dataset.py C:/Users/you/Downloads/SAM40
    python scripts/eval_eeg_dataset.py <folder-or-zip> --variant raw_data --limit 5

Writes logs/eeg_eval/trials_<variant>.csv (one row per 25 s trial) and prints
the summary. See cvem/eeg/evaluation.py for the method.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvem.core.config import get_config                                   # noqa: E402
from cvem.eeg.evaluation import evaluate_subject, summarise               # noqa: E402
from cvem.eeg.replay import list_trials, load_trial                       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="SAM 40 folder or zip")
    ap.add_argument("--variant", default="filtered_data", choices=["filtered_data", "raw_data"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N subjects (0 = all)")
    ap.add_argument("--out", default=os.path.join("logs", "eeg_eval"))
    args = ap.parse_args()

    cfg = get_config().eeg
    trials = list_trials(args.path, args.variant)
    subjects = sorted({t.subject for t in trials})
    if args.limit:
        subjects = subjects[: args.limit]
    if not subjects:
        print("no SAM 40 trial files found")
        return 1

    scores = []
    for i, subj in enumerate(subjects, 1):
        tds = [load_trial(args.path, t) for t in trials if t.subject == subj]
        s = evaluate_subject(tds, cfg)
        scores.extend(s)
        summ = summarise(s)
        print(f"[{i}/{len(subjects)}] subject {subj}: clean {summ['clean_epoch_fraction']:.0%}, "
              f"tasks above relax: {'yes' if summ['subjects_task_above_relax'] else 'no'}")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"trials_{args.variant}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(scores[0]).keys()))
        w.writeheader()
        w.writerows(asdict(s) for s in scores)

    print("\nSummary")
    for k, v in summarise(scores).items():
        print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
