"""Make a labelled batch of "new" chest X-rays for the continuous-training demo.

The images come from the future-data pool: training patients held out by `prepare` when
params.yaml > ingest.reserve_fraction > 0 (written to data/processed/future_pool.csv). They were never
used for training, have real NIH labels, and belong to no validation or test patient.

    python scripts/make_demo_batch.py --n 300                    # -> data/incoming/inbox/batch_<date>/
    python scripts/make_demo_batch.py --n 300 --bad              # + 3 invalid rows, rejected with a reason
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cxr.config import PROJECT_ROOT, load_config, load_params  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--name", default=None)
    ap.add_argument("--bad", action="store_true", help="add an unknown label, a lateral view and a test-set patient")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    processed = Path(cfg["paths"]["processed_dir"])
    pool_f = processed / "future_pool.csv"
    if not pool_f.exists():
        raise SystemExit(f"{pool_f} missing: set ingest.reserve_fraction (e.g. 0.05) in params.yaml and run `dvc repro prepare`")
    pool = pd.read_csv(pool_f)
    incoming = PROJECT_ROOT / load_params().get("ingest", {}).get("incoming_dir", "data/incoming")
    acc_f = incoming / "accepted.csv"
    if acc_f.exists():
        done = pd.read_csv(acc_f)
        pool = pool[~pool["Image Index"].isin(done["Image Index"])]
    pool = pool[pool["path"].map(lambda p: Path(str(p)).exists())]
    if pool.empty:
        raise SystemExit("The future-data pool is used up (or its images are not on this machine)")

    take = pool.sample(min(args.n, len(pool)), random_state=args.seed)
    name = args.name or f"batch_{datetime.now():%Y%m%d_%H%M}"
    out = incoming / "inbox" / name
    (out / "images").mkdir(parents=True, exist_ok=False)
    for p in take["path"]:
        shutil.copy2(p, out / "images" / Path(p).name)
    rows = take.drop(columns="path")

    if args.bad:
        splits = pd.read_csv(processed / "splits.csv", usecols=["Image Index", "Patient ID", "split"])
        test_pid = int(splits.loc[splits["split"] == "test", "Patient ID"].iloc[0])
        extra = rows.iloc[:3].copy()
        names = [f"demo_bad_{i}.png" for i in range(3)]
        for src, n in zip(take["path"].iloc[:3], names):
            shutil.copy2(src, out / "images" / n)
        extra["Image Index"] = names
        extra.iloc[0, extra.columns.get_loc("Finding Labels")] = "Covid"          # not an NIH label
        extra.iloc[1, extra.columns.get_loc("View Position")] = "LL"              # lateral view
        extra.iloc[2, extra.columns.get_loc("Patient ID")] = test_pid             # would leak into the test set
        rows = pd.concat([rows, extra], ignore_index=True)

    rows.to_csv(out / "labels.csv", index=False)
    print(f"{len(rows)} rows ({len(take)} valid) written to {out}")
    print("Next: Prefect UI > ingest-new-data > Run, or  python -c \"import sys; sys.path.insert(0,'flows'); "
          "from medvision_flows import ingest_new_data; ingest_new_data(min_new_images=100)\"")


if __name__ == "__main__":
    main()
