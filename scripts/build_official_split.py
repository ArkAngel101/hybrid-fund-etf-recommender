"""Generate the official split from the shared data_v1.

Run from repository root:
    python scripts/build_official_split.py
"""

import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_gen.load_data import load_data_v1
from src.data_split.splits import (
    SEED,
    make_cold_flags,
    split_per_user,
    validate_splits,
    summarize_splits,
)

N_COLD = 60
VAL_FRAC = 0.20
TEST_FRAC = 0.20
ROUNDING = "floor"


def main():
    data = load_data_v1()
    seed = int(data["seed"])
    if seed != SEED:
        raise ValueError(f"data_v1 seed {seed} does not match shared SEED {SEED}.")

    if "R" not in data or "fund_risk" not in data:
        raise KeyError(
            "data_v1 must expose both 'R' and 'fund_risk'. "
            "Check data/README.md and src/data_gen/load_data.py."
        )

    R = np.asarray(data["R"], dtype=np.float32)
    fund_risk = np.asarray(data["fund_risk"])

    if R.shape != (10000, 600):
        raise ValueError(f"Expected R (10000, 600); got {R.shape}.")
    if fund_risk.shape != (600,):
        raise ValueError(
            f"Expected fund_risk (600,); got {fund_risk.shape}."
        )

    cold_flags = make_cold_flags(
        R,
        n_cold=N_COLD,
        seed=seed,
        fund_risk=fund_risk,
        stratify=True,
    )

    R_train, R_val, R_test = split_per_user(
        R,
        cold_flags,
        val_frac=VAL_FRAC,
        test_frac=TEST_FRAC,
        seed=seed,
        rounding=ROUNDING,
    )

    checks = validate_splits(R, R_train, R_val, R_test, cold_flags)
    for name, ok in checks.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not all(checks.values()):
        raise AssertionError("Official split failed validation.")

    split_path = Path("data/splits_v1.npz")
    split_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        split_path,
        R_train=R_train,
        R_val=R_val,
        R_test=R_test,
        cold_flags=cold_flags,
    )

    summary = summarize_splits(
        R, R_train, R_val, R_test, cold_flags
    )
    summary.update({
        "seed": seed,
        "n_cold": N_COLD,
        "rounding": ROUNDING,
        "cold_selection": "fund_risk x popularity tercile stratification",
        "popularity_definition": "number of users per fund",
    })

    summary_path = Path("results/official_split_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("Official split complete.")
    print(f"Saved {split_path}")
    print(f"Saved {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
