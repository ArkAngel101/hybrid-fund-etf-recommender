"""Tests for official split logic."""

import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_split.splits import (
    make_cold_flags,
    split_per_user,
    validate_splits,
)


def toy_data(seed=7):
    rng = np.random.default_rng(seed)
    n_users, n_funds = 80, 30
    R = np.zeros((n_users, n_funds), dtype=np.float32)
    weights = np.array([1.0, 0.7, 0.4], dtype=np.float32)

    for user_idx in range(n_users):
        k = int(rng.integers(8, 13))
        items = rng.choice(n_funds, size=k, replace=False)
        R[user_idx, items] = rng.choice(weights, size=k)

    fund_risk = np.tile(np.arange(1, 6), 6)
    return R, fund_risk


def test_stratified_cold_reproducible():
    R, fund_risk = toy_data()
    a = make_cold_flags(
        R, n_cold=9, seed=42,
        fund_risk=fund_risk, stratify=True
    )
    b = make_cold_flags(
        R, n_cold=9, seed=42,
        fund_risk=fund_risk, stratify=True
    )
    assert a.dtype == bool
    assert a.shape == (R.shape[1],)
    assert a.sum() == 9
    assert np.array_equal(a, b)


def test_floor_split_contract():
    R, fund_risk = toy_data()
    cold = make_cold_flags(
        R, n_cold=6, seed=42,
        fund_risk=fund_risk, stratify=True
    )
    parts = split_per_user(
        R, cold, seed=42, rounding="floor"
    )
    checks = validate_splits(R, *parts, cold)
    assert all(checks.values())


def test_round_still_supported():
    R, fund_risk = toy_data()
    cold = make_cold_flags(
        R, n_cold=6, seed=42,
        fund_risk=fund_risk, stratify=True
    )
    parts = split_per_user(
        R, cold, seed=42, rounding="round"
    )
    checks = validate_splits(R, *parts, cold)
    assert all(checks.values())


def test_no_cold_train_leakage():
    R, fund_risk = toy_data()
    cold = make_cold_flags(
        R, n_cold=6, seed=42,
        fund_risk=fund_risk, stratify=True
    )
    R_train, R_val, R_test = split_per_user(
        R, cold, seed=42, rounding="floor"
    )
    assert np.count_nonzero(R_train[:, cold]) == 0
    assert (
        np.count_nonzero(R_val[:, cold]) +
        np.count_nonzero(R_test[:, cold])
    ) > 0


def main():
    tests = [
        test_stratified_cold_reproducible,
        test_floor_split_contract,
        test_round_still_supported,
        test_no_cold_train_leakage,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} split tests passed.")


if __name__ == "__main__":
    main()
