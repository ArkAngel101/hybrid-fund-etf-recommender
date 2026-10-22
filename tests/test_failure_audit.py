"""Checks for src/features/failure_audit.py. Run: python tests/test_failure_audit.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.failure_audit import audit_failure_modes, format_audit    # noqa: E402


def row(name, p, cov, nov, cold, ild):
    return {"config": name, "Precision@10": p, "Coverage": cov, "Novelty": nov, "ColdRecall@10": cold,
            "ILD@10": ild, "_users_with_cold": 900}


def results(e_cold):
    return {"k": 10, "n_users": 2000, "rows": [
        row("-- C textbook centering", 0.015, 0.86, 6.0, 0.0, 0.57), row("-- random", 0.003, 1.0, 7.2, 0.015, 0.65),
        row("A popularity", 0.030, 0.027, 3.1, 0.0, 0.59), row("B item-CF cosine", 0.037, 0.70, 4.6, 0.0, 0.52),
        row("C item-CF IUF adj", 0.038, 0.44, 4.1, 0.0, 0.56), row("D CBF only", 0.016, 0.97, 7.1, 0.087, 0.08),
        row("E hybrid", 0.037, 0.60, 4.5, e_cold, 0.46)]}


BD = [{"bin": "2-6", "n_users": 10, "A popularity": 0.019, "C item-CF IUF adj": 0.021},
      {"bin": "8-11", "n_users": 10, "A popularity": 0.040, "C item-CF IUF adj": 0.053}]


def test_reference_rows_are_not_mistaken_for_configurations():
    audit = {a["mode"]: a for a in audit_failure_modes(results(0.0076), breakdown=BD)}
    assert audit["Sparsity"]["verdict"] == "present"                    # C resolved to the real C, which is in the breakdown
    sp = " ".join(audit["Sparsity"]["evidence"])
    assert "part of the gradient belongs to the users" in sp and "widens from" in sp   # baseline also climbs 2x in BD
    cold = " ".join(audit["Cold start"]["evidence"])
    assert "textbook" not in cold and "item-CF cosine" in cold
    assert "random list" in cold                                         # random is still found as a reference


def test_cold_start_wording_is_honest_when_the_hybrid_loses_most_of_it():
    low = " ".join({a["mode"]: a for a in audit_failure_modes(results(0.0076))}["Cold start"]["evidence"])
    assert "only 0.0076" in low and "clearest thing the hybrid adds" not in low
    high = " ".join({a["mode"]: a for a in audit_failure_modes(results(0.06))}["Cold start"]["evidence"])
    assert "clearest thing the hybrid adds" in high


def test_format_runs():
    assert "Popularity bias" in format_audit(audit_failure_modes(results(0.05), breakdown=BD))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("ok  ", fn.__name__)
    print(f"{len(fns)} tests passed")
