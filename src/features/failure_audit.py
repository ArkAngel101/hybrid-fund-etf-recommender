"""Failure-mode audit helpers (owner: Khushi).

Checks results against: popularity bias, sparsity, cold start, over-specialization.

The audit reads the tables the evaluation produces and turns each of the four failure modes
in `docs/evaluation_plan.md` into a verdict plus the numbers that support it. It computes
nothing new — if a verdict and the results table ever disagree, the table is right.

    from src.features.failure_audit import audit_failure_modes, format_audit
    print(format_audit(audit_failure_modes(res, breakdown=bd)))

`results` is what `evaluation.run_configs` returns; `breakdown` is what
`evaluation.by_activity_level` returns, and only the sparsity check needs it.
"""
import numpy as np

#: Below this share of the catalogue, a configuration is reaching almost nobody's long tail.
NARROW_COVERAGE = 0.10
#: Intra-list diversity below this means the ten funds in a list are near-duplicates.
HOMOGENEOUS_ILD = 0.20


def _by_config(results, k=10):
    """{config name: row}, plus the k the table was built at."""
    return {r["config"]: r for r in results["rows"]}, results.get("k", k)


def _pick(rows, *fragments):
    """First config whose name contains all fragments, case-insensitively. None if absent.

    Rows whose name starts with "--" are reference rows (random, textbook centring), not
    configurations; they are skipped unless the caller asks for one by a fragment such as "random".
    """
    for name in rows:
        low = name.lower()
        if name.startswith("--") and not any(f.lower() in ("random", "textbook") for f in fragments):
            continue
        if all(f.lower() in low for f in fragments):
            return name
    return None


def audit_failure_modes(results, breakdown=None):
    """Summarize evidence for each failure mode from Jiahe's results tables.

    Returns a list of dicts: mode, verdict, evidence (list of strings), and the raw numbers
    behind them. Every number is quoted from `results`, never recomputed.
    """
    rows, k = _by_config(results)
    n = results.get("n_users")
    out = []

    A = _pick(rows, "popularity")
    B = _pick(rows, "B ")
    C = _pick(rows, "C ")
    D = _pick(rows, "CBF")
    E = _pick(rows, "hybrid")
    rnd = _pick(rows, "random")

    # ---------------------------------------------------------- popularity bias
    ev, raw = [], {}
    if A:
        cov, nov, p = rows[A]["Coverage"], rows[A]["Novelty"], rows[A][f"Precision@{k}"]
        raw["A"] = {"coverage": cov, "novelty": nov, "precision": p}
        ev.append(f"{A} earns Precision@{k} {p:.4f} from {cov:.1%} of the catalogue.")
        if rnd:
            ev.append(f"Its novelty is {nov:.2f} bits against {rows[rnd]['Novelty']:.2f} for "
                      f"random — it recommends items the population already holds.")
    if A and B:
        ev.append(f"Plain CF ({B}) widens reach to {rows[B]['Coverage']:.1%} while precision moves "
                  f"{rows[A][f'Precision@{k}']:.4f} -> {rows[B][f'Precision@{k}']:.4f}.")
    verdict = "present" if (A and rows[A]["Coverage"] < NARROW_COVERAGE) else "not evident"
    out.append({"mode": "Popularity bias", "verdict": verdict, "evidence": ev, "raw": raw})

    # ---------------------------------------------------------- sparsity
    ev, raw = [], {}
    if breakdown:
        cf = C or B
        if cf and cf in breakdown[0]:
            lo, hi = breakdown[0][cf], breakdown[-1][cf]
            raw["cf_low_activity"], raw["cf_high_activity"] = lo, hi
            ev.append(f"{cf} climbs {lo:.4f} -> {hi:.4f} from the least to the most active "
                      f"stratum ({breakdown[0]['bin']} vs {breakdown[-1]['bin']} interactions).")
            if A and A in breakdown[0]:
                a_lo, a_hi = breakdown[0][A], breakdown[-1][A]
                raw["baseline_low"], raw["baseline_high"] = a_lo, a_hi
                if a_lo > 0 and a_hi / a_lo > 1.3:
                    ev.append(f"The baseline also moves {a_lo:.4f} -> {a_hi:.4f}, so part of the gradient "
                              f"belongs to the users (more history is easier for everyone); the advantage of "
                              f"{cf} over it widens from {lo - a_lo:+.4f} to {hi - a_hi:+.4f}.")
                else:
                    ev.append(f"The baseline moves {a_lo:.4f} -> {a_hi:.4f} over the same strata, so "
                              f"the gradient belongs to the collaborative signal, not to the users.")
            ratio = hi / lo if lo > 0 else float("inf")
            ev.append(f"Ratio high/low = {ratio:.2f}. A flat profile would have said the limit is "
                      f"the signal itself, where a gradient says more history would help.")
            verdict = "present" if ratio > 1.3 else "not evident"
        else:
            verdict = "not measured"
    else:
        verdict = "not measured"
        ev.append("No activity breakdown supplied; pass `breakdown=` to measure this.")
    out.append({"mode": "Sparsity", "verdict": verdict, "evidence": ev, "raw": raw})

    # ---------------------------------------------------------- cold start
    col = f"ColdRecall@{k}"
    ev, raw = [], {}
    if col in next(iter(rows.values()), {}):
        cf_zero = [nm for nm in (A, B, C) if nm and rows[nm][col] == 0.0]
        for nm in (A, B, C, D, E):
            if nm:
                raw[nm] = rows[nm][col]
        if cf_zero:
            ev.append("Exactly 0.0000 for " + ", ".join(cf_zero)
                      + " — structural, not a tuning failure: a fund with no training "
                        "interactions has no neighbours, so item-based CF has no mechanism "
                        "to rank it at all.")
        if D:
            ev.append(f"{D} reaches {rows[D][col]:.4f}, because content features exist for a "
                      f"fund before anyone holds it.")
        if E:
            e_val = rows[E][col]
            d_val = rows[D][col] if D else None
            r_val = rows[rnd][col] if rnd else None
            if d_val and e_val < 0.5 * d_val:
                ev.append(f"{E} reaches only {e_val:.4f}, against {d_val:.4f} for {D}"
                          + (f" and {r_val:.4f} for a random list" if r_val is not None else "")
                          + ": the hybrid routes cold funds to the content path, but at this setting "
                            "it gives up most of that path's cold-start recall.")
            else:
                ev.append(f"{E} reaches {e_val:.4f} — the switch to content for cold funds is "
                          f"what buys that, and it is the clearest thing the hybrid adds.")
        users = next((rows[nm].get("_users_with_cold") for nm in rows
                      if rows[nm].get("_users_with_cold")), None)
        if users:
            raw["users_with_cold"] = users
            ev.append(f"Averaged over the {users} of {n} sampled investors who actually have a "
                      f"cold fund held out — quote that count beside the metric.")
        verdict = "present" if cf_zero else "not evident"
    else:
        verdict = "not measured"
    out.append({"mode": "Cold start", "verdict": verdict, "evidence": ev, "raw": raw})

    # ---------------------------------------------------------- over-specialization
    ild = f"ILD@{k}"
    ev, raw = [], {}
    have_ild = ild in next(iter(rows.values()), {})
    if D and have_ild:
        raw[D] = {"ild": rows[D][ild], "coverage": rows[D]["Coverage"],
                  "novelty": rows[D]["Novelty"]}
        ev.append(f"{D} has intra-list diversity {rows[D][ild]:.3f} — the ten funds in a list are "
                  f"near-identical, even though it touches {rows[D]['Coverage']:.1%} of the "
                  f"catalogue. Wide across users, narrow within one.")
        ev.append("Coverage alone cannot see this: it is a property of all the lists together, "
                  "where ILD is a property of one list.")
    if E and have_ild:
        raw[E] = {"ild": rows[E][ild], "coverage": rows[E]["Coverage"]}
        ev.append(f"{E} lifts it to {rows[E][ild]:.3f} at {rows[E]['Coverage']:.1%} coverage, so "
                  f"the hybrid dilutes the content signal rather than inheriting it whole.")
    verdict = ("present" if (D and have_ild and rows[D][ild] < HOMOGENEOUS_ILD)
               else ("not evident" if have_ild else "not measured"))
    out.append({"mode": "Over-specialization", "verdict": verdict, "evidence": ev, "raw": raw})

    return out


def format_audit(audit, width=92):
    """Plain text, for the report and the notebook. No pandas."""
    lines = []
    for item in audit:
        lines.append("=" * width)
        lines.append(f"{item['mode']}  —  {item['verdict'].upper()}")
        lines.append("=" * width)
        for e in item["evidence"]:
            words, line = e.split(), "  -"
            for w in words:
                if len(line) + len(w) + 1 > width:
                    lines.append(line)
                    line = "   "
                line += " " + w
            lines.append(line)
        lines.append("")
    text = "\n".join(lines)
    return text


def save_audit(audit, path):
    """Write the formatted audit next to the result tables."""
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_audit(audit), encoding="utf-8", newline="\n")
    print(f"saved {p}")
    return p
