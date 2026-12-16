"""Check every number in report/phase2/full_report_phase2.md against the frozen results.

    python scripts/assemble_report_phase2.py && python scripts/check_report_numbers.py

A number in the report passes if, rounded to the number of decimals it is written with, it equals
some value in results/phase2/*.csv, results/tuned_params_mf.json, results/tables/tuning_mf.csv,
results/cbf_tuning_results/*.csv or results/phase2/robustness.csv (also as a percentage or a
relative change of two such values), or if it is a known setting of the study (CONSTANTS below).
Everything else is printed with its line, for a human to look at. Exit code 1 if anything is left.
"""
import csv
import json
import re
import sys
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report" / "phase2" / "full_report_phase2.md"

# Settings of the study, not results: sizes, seeds, k, grid sizes, budgets and thresholds.
CONSTANTS = {
    "1", "2", "3", "5", "6", "10", "15", "20", "40", "42", "54", "60", "64", "72", "80", "100", "162",
    "200", "540", "600", "922", "2,000", "10,000", "0.40", "0.4", "1.0", "0.7",
    "6650", "2020", "100,000", "6,000", "2111", "2210", "2014", "65", "25", "1952", "2002", "2008", "2010", "2019", "2023", "2025", "2,178",
    "1,800", "2,200", "43", "44", "45", "46", "34", "86031", "97990", "12", "4", "331", "370", "263", "272", "176", "185",
    "77", "91", "349", "496", "173", "7", "39", "46", "1", "50", "5.0", "30",
}


def numbers_from_results():
    vals = []
    files = list((ROOT / "results" / "phase2").glob("*.csv")) + \
        list((ROOT / "results" / "cbf_tuning_results").glob("*.csv")) + \
        [ROOT / "results" / "tables" / "tuning_mf.csv"]
    for f in files:
        for row in csv.reader(open(f)):
            for c in row:
                try:
                    vals.append(float(c))
                except ValueError:
                    pass

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            vals.append(float(o))
    walk(json.load(open(ROOT / "results" / "tuned_params_mf.json")))
    return vals


def _table(name):
    return {r["config"]: r for r in csv.DictReader(open(ROOT / "results" / "phase2" / name))}


def _paired():
    return {(r["filter"], r["comparison"], r["metric"]): r
            for r in csv.DictReader(open(ROOT / "results" / "phase2" / "paired_differences.csv"))}


def strict_claims():
    """(phrase that must appear in the report, the value it states, the frozen value it comes from)."""
    s, u, pr = _table("configs_suitability.csv"), _table("configs_unfiltered.csv"), _paired()
    mf = json.load(open(ROOT / "results" / "tuned_params_mf.json"))
    g = lambda t, c, m: float(t[c][m])                                      # noqa: E731
    b = lambda c, m, f: float(pr[("suitability", c, m)][f])                 # noqa: E731
    E, F, D, Dt, C, A, RND = ("E hybrid (Phase 1)", "F MF + mapping", "D CBF only", "Dt CBF tuned",
                              "C item-CF IUF adj", "A popularity", "-- random")
    claims = []
    for name, cfg in (("A Popularity", A), ("C Item-CF (tuned)", C), ("D CBF (Phase 1 settings)", D),
                      ("Dt CBF (tuned)", Dt), ("E Phase 1 hybrid", E), ("**F MF + mapping**", F),
                      ("Random list", RND)):
        for m in ("Precision@10", "NDCG@10", "Coverage", "ColdRecall@10"):
            claims.append((f"table {name} {m}", name, g(s, cfg, m), m))
    tm = list(csv.DictReader(open(ROOT / "results" / "tables" / "tuning_mf.csv")))
    a80 = next(r for r in tm if (r["mf_factors"], float(r["mf_alpha"]), float(r["mf_reg"]), float(r["map_reg"]))
               == ("64", 80.0, 200.0, 0.0))
    rw = json.load(open(ROOT / "results" / "phase2" / "robustness_wins.json"))
    fc = [float(r["ColdRecall@10"]) for r in csv.DictReader(open(ROOT / "results" / "phase2" / "robustness.csv"))
          if r["config"] == F]
    fcold_spread = max(fc) - min(fc)
    seg = list(csv.DictReader(open(ROOT / "results" / "phase2" / "segments.csv")))
    sg = lambda grp, c, m: float(next(r[m] for r in seg if r["group"].startswith(grp) and r["config"] == c))  # noqa: E731
    groups = sorted({r["group"].split(" ")[0] for r in seg})
    segm = {gname: sg(gname, F, "NDCG@10") - sg(gname, E, "NDCG@10") for gname in groups}
    f_best_all = all(sg(gname, F, "NDCG@10") == max(sg(gname, c, "NDCG@10") for c in
                     {r["config"] for r in seg}) for gname in groups)
    nb = json.load(open(ROOT / "notebooks" / "phase2_fund_recommender.ipynb"))
    out = "".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code"
                  for o in c.get("outputs", []))
    lat = lambda pat: float(re.search(pat, out).group(1))                   # noqa: E731
    claims += [
        ("notebook F p95 latency", "0.022 ms at p95", lat(r"F \(MF \+ mapping\)\s+per request:.*p95 ([\d.]+) ms"), 0.022),
        ("notebook CF p95 latency", "item-CF: 0.043 ms", lat(r"item-CF \(fallback\)\s+per request:.*p95 ([\d.]+) ms"), 0.043),
        ("notebook retrain seconds", "takes 14.0 s", lat(r"full retraining of F.*: ([\d.]+) s"), 14.0),
        ("exec summary latency", "Scoring takes 0.02 ms", lat(r"F \(MF \+ mapping\)\s+per request:.*p95 ([\d.]+) ms"), 0.02),
        ("alpha=80 coverage", "coverage 0.69,", float(a80["coverage_val"]), 0.69),
        ("alpha=80 NDCG", "validation NDCG 0.130", float(a80["ndcg10_val"]), 0.130),
        ("settings meeting both", "Ten of the 72", sum(r["meets_cold"] == "True" and r["meets_coverage"] == "True"
                                                       for r in tm), 10),
        ("robust F-E NDCG min", "(by 0.009 to 0.021)", rw["F_minus_E_NDCG_min"], 0.009),
        ("robust F-E NDCG max", "(by 0.009 to 0.021)", rw["F_minus_E_NDCG_max"], 0.021),
        ("robust F wins NDCG all", "hybrid on NDCG in all five", rw["F_beats_E_NDCG"], 5),
        ("robust F wins cold all", "on cold recall in all five", rw["F_beats_E_cold"], 5),
        ("robust F-Dt cold min", "ranged from −0.031 to +0.014", rw["F_minus_Dt_cold_min"], -0.031),
        ("robust F-Dt cold max", "ranged from −0.031 to +0.014", rw["F_minus_Dt_cold_max"], 0.014),
        ("robust F cold spread", "by up to 0.07 for F", fcold_spread, 0.07),
        ("cold recall Phase 1 = 0.032", "recall at 0.032", g(s, E, "ColdRecall@10"), 0.032),
        ("random cold = 0.028", "random list (0.028)", g(s, RND, "ColdRecall@10"), 0.028),
        ("F NDCG 0.138", "NDCG@10 of 0.138", g(s, F, "NDCG@10"), 0.138),
        ("E NDCG 0.127", "against 0.127 for the Phase 1 hybrid", g(s, E, "NDCG@10"), 0.127),
        ("D->Dt NDCG from", "from 0.049 to 0.056", g(s, D, "NDCG@10"), 0.049),
        ("D->Dt NDCG to", "from 0.049 to 0.056", g(s, Dt, "NDCG@10"), 0.056),
        ("Dt relative gain 14%", "a 14% relative gain", (g(s, Dt, "NDCG@10") / g(s, D, "NDCG@10") - 1) * 100, 14),
        ("Dt-D NDCG resolved", "interval excludes zero", pr[("suitability", "Dt - D", "NDCG@10")]["excludes_zero"] == "True", True),
        ("E->F cold from", "from 0.032 to 0.094", g(s, E, "ColdRecall@10"), 0.032),
        ("E->F cold to", "from 0.032 to 0.094", g(s, F, "ColdRecall@10"), 0.094),
        ("coverage E 0.682", "0.682", g(s, E, "Coverage"), 0.682),
        ("coverage F 0.438", "0.438", g(s, F, "Coverage"), 0.438),
        ("F-E NDCG +0.011", "rises by 0.011", b("F - E", "NDCG@10", "mean_diff"), 0.011),
        ("F-E NDCG lo", "+0.006 to +0.016", b("F - E", "NDCG@10", "ci_low"), 0.006),
        ("F-E NDCG hi", "+0.006 to +0.016", b("F - E", "NDCG@10", "ci_high"), 0.016),
        ("F-E precision", "precision by 0.005", b("F - E", "Precision@10", "mean_diff"), 0.005),
        ("F-C NDCG resolved", "as they do against item-CF", pr[("suitability", "F - C", "NDCG@10")]["excludes_zero"] == "True", True),
        ("F-E cold", "(+0.062, interval +0.043 to +0.080)", b("F - E", "ColdRecall@10", "mean_diff"), 0.062),
        ("F-E cold lo", "+0.043 to +0.080", b("F - E", "ColdRecall@10", "ci_low"), 0.043),
        ("F-E cold hi", "+0.043 to +0.080", b("F - E", "ColdRecall@10", "ci_high"), 0.080),
        ("F-Dt cold (summary)", "the difference is −0.003", b("F - Dt", "ColdRecall@10", "mean_diff"), -0.003),
        ("F-Dt cold (eval)", "differs by −0.003", b("F - Dt", "ColdRecall@10", "mean_diff"), -0.003),
        ("F-Dt cold lo", "−0.024 to +0.017", b("F - Dt", "ColdRecall@10", "ci_low"), -0.024),
        ("F-Dt cold hi", "−0.024 to +0.017", b("F - Dt", "ColdRecall@10", "ci_high"), 0.017),
        ("ablation no mapping cold", "Without the mapping, cold recall falls to zero", g(s, "-- F without mapping", "ColdRecall@10") == 0, True),
        ("ablation kNN cold", "it falls to 0.028", g(s, "-- F kNN mapping", "ColdRecall@10"), 0.028),
        ("seg heavy F", "heavy investors (0.151 against 0.137)", sg("heavy", F, "NDCG@10"), 0.151),
        ("seg heavy E", "heavy investors (0.151 against 0.137)", sg("heavy", E, "NDCG@10"), 0.137),
        ("seg light F", "light ones (0.122 against 0.114)", sg("light", F, "NDCG@10"), 0.122),
        ("seg light E", "light ones (0.122 against 0.114)", sg("light", E, "NDCG@10"), 0.114),
        ("seg cons F", "conservative investors (0.147 against 0.125)", sg("conservative", F, "NDCG@10"), 0.147),
        ("seg cons E", "conservative investors (0.147 against 0.125)", sg("conservative", E, "NDCG@10"), 0.125),
        ("seg cons margin largest", "and largest for conservative", max(segm, key=segm.get) == "conservative", True),
        ("seg F best everywhere", "highest NDCG@10 in every segment", f_best_all, True),
        ("seg cold cons F", "is 0.170 for conservative", sg("conservative", F, "ColdRecall@10"), 0.170),
        ("seg cold aggr F (eval)", "only 0.008 for aggressive", sg("aggressive", F, "ColdRecall@10"), 0.008),
        ("seg cold aggr F (limits)", "it falls to 0.008", sg("aggressive", F, "ColdRecall@10"), 0.008),
        ("seg cold aggr Dt", "tuned CBF reaches 0.053", sg("aggressive", Dt, "ColdRecall@10"), 0.053),
        ("val NDCG 0.139", "(0.139)", mf["validation"]["ndcg10_val"], 0.139),
        ("factors 64", "64 factors", mf["params"]["mf_factors"], 64),
        ("alpha 40", "α = 40", mf["params"]["mf_alpha"], 40),
        ("reg 200", "regularisation 200", mf["params"]["mf_reg"], 200),
    ]
    return claims


def check_strict(text):
    fails = 0
    for label, phrase, actual, stated in strict_claims():
        if isinstance(stated, str):                    # table cell: stated is the metric name
            row = next((ln for ln in text.splitlines() if ln.startswith(f"| {phrase} |")), None)
            col = ["Precision@10", "NDCG@10", "Coverage", "ColdRecall@10"].index(stated)
            cell = row.split("|")[2 + col].strip().strip("*") if row else None
            ok = cell is not None and abs(float(cell) - actual) <= 0.0005 + 1e-9
            shown = cell
        else:
            present = phrase in text
            if isinstance(stated, bool):
                ok = present and actual == stated
            else:
                # decimals as written in the report (0.040 has three), not as Python prints the float
                written = [t for t in re.findall(r"\d+(?:\.\d+)?", phrase)
                           if abs(float(t) - abs(stated)) < 1e-9]
                dec = max((len(t.split(".")[1]) if "." in t else 0) for t in written) if written else 3
                ok = present and abs(actual - stated) <= 0.5 * 10 ** -dec + 1e-9
            shown = stated if present else "PHRASE NOT FOUND"
        if not ok:
            fails += 1
            print(f"  FAIL {label}: report {shown!r}, results {actual}")
    print(f"strict check: {len(strict_claims()) - fails} of {len(strict_claims())} claims match")
    return fails


def main():
    fails = check_strict(REPORT.read_text())
    vals = numbers_from_results()
    rel = [(b - a) / a * 100 for a, b in permutations(sorted(set(round(v, 6) for v in vals if 0.01 < v < 1)), 2)
           if a > 0.03]
    pool = vals + [v * 100 for v in vals] + [-v for v in vals]
    text = REPORT.read_text()
    body = text.split("## References")[0]
    bad, n = [], 0
    for ln, line in enumerate(body.splitlines(), 1):
        if line.startswith("|---"):
            continue
        for m in re.finditer(r"(?<![\w.])([−+-]?)(\d[\d,]*(?:\.\d+)?)(%?)", line):
            sign, num, pct = m.groups()
            if num in CONSTANTS or num.replace(",", "") in CONSTANTS:
                continue
            n += 1
            x = float(num.replace(",", "")) * (-1 if sign in "−-" and sign else 1)
            dec = len(num.split(".")[1]) if "." in num else 0
            tol = 0.5 * 10 ** -dec + 1e-9
            cands = rel if pct else pool
            if not any(abs(c - x) <= tol for c in cands):
                bad.append((ln, m.group(0), line.strip()[:110]))
    print(f"checked {n} numbers in {REPORT.relative_to(ROOT)}")
    for ln, tok, ctx in bad:
        print(f"  line {ln:>3}: {tok:<10} {ctx}")
    print("all numbers match the results files" if not bad else f"{len(bad)} to check by hand")
    sys.exit(1 if bad or fails else 0)


if __name__ == "__main__":
    main()
