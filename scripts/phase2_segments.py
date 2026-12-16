"""Segment-level test results and the report figures (Phase 2).

    python scripts/phase2_segments.py

Same frozen parameters, official split, 2,000 test investors, k = 10 and suitability filter as
scripts/run_phase2.py. The 2,000 investors are split two ways:
  * activity: light (<= 6 training interactions, below the median of 7) vs heavy (>= 7);
  * risk profile: conservative (risk level 1-2), moderate (3), aggressive (4-5).

Writes results/phase2/segments.csv and results/figures/phase2_comparison.png,
results/figures/phase2_segments.png.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib                                                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                  # noqa: E402
import numpy as np                                                               # noqa: E402

from src.data_gen.load_data import load_data_v1                                   # noqa: E402
from src.data_split.splits import SEED, make_cold_flags, split_per_user           # noqa: E402
from src.engines.pipeline import build_scores                                     # noqa: E402
from src.engines.suitability import suitability_mask                              # noqa: E402
from src.features.fund_features import build_feature_matrix                       # noqa: E402
from src.features.popularity import popularity_scores                             # noqa: E402
from evaluation import run_configs, sample_test_users                             # noqa: E402

NAVY, TEAL, AMBER, CORAL, SLATE, PLUM = "#0B3C49", "#1B998B", "#F2B134", "#E4572E", "#5C6B73", "#7B5EA7"
CONFIGS = ["A popularity", "C item-CF IUF adj", "Dt CBF tuned", "E hybrid (Phase 1)", "F MF + mapping"]
SHORT = {"A popularity": "A TopPop", "C item-CF IUF adj": "C item-CF", "Dt CBF tuned": "Dt CBF (tuned)",
         "E hybrid (Phase 1)": "E Phase 1 hybrid", "F MF + mapping": "F MF + mapping"}
COLORS = [SLATE, NAVY, AMBER, PLUM, TEAL]


def segments(n_train, risk):
    return {
        ("activity", "light (5-6 interactions)"): n_train <= 6,
        ("activity", "heavy (7-9 interactions)"): n_train >= 7,
        ("risk", "conservative (1-2)"): risk <= 2,
        ("risk", "moderate (3)"): risk == 3,
        ("risk", "aggressive (4-5)"): risk >= 4,
    }


def main():
    P1 = json.load(open(ROOT / "results" / "tuned_params.json"))["params"]
    PF = json.load(open(ROOT / "results" / "tuned_params_mf.json"))["params"]
    d = load_data_v1()
    R = d["R"]
    cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=d["fund_risk"])
    R_train, _, R_test = split_per_user(R, cold, seed=SEED)
    F = build_feature_matrix(d["fund_attributes"])
    allowed = suitability_mask(d["risk_level"], d["fund_risk"], tolerance=0)
    idx = sample_test_users(R.shape[0], 2000, seed=SEED)
    scores = {
        "A popularity":       popularity_scores(R_train),
        "C item-CF IUF adj":  build_scores("C", R_train, F=F, cold_flags=cold, params=P1),
        "Dt CBF tuned":       build_scores("Dt", R_train, fund_attributes=d["fund_attributes"]),
        "E hybrid (Phase 1)": build_scores("E", R_train, F=F, cold_flags=cold, params=P1),
        "F MF + mapping":     build_scores("F", R_train, F=F, params=PF),
    }
    n_train = (R_train[idx] > 0).sum(1)
    risk = np.asarray(d["risk_level"])[idx]
    rows = []
    for (seg, grp), mask in segments(n_train, risk).items():
        res = run_configs(scores, R_train, R_test, cold, idx[mask], F=F, k=10, allowed=allowed)
        for r in res["rows"]:
            rows.append({"segmentation": seg, "group": grp, "n_users": int(mask.sum()),
                         "n_users_with_cold": r["_users_with_cold"], "config": r["config"],
                         **{m: r[m] for m in ("NDCG@10", "Precision@10", "ColdRecall@10", "Coverage")}})
    out = ROOT / "results" / "phase2"
    with open(out / "segments.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{'segment':<34}{'n':>6}" + "".join(f"{SHORT[c]:>18}" for c in CONFIGS))
    for (seg, grp) in segments(n_train, risk):
        sub = {r["config"]: r for r in rows if r["group"] == grp}
        print(f"{grp:<34}{sub[CONFIGS[0]]['n_users']:>6}" +
              "".join(f"{sub[c]['NDCG@10']:>10.4f}/{sub[c]['ColdRecall@10']:.3f}" for c in CONFIGS))

    figs = ROOT / "results" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    main_rows = {r["config"]: r for r in csv.DictReader(open(out / "configs_suitability.csv"))}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, m, title in zip(axs, ["NDCG@10", "ColdRecall@10", "Coverage"],
                            ["Accuracy (NDCG@10)", "Cold-fund recall@10", "Catalogue coverage"]):
        vals = [float(main_rows[c][m]) for c in CONFIGS]
        ax.bar([SHORT[c].split(" ")[0] for c in CONFIGS], vals, color=COLORS)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.18)
    axs[1].axhline(float(main_rows["-- random"]["ColdRecall@10"]), color=CORAL, ls=":", lw=1.2)
    axs[1].text(0.5, float(main_rows["-- random"]["ColdRecall@10"]) + 0.002, "random list", color=CORAL,
                fontsize=8, va="bottom", ha="center")
    fig.suptitle("Test split, 2,000 investors, k = 10, suitability filter on", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "phase2_comparison.png", dpi=200, bbox_inches="tight")

    fig, axs = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [2, 3]})
    for ax, seg in zip(axs, ["activity", "risk"]):
        groups = list(dict.fromkeys(r["group"] for r in rows if r["segmentation"] == seg))
        x = np.arange(len(groups))
        wdt = 0.16
        for i, c in enumerate(CONFIGS):
            v = [next(r["NDCG@10"] for r in rows if r["group"] == g and r["config"] == c) for g in groups]
            ax.bar(x + (i - 2) * wdt, v, wdt, color=COLORS[i], label=SHORT[c])
        ax.set_xticks(x, [g.replace(" (", "\n(") for g in groups])
        ax.set_title(f"NDCG@10 by {'investor activity' if seg == 'activity' else 'risk profile'}")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(figs / "phase2_segments.png", dpi=200, bbox_inches="tight")
    print(f"wrote {out / 'segments.csv'} and two figures in {figs}")


if __name__ == "__main__":
    main()
