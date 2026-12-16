"""Build notebooks/phase2_fund_recommender.ipynb: the Final Capstone (Phase 2) notebook for Colab.

    python scripts/build_notebook_phase2.py            # writes the notebook (no outputs)
    python scripts/build_notebook_phase2.py --execute  # also runs it top to bottom and stores outputs

Same design as the midterm notebook (scripts/build_notebook.py): needs only numpy and matplotlib,
writes the project's modules (read from src/ at build time, so it cannot drift from the repository)
into the Colab session, regenerates data_v1 from its seed and runs everything. Every number is
computed in the notebook, and it uses the same functions as scripts/tune_mf_on_validation.py and
scripts/run_phase2.py, so its numbers match results/phase2/.
"""
import sys
import tempfile
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "phase2_fund_recommender.ipynb"

MODULES = [
    ("src/data_gen/generate_data_v1.py", "synthetic data generator (data_v1)"),
    ("src/data_gen/load_data.py", "data loader"),
    ("src/data_split/splits.py", "cold-fund holdout and per-user split"),
    ("src/features/fund_features.py", "fund feature matrix F"),
    ("src/features/popularity.py", "Config A: popularity baseline"),
    ("src/engines/cf.py", "item-based CF"),
    ("src/engines/cbf.py", "content-based engine"),
    ("src/engines/cbf_tuned.py", "Phase 2: tuned content-based engine (Config Dt)"),
    ("src/engines/hybrid.py", "Phase 1 switching-then-cascade hybrid"),
    ("src/engines/mf.py", "Phase 2: MF with attribute-to-factor mapping"),
    ("src/engines/suitability.py", "hard suitability filter and top-K"),
    ("src/engines/tuning.py", "Phase 1 validation-only tuning"),
    ("src/engines/tuning_mf.py", "Phase 2 validation-only tuning for Config F"),
    ("src/engines/pipeline.py", "one entry point per configuration"),
    ("src/evaluation/metrics.py", "ranking and beyond-accuracy metrics"),
    ("src/evaluation/runner.py", "experiment runner"),
    ("src/evaluation/breakdowns.py", "activity breakdown and sweeps"),
    ("src/evaluation/paired.py", "paired bootstrap"),
    ("src/evaluation/plots.py", "result plots"),
]
INIT_FILES = ["src/engines/__init__.py", "src/evaluation/__init__.py", "src/data_gen/__init__.py"]

cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text, form_title=None):
    c = new_code_cell(text.strip("\n"))
    if form_title:
        c.source = f'#@title {form_title} {{ display-mode: "form" }}\n' + c.source
        c.metadata["cellView"] = "form"
    cells.append(c)


# --------------------------------------------------------------------------- 0. title
md("""
# Fund and ETF Recommender, Phase 2: Fixing Cold Start with an Attribute-to-Factor Mapping

**AAI 6650 Recommender Systems · Final Capstone · Group A**
Khushi Asopa · Bijay Kumar Chhetri · Guanglei Han · Jiahe Cao

Phase 1 (midterm) built a switching hybrid of item-based CF and content-based filtering with a hard suitability
filter. Its one clear weakness was **cold start**: for the 60 funds with no training history, its cold-fund
recall@10 with the suitability filter was 0.032, close to a random list (0.028). The hybrid gave cold funds a
neutral placeholder CF score, so they almost never made a top-10 list.

Phase 2 adds **Config F**: implicit-feedback matrix factorisation whose fund factors are *predicted from fund
attributes* for cold funds (Gantner et al., 2010). Warm and cold funds are then scored on one scale. It is compared
against well-tuned baselines on the same test set: popularity (A), item-CF (C), CBF with its Phase 1 settings (D)
and re-tuned (Dt), and the Phase 1 hybrid (E).

**How to run.** Open in Google Colab and choose *Runtime → Run all*. Nothing to install: only `numpy` and
`matplotlib`, the dataset is regenerated from its seed and no files need uploading. The Config F tuning grid is the
slowest step (several minutes). Cells titled "Project modules" are collapsed; click *Show code* to read them.

| Section | What it does | Owner |
|---|---|---|
| 1 | Setup and project modules | everyone |
| 2 | Data and split (same as Phase 1) | Guanglei |
| 3 | Baselines: popularity, CF, CBF (Phase 1 and re-tuned), Phase 1 hybrid, tuned on validation | Khushi, Bijay, Guanglei |
| 4 | Advanced technique: Config F, tuned on validation | Bijay |
| 5 | Final evaluation on the test split, with ablations and paired bootstrap | Jiahe, Bijay |
| 6 | Deployment: serving latency | Bijay, Jiahe |
| 7 | Limitations | Khushi |
""")

# --------------------------------------------------------------------------- 1. setup + modules
md("## 1. Setup and project modules")
code('''
import importlib, json, sys, time
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

NAVY, TEAL, AMBER, CORAL, SLATE, PLUM = "#0B3C49", "#1B998B", "#F2B134", "#E4572E", "#5C6B73", "#7B5EA7"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "font.size": 10,
    "axes.prop_cycle": plt.cycler(color=[NAVY, TEAL, AMBER, CORAL, SLATE, PLUM]),
})
SEED = 42          # one shared seed for the data, the split, the evaluation sample and the bootstrap
K = 10             # list length for every metric
TOL = 0            # strict suitability: fund_risk <= investor risk_level
print("numpy", np.__version__, "| matplotlib", matplotlib.__version__, "| python", sys.version.split()[0])

def write_module(path, source):
    """Write one project module into this session, so the notebook runs the same code as the repository."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(source)
''')
for rel in INIT_FILES:
    src = (ROOT / rel).read_text()
    code(f'write_module("{rel}", r\'\'\'{src}\'\'\')', form_title=f"{rel} (package marker)")
for rel, what in MODULES:
    src = (ROOT / rel).read_text()
    assert "'''" not in src, rel
    code(f'write_module("{rel}", r\'\'\'{src}\'\'\')', form_title=f"Project module: {rel} - {what}")
code('importlib.invalidate_caches()\nprint("modules written:", len(list(Path("src").rglob("*.py"))), "files under src/")')

# --------------------------------------------------------------------------- 2. data + split
md("""
## 2. Data and split (unchanged from Phase 1)

`data_v1`: 10,000 investors, 600 funds, implicit feedback weighted holding 1.0, purchase 0.7, watchlist 0.4.
60 cold-start funds are held out (stratified by risk and popularity) with **zero training interactions**; every
other investor's interactions are split per user into train, validation and test. Validation is for tuning; the
test split is read once, in section 5.
""")
code('''
from src.data_gen.generate_data_v1 import generate, save
from src.data_gen.load_data import load_data_v1
from src.data_split.splits import make_cold_flags, split_per_user, validate_splits
from src.features.fund_features import build_feature_matrix
from src.engines.suitability import suitability_mask
from src.evaluation import sample_test_users

save(generate(SEED), "data")
d = load_data_v1()
R, risk_level, fund_risk, attrs = d["R"], d["risk_level"], d["fund_risk"], d["fund_attributes"]
cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=fund_risk)
R_train, R_val, R_test = split_per_user(R, cold, seed=SEED)
checks = validate_splits(R, R_train, R_val, R_test, cold)
assert all(checks.values()), "split failed validation"
F = build_feature_matrix(attrs)
allowed = suitability_mask(risk_level, fund_risk, tolerance=TOL)
idx = sample_test_users(R.shape[0], 2000, seed=SEED)
n_tr = (R_train > 0).sum(0)
print(f"R {R.shape}, density {(R > 0).mean():.2%} | split checks passed: {len(checks)}")
print(f"cold funds {int(cold.sum())} (training interactions on them: {int(n_tr[cold].sum())}) | "
      f"warm funds: median {int(np.median(n_tr[~cold]))} training interactions")
print(f"F {F.shape} | suitability: {allowed.mean():.1%} of (investor, fund) pairs eligible | "
      f"evaluation sample {len(idx)} users, k={K}")
''')

# --------------------------------------------------------------------------- 3. baselines
md("""
## 3. Baselines, tuned on validation only

* **A, popularity**: the same list for everyone, the floor.
* **C, item-CF**: IUF-weighted adjusted cosine with shrinkage; neighbourhood size `k` and shrinkage tuned.
* **D, CBF**: decayed investor profile in feature space, cosine scoring; works for cold funds.
* **E, Phase 1 hybrid**: CBF for thin investors and cold funds, otherwise CF candidates re-ranked by a CF/CBF blend;
  switching threshold and blend weight tuned, with the hybrid required to reach half of CBF's cold recall.

Same tuning as the midterm (`src/engines/tuning.py`, NDCG@10 on validation).
""")
code('''
from src.engines.tuning import tune
from src.engines.pipeline import build_scores
from src.features.popularity import popularity_scores

GRID = {"k": [20, 50, 100, 200], "shrinkage": [0, 50, 200], "min_interactions": list(range(3, 10)),
        "cbf_weight": [round(0.1 * i, 1) for i in range(11)]}
t0 = time.time()
res1 = tune(R_train, R_val, F, risk_level, fund_risk, grid=GRID, cold_flags=cold, tolerance=TOL,
            apply_suitability=True, cold_recall_floor=0.5)
P = {k: res1["best"][k] for k in ("k", "shrinkage", "min_interactions", "cbf_weight")}
print(f"Phase 1 parameters, tuned on validation in {time.time() - t0:.0f}s: {P}")
''')
md("""
**Is item-CF a strawman?** The midterm's best `k` (200) sat on the edge of its grid, so we re-ran the CF stage on a
wider grid, up to the whole catalogue. Validation NDCG@10 plateaus from `k = 200`, and the best new setting gains
well under 0.001 over the midterm choice, so C keeps its midterm parameters.
""")
code('''
wide = tune(R_train, R_val, F, risk_level, fund_risk, cold_flags=cold, tolerance=TOL, apply_suitability=True,
            cold_recall_floor=None, grid={"k": [50, 100, 200, 300, 400, 599], "shrinkage": [0, 25, 50, 100, 200],
                                          "min_interactions": [P["min_interactions"]], "cbf_weight": [P["cbf_weight"]]})
tab = sorted(wide["cf_table"], key=lambda r: -r["metric"])
mid = next(r for r in tab if r["k"] == P["k"] and r["shrinkage"] == P["shrinkage"])
print("wider CF grid, top 5 by validation NDCG@10:")
for r in tab[:5]:
    print(f"  k={r['k']:<4} shrinkage={r['shrinkage']:<4} {r['metric']:.4f}")
print(f"midterm choice k={P['k']}, shrinkage={P['shrinkage']}: {mid['metric']:.4f}  "
      f"(gap to the wide-grid best: {tab[0]['metric'] - mid['metric']:+.4f})")
''')
md("""
**Is CBF a strawman?** In the midterm, D ran on its default settings. Guanglei re-tuned it on validation over
feature-block weights (9 variants), profile aggregation (6) and similarity (3): 162 settings, chosen by validation
NDCG@10 alone (full grid and five-resplit robustness check: `notebooks/cbf_tuning_experiment.ipynb`). Cosine and
Euclidean similarity rank identically on unit-length features and Manhattan never wins, so the cell below reruns
the 54 cosine settings and confirms the same choice. **Dt** is reported next to D; the Phase 1 hybrid E keeps the
CBF it shipped with.
""")
code('''
from src.engines.cbf_tuned import PROFILES, TUNED_PARAMS, WEIGHTS, tuned_cbf_scores
from src.evaluation import evaluate_one

def ev_val(S):
    return evaluate_one("x", S[idx], R_train[idx], R_val[idx], cold_flags=cold, F=F, k=K, allowed=allowed[idx])

t0 = time.time()
grid_cbf = []
for w in WEIGHTS:
    for pr in PROFILES:
        r = ev_val(tuned_cbf_scores(R_train, attrs, {"weights": w, "profile": pr, "similarity": "cosine"}))
        grid_cbf.append((round(r["NDCG@10"], 12), w, pr, r["ColdRecall@10"]))
best_cbf = max(grid_cbf, key=lambda g: g[0])          # first in grid order on ties
print(f"{len(grid_cbf)} CBF settings on validation in {time.time() - t0:.0f}s")
print("top 5 by validation NDCG@10:")
for g in sorted(grid_cbf, key=lambda g: -g[0])[:5]:
    print(f"  weights={g[1]:<15} profile={g[2]:<21} NDCG {g[0]:.4f}  cold recall {g[3]:.4f}")
base = next(g for g in grid_cbf if g[1] == "default" and g[2] == "decay_0.9")
print(f"Phase 1 setting (default, decay_0.9): NDCG {base[0]:.4f}  cold recall {base[3]:.4f}")
assert (best_cbf[1], best_cbf[2]) == (TUNED_PARAMS["weights"], TUNED_PARAMS["profile"]), best_cbf
print(f"chosen = locked Dt setting {TUNED_PARAMS}")
''')

# --------------------------------------------------------------------------- 4. Config F
md("""
## 4. Advanced technique: Config F, MF with an attribute-to-factor mapping

1. **Implicit ALS** (Hu, Koren and Volinsky, 2008) factorises the training matrix: preference 1 for any interaction,
   confidence `1 + alpha * strength`. This gives a vector per investor and per warm fund.
2. **Mapping** (Gantner et al., 2010): a ridge regression learns fund factors from fund attributes on the 540 warm
   funds. It predicts a factor vector for each of the 60 cold funds.
3. **Scoring**: every fund, warm or cold, is scored as investor vector · fund vector, so **cold funds compete on the
   same scale as warm ones**. This is the difference from the Phase 1 hybrid, which gave cold funds an average CF
   placeholder and so ranked them below the best warm funds almost by design.
4. A fund whose attributes are missing or all zero cannot be mapped; if it is cold it is **excluded** from the
   candidate pool, never given a placeholder.

**Selection rule, fixed before the grid ran:** maximise validation NDCG@10 subject to (1) cold recall at least that
of the content-based baseline (the stricter of D and Dt) and (2) catalogue coverage at least 0.40.
""")
code('''
from src.engines.tuning_mf import COVERAGE_FLOOR, tune_mf

cold_d = ev_val(build_scores("D", R_train, F=F, cold_flags=cold, params=P))["ColdRecall@10"]
cold_dt = ev_val(build_scores("Dt", R_train, fund_attributes=attrs))["ColdRecall@10"]
cbf_cold_val = max(cold_d, cold_dt)
print(f"validation cold recall: D {cold_d:.4f}, Dt {cold_dt:.4f} -> constraint {cbf_cold_val:.4f}")
t0 = time.time()
resF = tune_mf(R_train, F, ev_val, cbf_cold_val)
PF, bF = resF["params"], resF["best"]
n_both = sum(r["meets_cold"] and r["meets_coverage"] for r in resF["rows"])
print(f"{len(resF['rows'])} settings in {time.time() - t0:.0f}s on validation only; {n_both} met both constraints "
      f"(cold recall >= CBF's {cbf_cold_val:.4f}, coverage >= {COVERAGE_FLOOR})")
print(f"chosen: factors {PF['mf_factors']}, alpha {PF['mf_alpha']:g}, reg {PF['mf_reg']:g}, map_reg {PF['map_reg']:g} -> "
      f"validation NDCG@10 {bF['ndcg10_val']:.4f}, coverage {bF['coverage_val']:.3f}, cold recall {bF['cold_recall10_val']:.4f}")
''')
code('''
rows = resF["rows"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, ykey, ylab in ((axs[0], "coverage_val", "catalogue coverage"), (axs[1], "cold_recall10_val", "cold-fund recall@10")):
    ok = np.array([r["meets_cold"] and r["meets_coverage"] for r in rows])
    x = np.array([r["ndcg10_val"] for r in rows]); y = np.array([r[ykey] for r in rows])
    ax.scatter(x[~ok], y[~ok], s=18, color=SLATE, alpha=0.6, label="fails a constraint")
    ax.scatter(x[ok], y[ok], s=24, color=TEAL, label="meets both")
    ax.scatter([bF["ndcg10_val"]], [bF[ykey]], s=120, facecolors="none", edgecolors=CORAL, lw=2, label="chosen")
    ax.axhline(COVERAGE_FLOOR if ykey == "coverage_val" else cbf_cold_val, color=CORAL, ls=":", lw=1)
    ax.set(xlabel="validation NDCG@10", ylabel=ylab)
axs[0].set_title("Accuracy vs reach (72 settings)"); axs[1].set_title("Accuracy vs cold start")
axs[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
''')

# --------------------------------------------------------------------------- 5. evaluation
md("""
## 5. Final evaluation on the test split (read once)

All parameters are frozen. Every configuration is scored on the **same 2,000 test users** at `k = 10`, without and
with the suitability filter. Ablation rows (prefixed `--`) show what each part of F contributes:

* **F without mapping**: plain MF; cold funds have no vector and cannot be recommended.
* **F kNN mapping**: cold vectors averaged from the most similar warm funds instead of the ridge mapping.
* **F per-fund alpha K=100**: blends MF and mapped vectors by fund history, `alpha_i = min(n_i / 100, 1)`.
""")
code('''
from src.evaluation import run_configs, results_table, random_reference
from src.engines.mf import als_implicit

def f_without_mapping():
    U, V = als_implicit(R_train, factors=PF["mf_factors"], reg=PF["mf_reg"], alpha=PF["mf_alpha"],
                        iters=PF["mf_iters"], seed=SEED)
    S = U @ V.T
    return (S - S.min()).astype(np.float32)

scores = {
    "A popularity":       popularity_scores(R_train),
    "C item-CF IUF adj":  build_scores("C", R_train, F=F, cold_flags=cold, params=P),
    "D CBF only":         build_scores("D", R_train, F=F, cold_flags=cold, params=P),
    "Dt CBF tuned":       build_scores("Dt", R_train, fund_attributes=attrs),
    "E hybrid (Phase 1)": build_scores("E", R_train, F=F, cold_flags=cold, params=P),
    "F MF + mapping":     build_scores("F", R_train, F=F, params=PF),
}
ablations = {
    "-- F without mapping":      f_without_mapping(),
    "-- F kNN mapping":          build_scores("F", R_train, F=F, params={**PF, "map_method": "knn"}),
    "-- F per-fund alpha K=100": build_scores("F", R_train, F=F, params={**PF, "mf_K": 100}),
    "-- random":                 random_reference(R.shape, seed=SEED).astype(np.float32),
}
print("=== test split, no suitability filter ===")
res_u = run_configs({**scores, **ablations}, R_train, R_test, cold, idx, F=F, k=K)
results_table(res_u)
print("\\n=== test split, suitability filter on (the deployed system) ===")
res_f = run_configs({**scores, **ablations}, R_train, R_test, cold, idx, F=F, k=K, allowed=allowed)
results_table(res_f);
''')
md("""
### Are the differences real? Paired bootstrap

Every configuration is scored on the same users, so differences are tested on per-user differences (2,000
resamples). Cold recall is compared only on users who have a cold fund in their test set.
""")
code('''
from src.evaluation.paired import paired_bootstrap, per_user_metrics
key = {"A": "A popularity", "C": "C item-CF IUF adj", "D": "D CBF only", "Dt": "Dt CBF tuned",
       "E": "E hybrid (Phase 1)", "F": "F MF + mapping"}
pairs = [("F", "E"), ("F", "Dt"), ("F", "D"), ("F", "C"), ("F", "A"), ("E", "D"), ("Dt", "D")]
for filt in (False, True):
    pu = {c: per_user_metrics(scores[key[c]][idx], R_train[idx], R_test[idx], k=K,
                              allowed=allowed[idx] if filt else None, cold_flags=cold) for c in key}
    print("--- with the suitability filter" if filt else "--- without the filter")
    for comp, metric, mean, lo, hi, sig in paired_bootstrap(pu, pairs, n_boot=2000, seed=SEED):
        print(f"  {comp:<7} {metric:<14} {mean:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   {'resolved' if sig else 'NOT resolved'}")
''')
code('''
fr = {r["config"]: r for r in res_f["rows"]}
names = ["A popularity", "C item-CF IUF adj", "D CBF only", "Dt CBF tuned", "E hybrid (Phase 1)", "F MF + mapping"]
short = ["A", "C", "D", "Dt", "E", "F"]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, m, title in zip(axs, ["NDCG@10", "ColdRecall@10", "Coverage"], ["Accuracy", "Cold start", "Catalogue reach"]):
    ax.bar(short, [fr[n][m] for n in names], color=[SLATE, NAVY, AMBER, AMBER, PLUM, TEAL])
    ax.set(title=f"{title}: {m}", ylim=(0, None))
axs[1].axhline(fr["-- random"]["ColdRecall@10"], color=CORAL, ls=":", lw=1.2, label="random list")
axs[1].legend(fontsize=8)
plt.suptitle("Test split, suitability filter on", y=1.02); plt.tight_layout(); plt.show()
''')

md("""
### Segment-level results

The same frozen models on the same 2,000 test investors, split two ways: by **activity** (training interactions
below the median of 7 vs at or above it) and by **risk profile** (conservative 1-2, moderate 3, aggressive 4-5).
""")
code('''
seg_cfgs = ["A popularity", "C item-CF IUF adj", "Dt CBF tuned", "E hybrid (Phase 1)", "F MF + mapping"]
n_act, rsk = (R_train[idx] > 0).sum(1), np.asarray(risk_level)[idx]
segs = {"light (5-6 interactions)": n_act <= 6, "heavy (7-9 interactions)": n_act >= 7,
        "conservative (1-2)": rsk <= 2, "moderate (3)": rsk == 3, "aggressive (4-5)": rsk >= 4}
seg_res = {}
for g, m in segs.items():
    seg_res[g] = {r["config"]: r for r in run_configs({c: scores[c] for c in seg_cfgs}, R_train, R_test, cold,
                                                       idx[m], F=F, k=K, allowed=allowed)["rows"]}
print(f"{'segment':<27}{'n':>5}   NDCG@10 / cold recall@10")
print(f"{'':<32}" + "".join(f"{c.split(' ')[0]:>15}" for c in seg_cfgs))
for g, m in segs.items():
    print(f"{g:<27}{int(m.sum()):>5}" + "".join(
        f"{seg_res[g][c]['NDCG@10']:>9.4f}/{seg_res[g][c]['ColdRecall@10']:.3f}" for c in seg_cfgs))

fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2, 3]})
for ax, groups, title in ((axs[0], list(segs)[:2], "investor activity"), (axs[1], list(segs)[2:], "risk profile")):
    x = np.arange(len(groups))
    for i, (c, col) in enumerate(zip(seg_cfgs, [SLATE, NAVY, AMBER, PLUM, TEAL])):
        ax.bar(x + (i - 2) * 0.16, [seg_res[g][c]["NDCG@10"] for g in groups], 0.16, color=col, label=c)
    ax.set_xticks(x, [g.replace(" (", "\\n(") for g in groups]); ax.set_title(f"NDCG@10 by {title}")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()
''')

md("""
### Robustness across resplits

One split could flatter F. Here the 60 cold funds and every investor's split are re-drawn under four more seeds
(43 to 46), with **all parameters frozen**: nothing is re-tuned. Seed 42 is the official split above.
""")
code('''
from src.data_split.splits import make_cold_flags as _mcf, split_per_user as _spu
rob = {}
t0 = time.time()
for s in [42, 43, 44, 45, 46]:
    c_s = _mcf(R, n_cold=60, seed=s, fund_risk=fund_risk)
    tr, va, te = _spu(R, c_s, seed=s)
    sc = {"Dt CBF tuned": build_scores("Dt", tr, fund_attributes=attrs),
          "E hybrid (Phase 1)": build_scores("E", tr, F=F, cold_flags=c_s, params=P),
          "F MF + mapping": build_scores("F", tr, F=F, params=PF)}
    rob[s] = {r["config"]: r for r in run_configs(sc, tr, te, c_s, idx, F=F, k=K, allowed=allowed)["rows"]}
print(f"5 splits in {time.time() - t0:.0f}s, suitability filter on")
print(f"{'seed':<6}{'F NDCG':>9}{'E NDCG':>9}{'F-E':>9}   {'F cold':>8}{'Dt cold':>9}{'E cold':>8}{'F-Dt':>9}")
for s, r in rob.items():
    f, e, dt = r["F MF + mapping"], r["E hybrid (Phase 1)"], r["Dt CBF tuned"]
    print(f"{s:<6}{f['NDCG@10']:>9.4f}{e['NDCG@10']:>9.4f}{f['NDCG@10'] - e['NDCG@10']:>+9.4f}   "
          f"{f['ColdRecall@10']:>8.4f}{dt['ColdRecall@10']:>9.4f}{e['ColdRecall@10']:>8.4f}"
          f"{f['ColdRecall@10'] - dt['ColdRecall@10']:>+9.4f}")
dNE = [r["F MF + mapping"]["NDCG@10"] - r["E hybrid (Phase 1)"]["NDCG@10"] for r in rob.values()]
wc = sum(r["F MF + mapping"]["ColdRecall@10"] > r["E hybrid (Phase 1)"]["ColdRecall@10"] for r in rob.values())
dFD = [r["F MF + mapping"]["ColdRecall@10"] - r["Dt CBF tuned"]["ColdRecall@10"] for r in rob.values()]
print(f"F beats E on NDCG in {sum(x > 0 for x in dNE)}/5 (by {min(dNE):.3f} to {max(dNE):.3f}) and on cold recall in {wc}/5; "
      f"F - Dt cold recall ranges {min(dFD):+.3f} to {max(dFD):+.3f}")
''')

# --------------------------------------------------------------------------- 6. deployment latency
md("""
## 6. Deployment: serving latency

In production, investor and fund vectors are trained offline; a request scores all 600 funds for one investor,
applies the suitability mask and takes the top 10. We time exactly that for 2,000 investors, and full retraining.
Absolute times depend on the machine; the point is the order of magnitude, which sets the latency budget.
""")
code('''
from src.engines.mf import mf_map_scores
from src.engines.cf import item_similarity, iuf_weights

t0 = time.time()
_, parts = mf_map_scores(R_train, F, factors=PF["mf_factors"], alpha=PF["mf_alpha"], reg=PF["mf_reg"],
                         iters=PF["mf_iters"], map_reg=PF["map_reg"], return_parts=True)
train_s = time.time() - t0
warm = (R_train > 0).sum(0) > 0
U_, V_ = parts["U"], np.where(warm[:, None], parts["V"], parts["V_map"])
S_cf = item_similarity(R_train, adjusted=True, shrinkage=P["shrinkage"]); w_iuf = iuf_weights(R_train)

def serve_f(u):
    s = U_[u] @ V_.T
    s = np.where(allowed[u] & (R_train[u] == 0), s, -np.inf)
    return np.argpartition(-s, K)[:K]

def serve_cf(u):
    s = (R_train[u] * w_iuf) @ S_cf
    s = np.where(allowed[u] & (R_train[u] == 0), s, -np.inf)
    return np.argpartition(-s, K)[:K]

for name, fn in (("F (MF + mapping)", serve_f), ("item-CF (fallback)", serve_cf)):
    ts = []
    for u in idx:
        t = time.perf_counter(); fn(u); ts.append((time.perf_counter() - t) * 1000)
    p50, p95, p99 = np.percentile(ts, [50, 95, 99])
    print(f"{name:<20} per request: p50 {p50:.3f} ms  p95 {p95:.3f} ms  p99 {p99:.3f} ms")
print(f"full retraining of F (10,000 investors x 600 funds): {train_s:.1f} s")
''')

# --------------------------------------------------------------------------- 7. limitations
md("""
## 7. Limitations

* **F matches CBF on cold funds; it does not beat it.** With the suitability filter on, the F minus Dt (and F minus D)
  cold-recall intervals in section 5 include zero. F's gain is overall accuracy at equal cold-start quality.
* **Coverage falls**: F reaches fewer funds than the Phase 1 hybrid, so exposure concentrates on popular funds.
  The 0.40 coverage floor in tuning limits this; it does not remove it.
* **The per-fund alpha adds nothing**: cold funds get alpha = 0 under any K, and blending warm funds' vectors with
  their mapped vectors barely moves the ranking (the K = 100 ablation in section 5). The deployed F uses K = 0; the
  gain comes from the mapping.
* **One synthetic dataset**: the attribute signal is as strong as the generator made it, so the mapping may work
  less well on real funds. The conclusions hold across five resplits (section 5), but cold recall rests on only 60
  funds and moves by up to 0.07 for F between splits.
* **Retrospective tuning of Dt**: Dt was tuned after the test set had been read once for the other baselines. Its
  parameters were chosen on validation only, but the comparison is not fully pre-registered.

**References.** Gantner, Drumond, Freudenthaler, Rendle and Schmidt-Thieme (2010), *Learning attribute-to-feature
mappings for cold-start recommendations*, ICDM. Hu, Koren and Volinsky (2008), *Collaborative filtering for
implicit feedback datasets*, ICDM. Burke (2002). Full references are in the report.
""")


def main():
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"name": "phase2_fund_recommender.ipynb", "provenance": []},
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if "--execute" in sys.argv:
        from nbclient import NotebookClient
        with tempfile.TemporaryDirectory() as tmp:
            NotebookClient(nb, timeout=3000, kernel_name="python3", resources={"metadata": {"path": tmp}},
                           allow_errors=False).execute()
        print("executed OK")
    nbformat.validate(nb)
    nbformat.write(nb, OUT)
    print(f"wrote {OUT} ({len(cells)} cells, {OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
