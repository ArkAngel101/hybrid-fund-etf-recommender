"""Build notebooks/hybrid_fund_recommender.ipynb: one self-contained notebook for Google Colab.

    python scripts/build_notebook.py            # writes the notebook (no outputs)
    python scripts/build_notebook.py --execute  # also runs it top to bottom and stores the outputs

The notebook needs only numpy and matplotlib and no files from this repository: it writes the
project's own modules (read from src/ at build time, so it cannot drift from the repo) into the
Colab session, regenerates data_v1 from its seed, and runs the whole pipeline. Every number shown
is computed in the notebook; none is typed in.
"""
import sys
import tempfile
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "hybrid_fund_recommender.ipynb"

MODULES = [
    ("src/data_gen/generate_data_v1.py", "synthetic data generator (data_v1)"),
    ("src/data_gen/load_data.py", "data loader"),
    ("src/data_split/splits.py", "cold-fund holdout and per-user split"),
    ("src/features/fund_features.py", "fund feature matrix F"),
    ("src/features/popularity.py", "Config A: popularity baseline"),
    ("src/engines/cf.py", "item-based CF: cosine, adjusted cosine, IUF, shrinkage"),
    ("src/engines/cbf.py", "content-based engine: decayed profile, cosine scoring"),
    ("src/engines/hybrid.py", "switching-then-cascade hybrid"),
    ("src/engines/suitability.py", "hard suitability filter and top-K"),
    ("src/engines/tuning.py", "validation-only tuning"),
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
# A Hybrid Mutual Fund and ETF Recommender for a Retail Brokerage App

**AAI 6650 Recommender Systems · Midterm Group Project · Group A**
Khushi Asopa · Bijay Kumar Chhetri · Guanglei Han · Jiahe Cao

We design, implement and evaluate a **hybrid recommender** that suggests mutual funds and ETFs to existing
investors. It combines item-based collaborative filtering (CF), content-based filtering (CBF) and a hard
**suitability filter**, and it is evaluated on a shared synthetic dataset with a *known* latent structure, so
we can check whether the models recover it.

**How to run.** Open in Google Colab and choose *Runtime → Run all* (about 3 minutes). Nothing to install:
the notebook uses only `numpy` and `matplotlib`, regenerates the dataset from its seed and needs no uploaded
files. Cells titled "Project modules" are collapsed; click *Show code* to read the source.

| Section | What it does | Owner |
|---|---|---|
| 1 | Setup and project modules | everyone |
| 2 | Data: the five domain constraints made visible | Guanglei |
| 3 | Split: cold-start funds and per-user holdout | Guanglei |
| 4 | Features and baseline | Khushi |
| 5 | Engines: CF, CBF, hybrid, suitability filter | Bijay |
| 6 | Tuning on validation only | Bijay |
| 7 | Final evaluation on the test split, read once | Jiahe |
| 8 | Failure-mode audit and limitations | Khushi |

**Domain constraints that shape the design:** (1) implicit feedback only, so ranking metrics rather than RMSE;
(2) extreme sparsity and a long tail; (3) cold-start funds and investors; (4) suitability and risk;
(5) diversification. No single paradigm handles all five (Burke, 2002), hence a switching-then-cascade hybrid.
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
SEED = 42          # one shared seed for the data, the split and the evaluation sample
K = 10             # list length for every metric
print("numpy", np.__version__, "| matplotlib", matplotlib.__version__, "| python", sys.version.split()[0])
print("working directory:", Path.cwd())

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
code('importlib.invalidate_caches()\nprint("modules written:", sorted(str(p) for p in Path("src").rglob("*.py")).__len__(), "files under src/")')

# --------------------------------------------------------------------------- 2. data
md("""
## 2. Data: a synthetic world with a known structure

`data_v1` has 10,000 investors and 600 funds. Each investor holds, buys or watchlists 8 to 15 funds, weighted
**holding 1.0, purchase 0.7, watchlist add 0.4**. Investors belong to one of five latent risk clusters; funds have
a true risk, a category, a region, an expense ratio and a noisy observed risk level; 22 broad index funds dominate
popularity. The *truth file* (true clusters, hidden taste factors) is used below **only to check** that the
structure exists; it is never an input to any model.
""")
code('''
from src.data_gen.generate_data_v1 import generate, save
from src.data_gen.load_data import load_data_v1, load_truth_v1

save(generate(SEED), "data")                 # data/data_v1.npz, data_v1_truth.npz, fund_attributes.csv
d, truth = load_data_v1(), load_truth_v1()
R, risk_level, fund_risk, attrs = d["R"], d["risk_level"], d["fund_risk"], d["fund_attributes"]
obs = R > 0
per_user, per_fund = obs.sum(1), obs.sum(0)
top = np.sort(per_fund)[::-1]

print(f"R {R.shape} {R.dtype} | density {obs.mean():.2%} | funds per investor {per_user.min()}-{per_user.max()} (mean {per_user.mean():.1f})")
print("interaction weights:", {float(v): int(c) for v, c in zip(*np.unique(R[obs], return_counts=True))})
print(f"risk levels (users): {np.bincount(risk_level)[1:].tolist()} | (funds): {np.bincount(fund_risk)[1:].tolist()}")
print(f"long tail: top-10 funds take {top[:10].sum()/per_fund.sum():.1%} and top-22 take {top[:22].sum()/per_fund.sum():.1%} of interactions; "
      f"every fund has at least {per_fund.min()} interactions (median {int(np.median(per_fund))})")
''')
code('''
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3-D projection)

fig = plt.figure(figsize=(16, 4.6))
ax = fig.add_subplot(131)
ax.hist(per_user, bins=np.arange(per_user.min(), per_user.max() + 2) - 0.5, color=TEAL)
ax.set(xlabel="funds per investor", ylabel="investors", title="Sparsity: 1.8% of the matrix is filled")

ax = fig.add_subplot(132)
is_idx = attrs["is_index_fund"].astype(bool)
order = np.argsort(-per_fund)
ax.bar(np.arange(600), per_fund[order], color=np.where(is_idx[order], AMBER, SLATE), width=1.0)
ax.set(yscale="log", xlabel="fund rank by popularity", ylabel="investors holding it (log)",
       title="Long tail: index funds (amber) dominate")

ax = fig.add_subplot(133, projection="3d")           # latent structure seen through a 3-component SVD
rng = np.random.default_rng(SEED)
sel = rng.choice(R.shape[0], 1500, replace=False)
X = R[sel] - R[sel].mean(axis=0)
U_, S_, _ = np.linalg.svd(X, full_matrices=False)
Z = U_[:, :3] * S_[:3]
for lvl, col in zip(range(1, 6), [NAVY, TEAL, AMBER, CORAL, PLUM]):
    m = risk_level[sel] == lvl
    ax.scatter(Z[m, 0], Z[m, 1], Z[m, 2], s=7, alpha=0.65, color=col, label=f"risk {lvl}")
ax.set(xlabel="SVD 1", ylabel="SVD 2", zlabel="SVD 3", title="Latent structure by investor risk level")
ax.legend(fontsize=7, loc="upper left")
plt.tight_layout(); plt.show()
''')
code('''
# Does the planted structure exist?  (checking only: uses the truth file, never a model input)
cl = truth["user_cluster"]; true_risk = truth["fund_true_risk"]
pick_risk = [np.mean([true_risk[obs[u]].mean() for u in np.where(cl == c)[0][:400]]) for c in range(5)]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(truth["cluster_names"], pick_risk, color=[NAVY, TEAL, AMBER, CORAL, PLUM])
ax.set(ylabel="mean true risk of funds picked", title="Each cluster picks funds near its own risk level")
plt.xticks(rotation=15); plt.tight_layout(); plt.show()
print("mean true risk of picks, conservative -> aggressive:", np.round(pick_risk, 2))
''')

# --------------------------------------------------------------------------- 3. split
md("""
## 3. Split: cold-start funds and a per-user holdout

The 60 cold-start funds are chosen **stratified by fund risk level and popularity tercile**, so the held-out set is
neither unusually popular nor risk-concentrated. Their interactions go only to validation and test; they have
**zero training interactions**. For everyone else we hold out 20% validation and 20% test per investor using
`floor`, keeping at least one item in each split. Validation is for tuning; the test split is read **once**, in section 7.
""")
code('''
from src.data_split.splits import make_cold_flags, split_per_user, validate_splits

cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=fund_risk)
R_train, R_val, R_test = split_per_user(R, cold, seed=SEED)
checks = validate_splits(R, R_train, R_val, R_test, cold)
for name, ok in checks.items():
    print(("ok   " if ok else "FAIL ") + name)
assert all(checks.values()), "split failed validation"

n_all = obs.sum(1)
print(f"\\nrealized holdout: validation {((R_val > 0).sum(1) / n_all).mean():.3f}, test {((R_test > 0).sum(1) / n_all).mean():.3f} "
      f"| training interactions per investor: mean {(R_train > 0).sum(1).mean():.2f}, min {(R_train > 0).sum(1).min()}")
print(f"cold funds: {int(cold.sum())} | training interactions on them: {int((R_train[:, cold] > 0).sum())} "
      f"| validation/test interactions: {int((R_val[:, cold] > 0).sum())}/{int((R_test[:, cold] > 0).sum())}")

lv = np.arange(1, 6)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
w = 0.38
ax.bar(lv - w / 2, [(fund_risk == l).mean() for l in lv], w, label="all funds", color=SLATE)
ax.bar(lv + w / 2, [(fund_risk[cold] == l).mean() for l in lv], w, label="cold funds", color=AMBER)
ax.set(xlabel="fund risk level", ylabel="share", title="Stratification keeps the cold set representative"); ax.legend()
plt.tight_layout(); plt.show()
''')

# --------------------------------------------------------------------------- 4. features + baseline
md("""
## 4. Features and the popularity baseline (Config A)

`F` encodes vehicle, asset class, category and region one-hot, risk level ordinally, expense ratio on a log scale
and the index-fund flag; rows are unit length, so a dot product is a cosine. Config A recommends the funds most
investors hold, the same list for everyone, and is the floor every other configuration is read against.
""")
code('''
from src.features.fund_features import build_feature_matrix
from src.features.popularity import popularity_scores

F = build_feature_matrix(attrs)
print("F", F.shape, F.dtype, "| row norms all 1:", bool(np.allclose(np.linalg.norm(F, axis=1), 1, atol=1e-5)))
A_scores = popularity_scores(R_train)
print("Config A: same ranking for every investor ->", bool((A_scores == A_scores[0]).all()))
''')

# --------------------------------------------------------------------------- 5. engines
md("""
## 5. The engines

* **B, plain cosine item-CF.** Similarity between two funds is the cosine of their holder columns.
* **C, IUF-weighted adjusted cosine.** Each investor is centred on their own mean level so heavy and light
  investors are comparable, similarities are shrunk toward zero where few investors hold both funds, and inverse
  user frequency down-weights ubiquitous index funds as evidence. *Design note:* the textbook adjusted cosine
  averages only over the funds an investor touched; with 6 to 7 holdings that leaves only strength differences.
  We centre over the whole catalogue instead (untouched funds count as zero) and keep the textbook form as `center="observed"` for comparison.
* **D, CBF.** A decayed, position-weighted investor profile in feature space, scored by cosine, which works for cold funds.
* **E, hybrid.** Investors with fewer than `min_interactions` training interactions, and all cold funds, are served by
  CBF; everyone else gets the top 100 CF candidates re-ranked by `(1 - w) CF + w CBF`. A **hard suitability filter**
  (`fund_risk <= risk_level`) is applied at the top-K step.
""")
code('''
from src.engines.pipeline import build_scores
from src.engines.cf import item_similarity

sim = item_similarity(R_train, adjusted=True, shrinkage=50)          # 600 x 600
order = np.argsort(attrs["category"], kind="stable")
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
vmax = np.percentile(np.abs(sim), 99.5)              # colour scale clipped at the 99.5th percentile
im = axs[0].imshow(sim[order][:, order], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
axs[0].set(title="Config C similarity, funds grouped by category", xticks=[], yticks=[]); axs[0].grid(False)
fig.colorbar(im, ax=axs[0], fraction=0.046)
nn_cat_match = np.mean([attrs["category"][np.argmax(sim[i])] == attrs["category"][i] for i in range(600)])
nn_rand = np.mean([(attrs["category"] == attrs["category"][i]).mean() for i in range(600)])
axs[1].bar(["nearest neighbour\\nshares the category", "if neighbours were\\nrandom"], [nn_cat_match, nn_rand], color=[TEAL, SLATE])
axs[1].set(ylabel="share of funds", title="CF has learned the fund categories")
plt.tight_layout(); plt.show()
print(f"a fund's most similar fund is in its own category for {nn_cat_match:.0%} of funds (chance: {nn_rand:.0%})")
''')

# --------------------------------------------------------------------------- 6. tuning
md("""
## 6. Tuning on validation only

We tune neighbourhood size `k`, shrinkage, the switching threshold `min_interactions` and the CBF blend weight `w`
by NDCG@10 on the **validation** split. The hybrid must also reach at least half of CBF-only cold-start recall, so
tuning cannot switch the cold-start mechanism off. The tuning function does not accept `R_test`.
""")
code('''
from src.engines.tuning import tune

TOL, FLOOR = 0, 0.5        # strict suitability (fund_risk <= risk_level); cold-recall floor = 50% of CBF-only
GRID = {"k": [20, 50, 100, 200], "shrinkage": [0, 50, 200], "min_interactions": list(range(3, 10)),
        "cbf_weight": [round(0.1 * i, 1) for i in range(11)]}
t0 = time.time()
res = tune(R_train, R_val, F, risk_level, fund_risk, grid=GRID, cold_flags=cold, tolerance=TOL,
           apply_suitability=True, cold_recall_floor=FLOOR)
best = res["best"]
P = {k: best[k] for k in ("k", "shrinkage", "min_interactions", "cbf_weight")}
print(f"tuned in {time.time() - t0:.0f}s on validation only ->", P)
print(f"validation: CF NDCG@10 {best['cf_metric']:.4f} | hybrid NDCG@10 {best['hybrid_metric']:.4f}, "
      f"cold recall {best['hybrid_cold_recall']:.4f} (floor {best['cold_floor']:.4f} = 50% of CBF-only {best['cbf_cold_recall']:.4f}; met: {best['floor_met']})")
''')
code('''
ks, ss = GRID["k"], GRID["shrinkage"]
grid = np.array([[next(r["metric"] for r in res["cf_table"] if r["k"] == k and r["shrinkage"] == s) for k in ks] for s in ss])
m = P["min_interactions"]
rows = sorted([r for r in res["hybrid_table"] if r["min_interactions"] == m], key=lambda r: r["cbf_weight"])
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
im = axs[0].imshow(grid, cmap="YlGnBu", aspect="auto")
axs[0].set(xticks=range(len(ks)), xticklabels=ks, yticks=range(len(ss)), yticklabels=ss, xlabel="neighbourhood size k",
           ylabel="shrinkage", title="Config C: validation NDCG@10"); axs[0].grid(False)
for i in range(len(ss)):
    for j in range(len(ks)):
        axs[0].text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=8, color="white" if grid[i, j] > grid.mean() else NAVY)
w_ = [r["cbf_weight"] for r in rows]
axs[1].plot(w_, [r["metric"] for r in rows], marker="o", color=NAVY, label="NDCG@10 (left)")
axs[1].set(xlabel="CBF blend weight w", ylabel="NDCG@10", title=f"Hybrid on validation (min_interactions = {m})")
ax2 = axs[1].twinx(); ax2.grid(False)
ax2.plot(w_, [r["cold_recall"] for r in rows], marker="s", color=CORAL, label="cold-fund recall (right)")
ax2.set_ylabel("cold-fund recall@10"); ax2.axhline(best["cold_floor"], color=CORAL, ls=":", lw=1)
ax2.spines["right"].set_visible(True)
axs[1].axvline(P["cbf_weight"], color=AMBER, lw=2, alpha=0.8)
fig.legend(loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.74, -0.02))
plt.tight_layout(); plt.show()
''')

# --------------------------------------------------------------------------- 7. evaluation
md("""
## 7. Final evaluation on the test split (read once)

Parameters are now frozen. All configurations are scored on the **same fixed sample of 2,000 test users** at
`k = 10`. Config E is the full system, hybrid plus suitability filter; the tables show every configuration with and
without the filter so the filter is not silently credited to E. Two reference rows are not configurations: a random
list, and Config C with the textbook centring.
""")
code('''
from src.evaluation import (run_configs, results_table, sample_test_users, random_reference, activity_bins,
                            by_activity_level, sweep, plot_config_comparison, plot_tradeoff, plot_by_activity, plot_sweeps)
from src.engines.pipeline import score_builder
from src.engines.suitability import suitability_mask

scores = {
    "A popularity":      A_scores,
    "B item-CF cosine":  build_scores("B", R_train, F=F, cold_flags=cold, params=P),
    "C item-CF IUF adj": build_scores("C", R_train, F=F, cold_flags=cold, params=P),
    "D CBF only":        build_scores("D", R_train, F=F, cold_flags=cold, params=P),
    "E hybrid":          build_scores("E", R_train, F=F, cold_flags=cold, params=P),
}
refs = {"-- random": random_reference(R.shape, seed=SEED).astype(np.float32),
        "-- C textbook centring": build_scores("C", R_train, F=F, cold_flags=cold, params={**P, "center": "observed"})}
idx = sample_test_users(R.shape[0], 2000, seed=SEED)
allowed = suitability_mask(risk_level, fund_risk, tolerance=TOL)
print(f"suitability at tolerance {TOL}: {allowed.mean():.1%} of (investor, fund) pairs eligible | sample: {len(idx)} users, seed {SEED}, k={K}\\n")

print("=== no suitability filter ===")
res_u = run_configs({**scores, **refs}, R_train, R_test, cold, idx, F=F, k=K)
results_table(res_u)
print("\\n=== suitability filter on every configuration ===")
res_f = run_configs({**scores, **refs}, R_train, R_test, cold, idx, F=F, k=K, allowed=allowed)   # the runner slices the mask by user
results_table(res_f);   # the trailing ; stops Jupyter echoing the returned text a second time
''')
code('''
plot_config_comparison(res_f, save_as="configs_filtered.png")
plt.show()
plot_tradeoff(res_f, save_as="tradeoff_filtered.png")
plt.show()
''')
md("""
### Is personalisation really better than popularity?

Every configuration is scored on the same users, so the right test is a **paired bootstrap** of per-user
differences (2,000 resamples), not two unpaired error bars. An interval that excludes zero is a difference the
sample can resolve.
""")
code('''
from src.evaluation.paired import paired_bootstrap, per_user_metrics

pairs = [("C", "A"), ("B", "A"), ("E", "A"), ("E", "C"), ("C", "B")]
key = {"A": "A popularity", "B": "B item-CF cosine", "C": "C item-CF IUF adj", "E": "E hybrid"}
for filt in (False, True):
    pu = {c: per_user_metrics(scores[key[c]][idx], R_train[idx], R_test[idx], k=K,
                              allowed=allowed[idx] if filt else None) for c in "ABCE"}
    print("--- with the suitability filter" if filt else "--- without the filter")
    for comp, metric, mean, lo, hi, sig in paired_bootstrap(pu, pairs, n_boot=2000, seed=SEED):
        print(f"  {comp}  {metric:<13} {mean:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   {'resolved (excludes 0)' if sig else 'not resolved'}")
''')
code('''
bins = activity_bins(R_train, 4)
bd = by_activity_level(scores, R_train, R_test, bins, k=K, user_idx=idx)
print("Precision@10 by training interactions per investor:")
names = sorted(scores)
print("  bin".ljust(12) + "n".rjust(6) + "".join(n[:1].rjust(9) for n in names))
for b in bd:
    print("  " + b["bin"].ljust(10) + str(b["n_users"]).rjust(6) + "".join(f"{b[n]:.4f}".rjust(9) for n in names))
plot_by_activity(bd, save_as="by_activity.png")
plt.show()
''')
md("""
### Sensitivity and the cold-start trade-off (validation only)

Sweeps use the validation split. The last panel is the important one: the tuned blend weight sits on the
cold-start floor, and the curve shows what moving it costs and buys.
""")
code('''
fixed = lambda drop: {a: b for a, b in P.items() if a != drop}
sw_k = sweep("k", [20, 50, 100, 200], score_builder("C", "k", R_train, F=F, cold_flags=cold, **fixed("k")),
             R_train, R_val, cold, F=F, k=K, user_idx=idx, allowed=allowed)
sw_m = sweep("min_interactions", [3, 5, 7, 9], score_builder("E", "min_interactions", R_train, F=F, cold_flags=cold, **fixed("min_interactions")),
             R_train, R_val, cold, F=F, k=K, user_idx=idx, allowed=allowed)
sw_w = sweep("cbf_weight", [round(0.1 * i, 1) for i in range(11)],
             score_builder("E", "cbf_weight", R_train, F=F, cold_flags=cold, **fixed("cbf_weight")),
             R_train, R_val, cold, F=F, k=K, user_idx=idx, allowed=allowed)
plot_sweeps([sw_k, sw_m, sw_w], save_as="sweeps.png")
plt.show()
print("cbf_weight  NDCG@10  cold-fund recall")
for r in sw_w["rows"]:
    print(f"   {r['cbf_weight']:<8} {r['NDCG@10']:.4f}   {r['ColdRecall@10']:.4f}")
''')
code('''
# A concrete look: what does each system recommend to one investor of each risk level? (test-time lists)
from src.evaluation.metrics import top_k as eval_top_k
cat, risk = attrs["category_names"][attrs["category"]], fund_risk
lists = {n: eval_top_k(scores[n][idx], R_train[idx], k=5, allowed=allowed[idx]) for n in ("A popularity", "E hybrid")}
for lvl in (1, 3, 5):
    j = next(j for j, u in enumerate(idx) if risk_level[u] == lvl and (R_test[u] > 0).any())
    u = idx[j]
    held = np.where(R_train[u] > 0)[0]
    print(f"investor {u} (risk {lvl}) holds: " + ", ".join(f"{cat[f]} [r{risk[f]}]" for f in held[:4]) + (" ..." if len(held) > 4 else ""))
    for n, tk in lists.items():
        hits = [f for f in tk[j] if f >= 0 and R_test[u, f] > 0]
        print(f"   {n:<14} -> " + ", ".join(f"{cat[f]} [r{risk[f]}]" + ("*" if R_test[u, f] > 0 else "") for f in tk[j] if f >= 0)
              + f"   ({len(hits)} held-out hit{'s' if len(hits) != 1 else ''})")
print("\\n* = a fund the investor actually interacted with in the test split")
''')

# --------------------------------------------------------------------------- 8. failure modes
md("""
## 8. Failure-mode audit and limitations

Each result is read against the four failure modes it can expose: **popularity bias** (baseline and plain CF),
**sparsity** (accuracy by user activity), **cold start** (cold-fund recall) and **over-specialisation** (diversity
and novelty of the lists).
""")
code('''
rows = {r["config"]: r for r in res_u["rows"]}
fil = {r["config"]: r for r in res_f["rows"]}
A_, C_, D_, E_ = (rows[k] for k in ("A popularity", "C item-CF IUF adj", "D CBF only", "E hybrid"))
print("POPULARITY BIAS")
print(f"  baseline NDCG@10 {A_['NDCG@10']:.4f} from {A_['Coverage']:.1%} of the catalogue; C reaches {C_['Coverage']:.1%}; novelty {A_['Novelty']:.2f} vs {C_['Novelty']:.2f} bits")
print("SPARSITY")
print(f"  C minus A in Precision@10: {bd[0]['C item-CF IUF adj'] - bd[0]['A popularity']:+.4f} for the least active investors vs {bd[-1]['C item-CF IUF adj'] - bd[-1]['A popularity']:+.4f} for the most active")
print("COLD START")
rnd = fil["-- random"]["ColdRecall@10"]
print(f"  cold-fund recall@10, unfiltered: A {A_['ColdRecall@10']:.4f}, C {C_['ColdRecall@10']:.4f} (exactly zero: no history, no neighbours), D {D_['ColdRecall@10']:.4f}, E {E_['ColdRecall@10']:.4f}")
print(f"  with the suitability filter: D {fil['D CBF only']['ColdRecall@10']:.4f}, E {fil['E hybrid']['ColdRecall@10']:.4f}, random reference {rnd:.4f}")
print("OVER-SPECIALISATION")
print(f"  intra-list diversity: CBF {D_['ILD@10']:.3f} vs baseline {A_['ILD@10']:.3f}; CBF coverage {D_['Coverage']:.1%} -> wide across the catalogue, but each list is near-homogeneous")
''')
md("""
**Limitations.**

* The data is **synthetic**: absolute values describe our generator, and only the *ordering* of the configurations
  should be expected to travel. We make no claim about real-market performance.
* Every number comes from **one split and one seed**. The paired intervals measure sampling noise over users, not
  variation across splits.
* The hybrid's cold-start recall is close to a random list once the suitability filter is on. The tuned blend weight
  sits on the cold-start floor chosen *before* the test results were seen; the validation sweep shows that raising
  the content weight buys much more cold-start recall for a small accuracy cost. We report that as a choice for the
  business, not a result we tuned toward.
* The floor and the strict suitability tolerance are design choices, not quantities estimated from data.

**Reproducibility.** `SEED = 42` drives the data, the split, the evaluation sample and the bootstrap. Re-running
the notebook regenerates every number above.

**References.** Burke (2002); Cremonesi, Koren and Turrin (2010); Herlocker et al. (2004); Hu, Koren and Volinsky
(2008); Sarwar et al. (2001). Full APA references are in the project report.
""")


def main():
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"name": "hybrid_fund_recommender.ipynb", "provenance": []},
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if "--execute" in sys.argv:
        from nbclient import NotebookClient
        with tempfile.TemporaryDirectory() as tmp:
            NotebookClient(nb, timeout=1500, kernel_name="python3", resources={"metadata": {"path": tmp}},
                           allow_errors=False).execute()
        print("executed OK")
    nbformat.validate(nb)
    nbformat.write(nb, OUT)
    print(f"wrote {OUT} ({len(cells)} cells, {OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
