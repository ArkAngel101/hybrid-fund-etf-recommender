"""Figures for the slide deck, in the deck's palette. Reads data_v1 only (no test split).

    python slides/make_assets.py        # writes slides/assets/*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_gen.load_data import load_data_v1                     # noqa: E402
from src.data_split.splits import SEED, make_cold_flags, split_per_user  # noqa: E402
from src.engines.cf import item_similarity                          # noqa: E402

OUT = ROOT / "slides" / "assets"
OUT.mkdir(exist_ok=True)
NAVY, TEAL, AMBER, CORAL, SLATE, PLUM, LIGHT = "#0B3C49", "#1B998B", "#F2B134", "#E4572E", "#5C6B73", "#9B7FD1", "#F6F8F7"
d = load_data_v1()
R, risk, attrs = d["R"], d["risk_level"], d["fund_attributes"]
obs = R > 0

# 1. 3-D latent structure on the dark title slide: investors in the first three SVD components,
#    coloured by observed risk level (conservative -> aggressive)
rng = np.random.default_rng(SEED)
sel = rng.choice(R.shape[0], 2200, replace=False)
X = R[sel] - R[sel].mean(axis=0)
U, S, _ = np.linalg.svd(X, full_matrices=False)
Z = U[:, :3] * S[:3]
fig = plt.figure(figsize=(6.4, 6.0), facecolor=NAVY)
ax = fig.add_subplot(111, projection="3d", facecolor=NAVY)
ramp = ["#7FDBCA", "#B5E48C", AMBER, "#F58A4B", CORAL]
for lvl, col in zip(range(1, 6), ramp):
    m = risk[sel] == lvl
    ax.scatter(Z[m, 0], Z[m, 1], Z[m, 2], s=16, alpha=0.85, color=col, linewidths=0, depthshade=True)
lo, hi = np.percentile(Z, [1, 99], axis=0)
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
ax.set_axis_off()
ax.view_init(elev=16, azim=-52)
ax.set_box_aspect((1.35, 1, 0.8))
fig.subplots_adjust(-0.12, -0.12, 1.12, 1.12)
fig.savefig(OUT / "latent3d_dark.png", dpi=200, facecolor=NAVY)
plt.close(fig)

# 2. long tail on a light slide
pf = obs.sum(0)
order = np.argsort(-pf)
idx = attrs["is_index_fund"].astype(bool)
fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor="white")
ax.bar(np.arange(600), pf[order], width=1.0, color=np.where(idx[order], AMBER, SLATE))
ax.set_yscale("log")
ax.set_xlabel("fund rank by popularity", color=NAVY); ax.set_ylabel("investors holding the fund (log)", color=NAVY)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(colors=NAVY); ax.grid(alpha=0.25, axis="y")
ax.text(55, pf.max() * 0.55, "22 index funds hold 26%\nof all interactions", color=NAVY, fontsize=11, fontweight="bold", va="top")
fig.tight_layout(); fig.savefig(OUT / "longtail.png", dpi=200); plt.close(fig)

# 3. similarity learned by CF, funds grouped by category
cold = make_cold_flags(R, n_cold=60, seed=SEED, fund_risk=d["fund_risk"])
R_train, _, _ = split_per_user(R, cold, seed=SEED)
sim = item_similarity(R_train, adjusted=True, shrinkage=50)
o = np.argsort(attrs["category"], kind="stable")
vmax = np.percentile(np.abs(sim), 99.5)
from matplotlib.colors import LinearSegmentedColormap                # noqa: E402
cmap = LinearSegmentedColormap.from_list("tealnavy", ["#FFFFFF", "#7FDBCA", TEAL, NAVY])
fig, ax = plt.subplots(figsize=(4.6, 4.6), facecolor="white")
ax.imshow(np.clip(sim[o][:, o], 0, vmax * 0.8), cmap=cmap, vmin=0, vmax=vmax * 0.8)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(pad=0.2); fig.savefig(OUT / "similarity.png", dpi=200); plt.close(fig)
print("assets:", sorted(p.name for p in OUT.glob("*.png")))

# facts the deck quotes that are not in the results tables
import json                                                          # noqa: E402
from src.features.fund_features import build_feature_matrix          # noqa: E402
nn = np.mean([attrs["category"][np.argmax(sim[i])] == attrs["category"][i] for i in range(600)])
chance = np.mean([(attrs["category"] == attrs["category"][i]).mean() for i in range(600)])
F = build_feature_matrix(attrs)
pop_c, pop_w = obs.sum(0), R.sum(0)
rk = lambda x: np.argsort(np.argsort(x)).astype(float)
facts = {"nn_category_match": float(nn), "nn_category_chance": float(chance), "F_dim": int(F.shape[1]),
         "density": float(obs.mean()), "index_share": float(np.sort(pf)[::-1][:22].sum() / pf.sum()),
         "pop_count_vs_weighted_spearman": float(np.corrcoef(rk(pop_c), rk(pop_w))[0, 1])}
json.dump(facts, open(OUT / "facts.json", "w"), indent=1)
print(facts)
