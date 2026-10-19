# Project Overview

## Goal

Design, implement and evaluate a hybrid recommender that suggests mutual funds and ETFs to existing investors in a retail brokerage app. It combines collaborative filtering (CF), content-based filtering (CBF) and a suitability filter. It is evaluated on synthetic data with a known latent structure. The notebook uses numpy and matplotlib only and runs in Google Colab.

This builds on our earlier discussion work (IUF-weighted adjusted cosine CF, risk-profile neighbor selection, CBF/hybrid switching thresholds).

## Domain constraints

1. **Implicit feedback only.** Signals are holdings, purchases, watchlist adds and sells, not star ratings. RMSE is inappropriate; ranking metrics are needed.
2. **Extreme sparsity and long tail.** Each user touches a tiny share of the catalog; a few popular index funds dominate.
3. **Cold start.** New funds launch with no history; new investors arrive with no holdings.
4. **Suitability and risk.** Recommendations must respect investor risk profile; popularity alone can be unsuitable.
5. **Diversification.** Recommending more of what the investor already holds ignores diversification principles (Markowitz, 1952).

## System design

Switching-then-cascade hybrid, because no single paradigm handles all five constraints (Burke, 2002).

| Component | Design choice | Justification |
|---|---|---|
| Signal construction | Position-weighted implicit score per user-fund pair: holdings > purchases > watchlist adds | Converts heterogeneous implicit events into one confidence-weighted matrix (Hu et al., 2008) |
| CF engine | Item-based CF with IUF-weighted adjusted cosine (main). User-based variant restricted to risk-profile neighbors, computed in chunks (comparison) | Adjusted cosine removes user-mean bias; IUF down-weights ubiquitous funds (Sarwar et al., 2001). Full user-user matrix ≈ 800 MB vs. 600 × 600 for item-based |
| CBF engine | Fund feature vectors (asset class, category, expense ratio, risk level, region) with decayed, position-weighted user profile | Covers cold-start funds CF cannot score |
| Hybrid logic | Switch to CBF when a fund or user has fewer than a set number of interactions; otherwise cascade CF candidates re-ranked by CBF similarity | Targets cold start and over-specialization separately |
| Suitability filter | Hard filter on risk-level compatibility before final top-K | Domain constraint pure CF cannot enforce |

## Scope boundaries

- Synthetic data limits what we can claim. We make **no claims about real-market performance**.
- State dataset settings in the report and acknowledge this in the Limitation Analysis.
