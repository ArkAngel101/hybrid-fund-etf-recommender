## System Design

Phase 1 combined item-based collaborative filtering (CF) and content-based filtering (CBF) in a switching-then-cascade hybrid (Burke, 2002), with a hard suitability filter. Its weak point was structural. CF cannot score a fund nobody has held, so the hybrid gave each of the 60 cold funds the *average* CF score of the candidate list as a placeholder. A placeholder near the middle of the distribution almost never beats the best warm funds, so cold funds rarely reached a top-10 list.

Phase 2 replaces the placeholder with a real collaborative score (Config F). It has three steps.

1. **Implicit matrix factorisation.** Alternating least squares on the confidence-weighted interaction matrix (Hu et al., 2008) learns a 64-dimensional vector for every investor and every warm fund. Interaction strengths keep their Phase 1 values and enter as confidence 1 + α·strength.
2. **Attribute-to-factor mapping.** A ridge regression, fitted on the 540 warm funds, predicts a fund's factor vector from its attributes: asset class, category, region, vehicle, risk level, expense ratio and index status (Gantner et al., 2010). Applied to a cold fund, it gives that fund a vector in the same space as the warm funds.
3. **One scoring rule.** Every fund, warm or cold, is scored as investor vector · fund vector. Cold funds therefore compete with warm funds on one scale instead of being ranked below them by construction. A cold fund whose attributes are missing or all zero cannot be mapped. It is excluded from the candidate pool rather than given a placeholder.

We also tested the per-fund blend the team first proposed, α_i = min(n_i/K, 1), which mixes a fund's learned and mapped vectors by its history. It changed almost nothing. Cold funds get α_i = 0 under any K, so they are scored as before, and blending warm funds' vectors with their mapped vectors barely moves the ranking (test NDCG@10 0.1379 against 0.1380). The deployed model uses K = 0. The gain comes from the mapping.

The suitability filter is unchanged. It is a hard mask at the top-K step, so no score can outvote it. Factors, regularisation, confidence weight and mapping penalty were tuned on validation only. The rule was fixed before the grid ran: maximise NDCG@10, subject to cold-fund recall at least that of the stronger content-based baseline and catalogue coverage of at least 0.40. Ten of the 72 settings met both constraints. The rule chose 64 factors, α = 40 and regularisation 200.
