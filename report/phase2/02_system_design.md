## System Design

**Dominant failure mode.** Phase 1 combined item-based collaborative filtering (CF) and content-based filtering (CBF) in a switching-then-cascade hybrid with a hard suitability filter (Burke, 2002). CF cannot score a fund nobody has held, so the hybrid gave each of the 60 cold funds the average CF score of its candidate list. A placeholder in the middle of the distribution almost never beats the best warm funds, so cold funds rarely reached a top-10 list.

**Advanced technique: a feature-augmented hybrid (Config F).** F combines a collaborative and a content component inside one model, a meta-level hybrid in Burke's (2002) terms. It has three steps.

1. **Factorisation.** Implicit alternating least squares (Hu et al., 2008) on the confidence-weighted interaction matrix, with confidence 1 + α·strength, learns 64-dimensional vectors for investors and warm funds.
2. **Mapping.** A ridge regression fitted on the 540 warm funds maps fund attributes (asset class, category, region, vehicle, risk, expense ratio, index status) to fund vectors (Gantner et al., 2010). This gives each cold fund a vector in the same space as the warm funds.
3. **Scoring.** Every fund is scored as investor vector · fund vector, so cold funds compete with warm ones on one scale. A cold fund with missing attributes is excluded, never given a placeholder.

The suitability mask is unchanged: it is applied at the top-K step, so no score can outvote it. F was tuned on validation only, under a rule fixed in advance: maximise NDCG@10, subject to cold recall at least that of the stronger CBF baseline and coverage of at least 0.40. Ten of the 72 settings qualified. The rule chose 64 factors, α = 40 and regularisation 200.

**Why this technique over simpler alternatives.** The simplest fix was the switching weight α_i = min(n_i/K, 1) from Module 11. We tested it per fund and it changed nothing, because it cannot reach cold funds: they have n_i = 0 under any K. Among the brief's other options, GRU4Rec needs ordered sessions, which holdings data lack. NCF and AutoRec learn only from interaction identifiers, so they share CF's blindness to cold funds, and well-tuned matrix factorisation matches NCF on accuracy (Rendle et al., 2020). Mapping attributes into the factor space attacks the failure mode directly, at the cost of one ridge regression.
