# engines: Bijay

CF engine, CBF engine, hybrid logic, suitability filter, tuning.

**Produces:** score matrices (10000 × 600, float32) for Configs B, C, D, E
**Consumes:** `R_train`, `R_val`, `cold_flags`, `F`, `risk_level`, `fund_attributes`

Files:
- `cf.py`: item-based CF (plain cosine, IUF-weighted adjusted cosine, shrinkage); user-based risk-restricted variant, chunked
- `cbf.py`: decayed, position-weighted user profile, cosine scoring
- `hybrid.py`: switching-then-cascade hybrid
- `suitability.py`: hard risk filter and top-K
- `tuning.py`: tune `k`, shrinkage, switching threshold on validation only

Until Khushi's `F` is ready, use simple placeholder features for CBF.
