# Theory Mapping to AAI6650 Modules 1–6

| Course module | Project connection |
|---|---|
| Module 1: Introduction to Recommender Systems | Frames the recommendation objective, implicit-feedback setting, user-item interaction matrix, sparsity, cold start, and top-N evaluation. |
| Module 2: Types of Recommender Systems | Motivates the use of collaborative filtering, content-based filtering, and a hybrid design rather than relying on one recommender type. |
| Module 3: Collaborative Filtering Techniques | Supports item-based CF, cosine/adjusted-cosine similarity, neighborhood design, popularity effects, and sparse-interaction reasoning. |
| Module 4: Building a Collaborative Filtering Recommendation System | Connects the shared train/validation/test split, candidate scoring, parameter tuning, reproducibility, and offline CF evaluation pipeline. |
| Module 5: Content-Based Recommender System | Supports fund feature representation, user profiles, cosine similarity, cold-start handling, and the risk of over-specialization. |
| Module 6: Building a Content-Based Recommendation System | Connects feature-matrix construction, normalization, CBF scoring, integration with CF, hybrid switching/cascade behavior, and comparative evaluation. |

## How the mapping is used

The project does not treat the six modules as six independent algorithms. Instead, Modules 1–2 establish the problem and system choices; Modules 3–4 support the collaborative-filtering branch and its implementation; and Modules 5–6 support the content-based branch and its implementation. The hybrid combines the strengths of both branches while the suitability filter enforces a domain constraint that similarity alone cannot guarantee.
