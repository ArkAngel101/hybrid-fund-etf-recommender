"""Toy-array tests for src/evaluation (owner: Jiahe).

    python tests/test_evaluation.py

No pytest — the project ships numpy and matplotlib only, and this has to run in Colab.

Every expected value below was worked out by hand on an array small enough to check on
paper. That is the point: these catch the mistakes that do not raise. An off-by-one in the
NDCG discount, a popularity floor in the wrong place and an argpartition that returns the
right set in the wrong order all produce plausible numbers and no error.

One of them already earned its keep. The catalog_coverage case was written expecting 4/6
and the code returned 5/6; the code was right and the hand arithmetic was wrong —
{1,2,3} union {5,4,3} is five distinct funds, not four.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation import (  # noqa: E402
    catalog_coverage,
    evaluate_one,
    cold_fund_recall,
    intra_list_diversity,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
    run_configs,
    sample_test_users,
    top_k,
)

PASS = FAIL = 0


def check(name, got, want, tol=1e-9):
    global PASS, FAIL
    ok = abs(float(got) - float(want)) <= tol
    PASS, FAIL = PASS + ok, FAIL + (not ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name:<42} got {float(got):.6f}  want {float(want):.6f}")


# Two users, six funds. Relevance is "held out and non-zero".
REL = np.array([
    [0, 1, 1, 0, 0, 1],
    [1, 0, 0, 0, 1, 0],
], dtype=bool)
RECS = np.array([
    [1, 2, 3],      # user 0: funds 1 and 2 relevant, 3 is not -> 2 of 3
    [5, 4, 3],      # user 1: fund 4 relevant, 5 and 3 are not  -> 1 of 3
], dtype=int)

# precision: (2/3 + 1/3) / 2 = 0.5
check("precision_at_k", precision_at_k(RECS, REL, k=3), 0.5)

# recall: user 0 has 3 relevant, caught 2 -> 2/3. user 1 has 2, caught 1 -> 1/2.
check("recall_at_k", recall_at_k(RECS, REL, k=3)[0], (2 / 3 + 1 / 2) / 2)
check("recall_at_k users counted", recall_at_k(RECS, REL, k=3)[1], 2)

# NDCG. discounts 1/log2(2), 1/log2(3), 1/log2(4) = 1, 0.63093, 0.5
d = 1.0 / np.log2(np.arange(2, 5))
dcg0 = d[0] + d[1]                 # hits at ranks 1 and 2
idcg0 = d[0] + d[1] + d[2]         # 3 relevant, all would fit in k=3
dcg1 = d[1]                        # hit at rank 2
idcg1 = d[0] + d[1]                # 2 relevant
check("ndcg_at_k", ndcg_at_k(RECS, REL, k=3), (dcg0 / idcg0 + dcg1 / idcg1) / 2)

# coverage: {1,2,3} union {5,4,3} = {1,2,3,4,5}, five of six
check("catalog_coverage", catalog_coverage(RECS, 6), 5 / 6)

# novelty. Training below: fund popularity over 2 users.
TRAIN = np.array([
    [1, 1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0],
], dtype=float)
# pop = [1.0, 0.5, 0, 0, 0, 0] -> floored at 1/2 -> [1, .5, .5, .5, .5, .5]
# self-info = [0, 1, 1, 1, 1, 1]; the six recommended slots are funds 1,2,3,5,4,3
check("novelty", novelty(RECS, TRAIN), 1.0)

# cold-fund recall. Funds 3,4,5 are cold.
COLD = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
# user 0: cold relevant = {5}; recommended cold = {3}; hit 0 -> 0/1
# user 1: cold relevant = {4}; recommended cold = {5,4,3}; hit 4 -> 1/1
check("cold_fund_recall", cold_fund_recall(RECS, REL, COLD, k=3)[0], 0.5)
check("cold_fund_recall users counted", cold_fund_recall(RECS, REL, COLD, k=3)[1], 2)

# ILD on orthogonal unit features: every pairwise cosine is 0, so ILD = 1.
F_ORTH = np.eye(6, dtype=float)
check("intra_list_diversity orthogonal", intra_list_diversity(RECS, F_ORTH), 1.0)
# All funds identical: every cosine is 1, so ILD = 0.
F_SAME = np.ones((6, 3), dtype=float)
check("intra_list_diversity identical", intra_list_diversity(RECS, F_SAME), 0.0)

# top_k must exclude funds already held in training, and rank by score descending.
SCORES = np.array([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]])
HELD = np.array([[1, 0, 1, 0, 0, 0]], dtype=float)
got = top_k(SCORES, HELD, k=2)
check("top_k masks held, rank 1", got[0, 0], 1)
check("top_k masks held, rank 2", got[0, 1], 3)

# Negative scores must survive masking: a held fund becomes -inf, not 0, so it cannot
# outrank a genuinely low-scoring one. This is the bug the -inf convention exists for.
NEG = np.array([[-0.1, -0.9, -0.5]])
HELD2 = np.array([[1, 0, 0]], dtype=float)
check("top_k keeps negatives ordered", top_k(NEG, HELD2, k=2)[0, 0], 2)

# sample_test_users is reproducible and sorted.
a = sample_test_users(1000, 50, seed=7)
b = sample_test_users(1000, 50, seed=7)
check("sample_test_users reproducible", float(np.array_equal(a, b)), 1.0)
check("sample_test_users sorted", float(np.all(np.diff(a) > 0)), 1.0)
check("sample_test_users size", len(a), 50)
check("sample_test_users caps at n_users", len(sample_test_users(20, 50, seed=7)), 20)

# -1 padding. src/engines/suitability.top_k returns -1 for a slot with no eligible fund, and
# numpy reads -1 as the LAST column rather than as missing. Unguarded, the case below reads
# Precision@2 as 1.0000 instead of 0.5000 — a clean doubling, with nothing raised.
PAD = np.array([[2, -1]], dtype=int)
PAD_REL = np.array([[0, 0, 1]], dtype=bool)
check("precision ignores -1 padding", precision_at_k(PAD, PAD_REL, k=2), 0.5)
check("recall ignores -1 padding", recall_at_k(PAD, PAD_REL, k=2)[0], 1.0)
# NDCG: one hit at rank 1, one relevant fund -> DCG = IDCG = 1
check("ndcg ignores -1 padding", ndcg_at_k(PAD, PAD_REL, k=2), 1.0)
# Coverage counts one real fund out of three, not two.
check("coverage ignores -1 padding", catalog_coverage(PAD, 3), 1 / 3)
# Novelty averages over filled slots only. Fund 2 unseen in training -> popularity floored at
# 1/1 = 1.0 -> self-information 0. Were -1 counted, fund 2 would be averaged in twice, same
# value here, so use a training matrix that separates them.
PAD_TRAIN = np.array([[1, 1, 0]], dtype=float)
# pop = [1, 1, 0] -> floored [1, 1, 1] -> self-info [0, 0, 0]; any averaging gives 0.
check("novelty ignores -1 padding", novelty(PAD, PAD_TRAIN), 0.0)
# Cold-fund recall: fund 2 is cold and relevant and recommended -> 1/1.
check("cold recall ignores -1 padding",
      cold_fund_recall(PAD, PAD_REL, np.array([0, 0, 1], dtype=bool), k=2)[0], 1.0)
# ILD needs two real funds; a one-fund list is undefined, not zero, so it is dropped and the
# mean over an empty set is reported as 0.0 rather than crashing.
check("ild drops lists shorter than two", intra_list_diversity(PAD, np.eye(3)), 0.0)

# top_k emits -1 itself when a slot has no eligible fund, so the two halves agree.
ALL_HELD = np.array([[1, 1, 0]], dtype=float)
got_pad = top_k(np.array([[0.9, 0.8, 0.7]]), ALL_HELD, k=3)
check("top_k pads with -1, real fund first", got_pad[0, 0], 2)
check("top_k pads with -1, slot 2 empty", got_pad[0, 1], -1)
check("top_k pads with -1, slot 3 empty", got_pad[0, 2], -1)

# The suitability mask must follow the user sample. Found by Bijay on 21 Oct: run_configs
# used to pass a full-size `allowed` straight through, and evaluate_one then sliced it by
# batch position against an already-sampled score matrix. With 2,000 sampled users and a
# batch of 500 the shapes agree, so nothing raises — every user is simply scored against a
# different user's eligible funds. Below, the sampled users are the ones allowed fund 1, and
# fund 1 is the relevant one, so the answer is 1.0; before the fix it came out 0.0.
N_U, N_F, BATCH = 1000, 2, 500
MASK_TRAIN = np.zeros((N_U, N_F), dtype=np.float32)
MASK_TEST = np.zeros((N_U, N_F), dtype=np.float32)
MASK_TEST[:, 1] = 1.0
MASK_ALLOWED = np.zeros((N_U, N_F), dtype=bool)
MASK_ALLOWED[:BATCH, 0] = True        # first half may only be shown fund 0
MASK_ALLOWED[BATCH:, 1] = True        # second half may only be shown fund 1
MASK_SCORES = np.ones((N_U, N_F), dtype=np.float32)
MASK_IDX = np.arange(BATCH, N_U)      # evaluate the second half only
_r = run_configs({"X": MASK_SCORES}, MASK_TRAIN, MASK_TEST, np.zeros(N_F, bool),
                 MASK_IDX, k=1, allowed=MASK_ALLOWED, batch_size=BATCH)
check("allowed follows the user sample", _r["rows"][0]["Precision@1"], 1.0)

# A 1-D mask is a property of funds, not users, so it needs no slicing.
_r1 = run_configs({"X": MASK_SCORES}, MASK_TRAIN, MASK_TEST, np.zeros(N_F, bool),
                  MASK_IDX, k=1, allowed=np.array([False, True]), batch_size=BATCH)
check("1-D allowed needs no slicing", _r1["rows"][0]["Precision@1"], 1.0)

# evaluate_one refuses a per-user mask that does not match its own user count, so the same
# mistake cannot be made by calling it directly.
try:
    evaluate_one("X", MASK_SCORES[MASK_IDX], MASK_TRAIN[MASK_IDX], MASK_TEST[MASK_IDX],
                 k=1, allowed=MASK_ALLOWED, batch_size=BATCH)
    check("evaluate_one rejects unsliced mask", 0.0, 1.0)
except ValueError:
    check("evaluate_one rejects unsliced mask", 1.0, 1.0)

# run_configs must refuse a score matrix of the wrong shape rather than broadcast it.
try:
    run_configs({"A": np.zeros((2, 5))}, np.zeros((2, 6)), np.zeros((2, 6)),
                np.zeros(6, bool), np.arange(2))
    check("run_configs rejects wrong shape", 0.0, 1.0)
except ValueError:
    check("run_configs rejects wrong shape", 1.0, 1.0)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
