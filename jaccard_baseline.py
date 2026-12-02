"""Jaccard item-to-item baseline (similarity-based recommendation, as in class).

Each book is represented by the set of users who shelved it in the training data. A
candidate book c is scored by its Jaccard similarity to the user's last k books R_u:

    J(c, j) = |U_c ∩ U_j| / |U_c ∪ U_j|,
    mean score = (1/|R_u|) * sum_j J(c, j),    max score = max_j J(c, j).

No parameters are learned. The baseline uses exactly the same saved candidate pairs and the
same recent window (k = 5) as the BPR-based models, so its accuracy is directly comparable.
A candidate never seen in training has no users, so all its similarities are 0.

    python jaccard_baseline.py --results results

reads results/split_assignments.csv and the saved pairs, and writes
results/jaccard_<phase>_predictions.csv for the validation and test phases.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def item_user_matrix(train):
    """Binary item-by-user matrix from training rows, plus the item index."""
    items = pd.Index(train["item"].unique())
    users = pd.Index(train["user"].unique())
    rows = items.get_indexer(train["item"])
    cols = users.get_indexer(train["user"])
    data = np.ones(len(train), dtype=np.float32)
    X = csr_matrix((data, (rows, cols)), shape=(len(items), len(users)))
    X.sum_duplicates()
    return X, items


def pairwise_jaccard(X, sizes, left, right, nnz_budget=30_000_000):
    # jaccard for each (left[i], right[i]) row pair of X, done in batches so memory stays ok
    out = np.zeros(len(left), dtype=np.float64)
    cost = sizes[left] + sizes[right]  # work per pair ~ both books' user counts
    start = 0
    while start < len(left):
        # grow the batch until it hits ~nnz_budget nonzeros
        end = start + max(1, int(np.searchsorted(np.cumsum(cost[start:]), nnz_budget)))
        a, b = left[start:end], right[start:end]
        inter = np.asarray(X[a].multiply(X[b]).sum(axis=1)).ravel()  # |U_c ∩ U_j| = dot product of the two binary rows
        union = sizes[a] + sizes[b] - inter  # |U_c ∪ U_j| = |U_c| + |U_j| - overlap
        out[start:end] = np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64),
                                   where=union > 0)  # 0 if neither book has users
        start = end
    return out


def jaccard_margins(train, recent, pairs):
    # score both candidates of each pair, return mean and max jaccard margins (a - b)
    X, items = item_user_matrix(train)  # item x user binary matrix from training rows
    sizes = np.asarray(X.getnnz(axis=1), dtype=np.float64)  # |U_c| for every book
    hist = recent[["user", "item"]].copy()
    hist["j"] = items.get_indexer(hist["item"])  # recent books -> row index
    scores = {}
    for side in ("item_a", "item_b"):
        cand = pd.DataFrame({"pair": np.arange(len(pairs)), "user": pairs["user"].to_numpy(),
                             "c": items.get_indexer(pairs[side])})
        m = cand.merge(hist[["user", "j"]], on="user")  # one row per (pair, recent book)
        m["jac"] = 0.0
        ok = (m.c.to_numpy() >= 0) & (m.j.to_numpy() >= 0)  # unseen candidate -> -1, leave its jaccard at 0
        # compute each distinct (candidate, recent book) pair only once
        key = pd.DataFrame({"c": m.c.to_numpy()[ok], "j": m.j.to_numpy()[ok]})
        uniq = key.drop_duplicates().reset_index(drop=True)
        uniq["jac"] = pairwise_jaccard(X, sizes, uniq.c.to_numpy(), uniq.j.to_numpy())
        m.loc[ok, "jac"] = key.merge(uniq, on=["c", "j"], how="left")["jac"].to_numpy()
        g = m.groupby("pair").jac  # aggregate over the 5 recent books
        scores[side] = (g.mean().reindex(range(len(pairs)), fill_value=0.0).to_numpy(),
                        g.max().reindex(range(len(pairs)), fill_value=0.0).to_numpy())
    return {"jaccard_mean": scores["item_a"][0] - scores["item_b"][0],
            "jaccard_max": scores["item_a"][1] - scores["item_b"][1]}


def run(results, k):
    results = Path(results)
    split = pd.read_csv(results / "split_assignments.csv")
    split = split.sort_values(["user", "_order", "_row"], kind="stable")
    summary = {}
    for phase, allowed in [("validation", ["train"]), ("test", ["train", "validation"])]:
        start = time.perf_counter()
        train = split[split.split.isin(allowed)]
        recent = train.groupby("user", sort=False).tail(k)
        pairs = pd.read_csv(results / f"{phase}_pairs.csv")
        margins = jaccard_margins(train, recent, pairs)
        out = pairs[["user", "target", "item_a", "item_b", "positive_is_a"]].copy()
        for name, margin in margins.items():
            correct = np.where(margin == 0, 0.5, ((margin > 0) == (out.positive_is_a == 1)).astype(float))
            out[f"{name}_margin"] = margin
            out[f"{name}_correct"] = correct
            summary[f"{phase}_{name}_accuracy"] = float(correct.mean())
            summary[f"{phase}_{name}_tie_rate"] = float(np.mean(margin == 0))
        out.to_csv(results / f"jaccard_{phase}_predictions.csv", index=False)
        summary[f"{phase}_seconds"] = round(time.perf_counter() - start, 1)
        print(phase, {k_: v for k_, v in summary.items() if k_.startswith(phase)}, flush=True)
    (results / "jaccard_summary.json").write_text(json.dumps({"recent_k": k, **summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    run(args.results, args.k)
