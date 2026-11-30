"""Next-book experiment. Only the run command opens the user's training CSV."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import importlib.metadata
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

NAMES = {
    "random": "Random reference",
    "popularity": "Popularity",
    "bpr": "BPR",
    "recent": "Recent-history similarity",
    "full_hybrid": "BPR + full-history similarity",
    "hybrid": "BPR + recent-history similarity",
}


@dataclass
class Config:
    seed: int = 2026
    factors: int = 64
    epochs: int = 100
    regularization: float = 0.01
    learning_rate: float = 0.05
    threads: int = 1
    recent_k: int = 5
    alpha_grid: tuple = (0.0, 0.25, 0.5, 1.0, 2.0)
    calibration_pairs: int = 20000
    bootstrap: int = 2000
    ablation: bool = False

    def validate(self):
        for name in ("factors", "epochs", "threads", "recent_k",
                     "calibration_pairs", "bootstrap"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.seed < 0 or self.seed >= 2**31 - 100:
            raise ValueError("seed must be in [0, 2**31 - 100).")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not np.isfinite(self.regularization) or self.regularization < 0:
            raise ValueError("regularization must be finite and nonnegative.")
        if not self.alpha_grid or any(not np.isfinite(x) or x < 0 for x in self.alpha_grid):
            raise ValueError("alpha_grid must contain finite nonnegative weights.")


def write_json(path, value):
    """Atomic replacement prevents a partial JSON file from looking complete."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def log(message):
    print(message, flush=True)


def prepare_data(frame, order="timestamp"):
    """Strict cleaning and per-user last-two holdout; no learned statistics here."""
    required = ["user", "item"] + (["timestamp"] if order == "timestamp" else [])
    if any(c not in frame for c in required):
        raise ValueError(f"Required columns: {required}. Found: {list(frame.columns)}")
    d = frame[required].copy()
    if d.empty:
        raise ValueError("The training CSV is empty.")
    for col in ("user", "item"):
        if d[col].isna().any() or d[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing or empty {col} IDs; inspect the CSV before running.")
        d[col] = d[col].astype(str)
    if d.duplicated(["user", "item"]).any():
        raise ValueError(
            "Repeated user/item pairs found. This experiment assumes unique pairs, "
            "as in Task 5. Resolve the data semantics instead of silently dropping rows."
        )
    d["_row"] = np.arange(len(d), dtype=np.int64)
    if order == "file":
        d["_order"] = d["_row"]
        order_kind = "file order (user explicitly selected)"
    else:
        numeric = pd.to_numeric(d.timestamp, errors="coerce")
        if numeric.notna().all():
            if not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise ValueError("Non-finite timestamp/order values.")
            d["_order"] = numeric
            order_kind = "numeric timestamp/order; units not inferred"
        elif numeric.notna().any():
            raise ValueError("Mixed numeric and nonnumeric timestamps; clean the column first.")
        else:
            dates = pd.to_datetime(d.timestamp, format="mixed", errors="coerce", utc=True)
            if dates.isna().any():
                raise ValueError(
                    "Missing or invalid timestamps. Fix the input, or use --order file "
                    "only if the course guarantees chronological row order."
                )
            d["_order"] = dates.astype("int64")
            order_kind = "parsed datetime, UTC"
    audit = {
        "raw_rows": int(len(d)), "raw_users": int(d.user.nunique()),
        "raw_items": int(d.item.nunique()), "order": order_kind,
        "tied_order_rows": int(d.duplicated(["user", "_order"], keep=False).sum()),
        "tie_breaker": "original CSV row number",
    }
    counts = d.groupby("user", sort=False).size()
    keep = counts[counts >= 3].index
    audit["excluded_short_history_users"] = int((counts < 3).sum())
    d = d[d.user.isin(keep)].sort_values(["user", "_order", "_row"], kind="stable")
    if d.empty:
        raise ValueError("No users have at least three distinct interactions.")
    groups = d.groupby("user", sort=False)
    rank = groups.cumcount()
    size = groups.user.transform("size")
    train = d[rank < size - 2].copy()
    validation = d[rank == size - 2].copy()
    test = d[rank == size - 1].copy()
    audit.update({
        "eligible_rows": int(len(d)), "eligible_users": int(len(validation)),
        "training_rows": int(len(train)), "validation_targets": int(len(validation)),
        "test_targets": int(len(test)),
        "excluded_short_history_rows": int(len(frame) - len(d)),
    })
    return train, validation, test, audit


class Ranker:
    """Training-only mappings, binary interaction matrix, BPR and history profiles."""
    def __init__(self, train, config):
        start = time.perf_counter()
        self.config = config
        self.users = pd.Index(train.user.unique())
        self.items = pd.Index(train.item.unique())
        u = self.users.get_indexer(train.user)
        i = self.items.get_indexer(train.item)
        self.X = csr_matrix(
            (np.ones(len(train), np.float32), (u, i)),
            shape=(len(self.users), len(self.items)),
        )
        self.X.sort_indices()
        self.item_counts = np.asarray(self.X.sum(axis=0)).ravel()
        self.user_counts = np.diff(self.X.indptr)
        recent = train.groupby("user", sort=False).tail(config.recent_k)
        self.R = csr_matrix(
            (np.ones(len(recent), np.float32),
             (self.users.get_indexer(recent.user), self.items.get_indexer(recent.item))),
            shape=self.X.shape,
        )
        self.preparation_seconds = time.perf_counter() - start

    def fit(self):
        from implicit.cpu.bpr import BayesianPersonalizedRanking
        c = self.config
        start = time.perf_counter()
        model = BayesianPersonalizedRanking(
            factors=c.factors, iterations=c.epochs, learning_rate=c.learning_rate,
            regularization=c.regularization, random_state=c.seed,
            num_threads=c.threads, verify_negative_samples=True,
        )
        model.fit(self.X, show_progress=True)
        self.fit_seconds = time.perf_counter() - start
        self.P = np.asarray(model.user_factors)
        self.Q = np.asarray(model.item_factors)
        if not np.isfinite(self.P).all() or not np.isfinite(self.Q).all():
            raise ValueError("BPR produced non-finite factors; decrease the learning rate.")
        # implicit's last dimension represents item bias; exclude it from cosine.
        if self.Q.shape[1] != c.factors + 1:
            raise RuntimeError("Unexpected implicit factor layout. Use the supplied requirements.")
        start = time.perf_counter()
        q = self.Q[:, :c.factors]
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        self.unit_items = q / np.maximum(norm, 1e-12)
        self.recent_profile = (self.R @ self.unit_items) / np.maximum(
            np.asarray(self.R.sum(axis=1)), 1
        )
        self.full_profile = None
        if c.ablation:
            self.full_profile = (self.X @ self.unit_items) / self.user_counts[:, None]
        self.profile_seconds = time.perf_counter() - start
        return self

    def components(self, u, a, b):
        """Candidate-A minus candidate-B margins, before pair-level fallback."""
        start = time.perf_counter()
        safe_u, safe_a, safe_b = np.maximum(u, 0), np.maximum(a, 0), np.maximum(b, 0)
        unknown = (u < 0) | (a < 0) | (b < 0)
        count_a = np.where(a >= 0, self.item_counts[safe_a], 0)
        count_b = np.where(b >= 0, self.item_counts[safe_b], 0)
        scores = {"popularity": np.log1p(count_a) - np.log1p(count_b)}
        times = {"popularity": time.perf_counter() - start}
        start = time.perf_counter()
        scores["bpr"] = np.einsum(
            "ij,ij->i", self.P[safe_u], self.Q[safe_a] - self.Q[safe_b]
        )
        times["bpr"] = time.perf_counter() - start
        start = time.perf_counter()
        difference = self.unit_items[safe_a] - self.unit_items[safe_b]
        scores["recent"] = np.einsum("ij,ij->i", self.recent_profile[safe_u], difference)
        times["recent"] = time.perf_counter() - start
        if self.full_profile is not None:
            start = time.perf_counter()
            scores["full"] = np.einsum("ij,ij->i", self.full_profile[safe_u], difference)
            times["full"] = time.perf_counter() - start
        # Use one common policy for all collaborative comparisons.
        unknown |= np.linalg.norm(self.recent_profile[safe_u], axis=1) < 1e-12
        unknown |= np.linalg.norm(self.unit_items[safe_a], axis=1) < 1e-12
        unknown |= np.linalg.norm(self.unit_items[safe_b], axis=1) < 1e-12
        for value in scores.values():
            if not np.isfinite(value).all():
                raise ValueError("Non-finite prediction scores.")
        return scores, unknown, times

    def calibrate(self):
        """Scale score differences on unlabeled, training-only random examples."""
        rng = np.random.default_rng(self.config.seed + 10)
        n = self.config.calibration_pairs
        u = rng.integers(len(self.users), size=n)
        # Each nonzero is one interaction because input pairs are unique.
        a = rng.choice(self.X.indices, size=n)
        b = rng.choice(self.X.indices, size=n)
        scores, _, _ = self.components(u, a, b)
        self.scales = {
            key: float(np.std(value, dtype=np.float64)) for key, value in scores.items()
            if key != "popularity"
        }
        self.degenerate_scales = [k for k, v in self.scales.items() if v < 1e-8]
        self.scales = {k: (v if v >= 1e-8 else 1.0) for k, v in self.scales.items()}


def make_pairs(model, targets, seed):
    """Popularity-weighted sampling conditional on unread, non-target candidates."""
    rng = np.random.default_rng(seed)
    u = model.users.get_indexer(targets.user)
    p = model.items.get_indexer(targets.item)
    if (u < 0).any():
        raise ValueError("Evaluation user is absent from training.")
    # At least one catalog item must remain after removing history and target.
    possible = len(model.items) - model.user_counts[u] - (p >= 0) > 0
    excluded = targets.loc[~possible, ["user", "item"]].copy()
    q = targets.loc[possible].reset_index(drop=True)
    u, p = u[possible], p[possible]
    if q.empty:
        raise ValueError("No evaluation user has an eligible negative candidate.")
    negative = np.full(len(q), -1, dtype=np.int64)
    pending = np.arange(len(q))
    for _ in range(32):
        if not len(pending):
            break
        draw = rng.choice(model.X.indices, size=len(pending))
        observed = np.asarray(model.X[u[pending], draw]).ravel() > 0
        valid = (~observed) & (draw != p[pending])
        negative[pending[valid]] = draw[valid]
        pending = pending[~valid]
    # Bounded rejection sampling: handle nearly saturated catalogs exactly.
    for row in pending:
        seen = model.X.indices[model.X.indptr[u[row]]:model.X.indptr[u[row] + 1]]
        allowed = np.ones(len(model.items), dtype=bool)
        allowed[seen] = False
        if p[row] >= 0:
            allowed[p[row]] = False
        candidates = np.flatnonzero(allowed)
        weights = model.item_counts[candidates].astype(float)
        negative[row] = rng.choice(candidates, p=weights / weights.sum())
    positive_is_a = rng.integers(0, 2, size=len(q)).astype(bool)
    positives, negatives = q.item.to_numpy(), model.items.to_numpy()[negative]
    result = pd.DataFrame({
        "user": q.user, "target": positives,
        "item_a": np.where(positive_is_a, positives, negatives),
        "item_b": np.where(positive_is_a, negatives, positives),
        "positive_is_a": positive_is_a.astype(int),
        "history_length": model.user_counts[u],
        "target_train_count": np.where(p >= 0, model.item_counts[np.maximum(p, 0)], 0),
        "cold_target": (p < 0).astype(int),
    })
    return result, excluded


def correctness(margin, positive_is_a):
    margin = np.asarray(margin, dtype=float)
    label = np.asarray(positive_is_a, dtype=bool)
    if margin.shape != label.shape or margin.ndim != 1 or not len(margin):
        raise ValueError("Scores and labels must be nonempty, equally sized vectors.")
    if not np.isfinite(margin).all():
        raise ValueError("Cannot evaluate non-finite scores.")
    return np.where(margin == 0, 0.5, (margin > 0) == label).astype(float)


def assemble_margins(scores, fallback, scales, weights, ablation):
    """All model names in this dictionary map directly to main_results.csv."""
    result = {"popularity": scores["popularity"], "bpr": scores["bpr"]}
    result["hybrid"] = scores["bpr"] / scales["bpr"] + weights["recent"] * (
        scores["recent"] / scales["recent"]
    )
    if ablation:
        result["recent"] = scores["recent"]
        result["full_hybrid"] = scores["bpr"] / scales["bpr"] + weights["full"] * (
            scores["full"] / scales["full"]
        )
    return {
        key: (value if key == "popularity" else np.where(fallback, scores["popularity"], value))
        for key, value in result.items()
    }


def select_weights(scores, fallback, scales, labels, config):
    records, selected = [], {}
    for context in (["recent", "full"] if config.ablation else ["recent"]):
        candidates = []
        for alpha in sorted(set(config.alpha_grid)):
            margin = scores["bpr"] / scales["bpr"] + alpha * scores[context] / scales[context]
            margin = np.where(fallback, scores["popularity"], margin)
            accuracy = float(correctness(margin, labels).mean())
            candidates.append((accuracy, -alpha, alpha))
            records.append({"context": context, "alpha": alpha, "validation_accuracy": accuracy})
        selected[context] = max(candidates)[2]  # Lower weight wins exact ties.
    return selected, pd.DataFrame(records)


def evaluate_phase(model, targets, phase, out, config, weights=None):
    pairs, excluded = make_pairs(model, targets, config.seed + (20 if phase == "validation" else 30))
    excluded.to_csv(out / f"{phase}_excluded_no_negative.csv", index=False)
    pairs.to_csv(out / f"{phase}_pairs.csv", index=False)
    start = time.perf_counter()
    u = model.users.get_indexer(pairs.user)
    a, b = model.items.get_indexer(pairs.item_a), model.items.get_indexer(pairs.item_b)
    mapping_seconds = time.perf_counter() - start
    scores, fallback, score_times = model.components(u, a, b)
    if weights is None:
        weights, search = select_weights(scores, fallback, model.scales, pairs.positive_is_a, config)
        search.to_csv(out / "validation_search.csv", index=False)
    start = time.perf_counter()
    margins = assemble_margins(scores, fallback, model.scales, weights, config.ablation)
    assembly_seconds = time.perf_counter() - start
    predictions = pairs.copy()
    predictions["fallback"] = fallback.astype(int)
    rows = {}
    for key, margin in margins.items():
        correct = correctness(margin, pairs.positive_is_a)
        predictions[f"{key}_margin"] = margin
        predictions[f"{key}_correct"] = correct
        seconds = score_times["popularity"]
        if key != "popularity":
            seconds += mapping_seconds + assembly_seconds
            if key != "recent":
                seconds += score_times["bpr"]
            if key in ("recent", "hybrid"):
                seconds += score_times["recent"]
            if key == "full_hybrid":
                seconds += score_times["full"]
        rows[key] = {
            "accuracy": float(correct.mean()), "scoring_seconds": float(seconds),
            "tie_rate": float(np.mean(margin == 0)),
            "fallback_fraction": 0.0 if key == "popularity" else float(fallback.mean()),
        }
    predictions.to_csv(out / f"{phase}_predictions.csv", index=False)
    phase_info = {
        "n_users": int(len(pairs)), "excluded_no_negative": int(len(excluded)),
        "cold_target_fraction": float(pairs.cold_target.mean()),
        "fit_seconds": model.fit_seconds, "preparation_seconds": model.preparation_seconds,
        "profile_seconds": model.profile_seconds, "scales": model.scales,
        "degenerate_scales": model.degenerate_scales, "models": rows,
    }
    return weights, predictions, phase_info


def paired_bootstrap(difference, repetitions, seed):
    """Exact empirical bootstrap of means, aggregated over repeated differences."""
    difference = np.asarray(difference, dtype=float)
    if not len(difference) or not np.isfinite(difference).all():
        raise ValueError("Bootstrap needs finite observations.")
    values, counts = np.unique(difference, return_counts=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(difference), counts / counts.sum(), size=repetitions)
    means = (draws @ values) / len(difference)
    return {
        "delta_pp": float(difference.mean() * 100),
        "ci95_low_pp": float(np.quantile(means, 0.025) * 100),
        "ci95_high_pp": float(np.quantile(means, 0.975) * 100),
        "bootstrap_repetitions": int(repetitions),
    }


def subgroup_results(predictions, keys, cutoffs):
    d = predictions.copy()
    d["history_group"] = pd.cut(
        d.history_length, [0, 5, 20, np.inf], labels=["1-5", "6-20", "21+"]
    )
    lo, hi = cutoffs
    d["popularity_group"] = np.select(
        [d.target_train_count == 0, d.target_train_count <= lo, d.target_train_count <= hi],
        ["unseen", "low", "middle"], default="high",
    )
    records = []
    for axis in ("history_group", "popularity_group"):
        for group, frame in d.groupby(axis, observed=True, sort=True):
            for key in keys:
                records.append({
                    "axis": axis, "group": str(group), "n_users": len(frame),
                    "model_key": key, "accuracy": float(frame[f"{key}_correct"].mean()),
                })
    return pd.DataFrame(records)


def run_experiment(data, out, config, user_col="user", item_col="item",
                   time_col="timestamp", order="timestamp", label="Assignment 2"):
    config.validate()
    # Check the compiled dependency before loading a potentially large CSV.
    from implicit.cpu.bpr import BayesianPersonalizedRanking  # noqa: F401
    data, out = Path(data), Path(out)
    if not data.is_file():
        raise FileNotFoundError(f"Training file not found: {data.resolve()}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty. Use 'report' to view it, or choose a new output directory.")
    columns = [user_col, item_col] + ([time_col] if order == "timestamp" else [])
    if len(set(columns)) != len(columns):
        raise ValueError("User, item, and timestamp column names must be distinct.")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", {"config": asdict(config), "data": str(data.resolve()),
               "order": order, "columns": columns, "label": label})
    log("Reading the supplied training CSV and creating per-user chronological splits...")
    frame = pd.read_csv(data, usecols=columns, keep_default_na=False,
                        dtype={user_col: "string", item_col: "string"})
    rename = {user_col: "user", item_col: "item"}
    if order == "timestamp":
        rename[time_col] = "timestamp"
    frame = frame.rename(columns=rename)
    train, val, test, audit = prepare_data(frame, order)
    del frame
    audit["label"] = label
    write_json(out / "data_audit.json", audit)
    pd.concat([
        part[["user", "item", "_row", "_order"]].assign(split=name)
        for name, part in [("train", train), ("validation", val), ("test", test)]
    ]).sort_values("_row").to_csv(out / "split_assignments.csv", index=False)
    log(f"{len(train):,} training interactions; {len(val):,} eligible users.")
    for name, counts in [
        ("user_history", train.groupby("user").size()),
        ("item_popularity", train.groupby("item").size()),
    ]:
        counts.value_counts().sort_index().rename_axis("count").rename("frequency").to_csv(
            out / f"eda_{name}.csv"
        )
    log("Fitting validation BPR (fit 1 of 2)...")
    model = Ranker(train, config).fit()
    model.calibrate()
    weights, _, val_info = evaluate_phase(model, val, "validation", out, config)
    write_json(out / "selection.json", {"selected_weights": weights, "config": asdict(config),
                                     "validation": val_info})
    log(f"Frozen validation-selected weights: {weights}")
    del model
    gc.collect()
    final_train = pd.concat([train, val]).sort_values(["user", "_order", "_row"], kind="stable")
    del train
    log("Refitting on training + validation (fit 2 of 2); evaluating test once...")
    model = Ranker(final_train, config).fit()
    model.calibrate()
    _, predictions, test_info = evaluate_phase(model, test, "test", out, config, weights)
    cutoffs = [float(x) for x in np.quantile(model.item_counts, [1/3, 2/3])]
    keys = [k for k in NAMES if k in test_info["models"]]
    rows = [{
        "model_key": "random", "model": NAMES["random"],
        "validation_accuracy": 0.5, "test_accuracy": 0.5,
        "final_fit_seconds": 0.0, "test_scoring_seconds": 0.0,
        "fit_note": "Analytical expectation, not sampled predictions",
        "test_tie_rate": None, "test_fallback_fraction": None,
    }]
    for key in keys:
        result = test_info["models"][key]
        rows.append({
            "model_key": key, "model": NAMES[key],
            "validation_accuracy": val_info["models"][key]["accuracy"],
            "test_accuracy": result["accuracy"],
            "final_fit_seconds": model.preparation_seconds if key == "popularity" else model.fit_seconds,
            "test_scoring_seconds": result["scoring_seconds"],
            "fit_note": ("Shared count/matrix preparation" if key == "popularity" else
                         "BPR fit" if key == "bpr" else "Shared BPR fit; no additional training"),
            "test_tie_rate": result["tie_rate"], "test_fallback_fraction": result["fallback_fraction"],
        })
    main = pd.DataFrame(rows)
    main.to_csv(out / "main_results.csv", index=False)
    subgroup_results(predictions, keys, cutoffs).to_csv(out / "subgroup_results.csv", index=False)
    comparisons = {}
    for other in ["bpr"] + (["full_hybrid"] if config.ablation else []):
        comparisons[f"hybrid_minus_{other}"] = paired_bootstrap(
            predictions.hybrid_correct - predictions[f"{other}_correct"],
            config.bootstrap, config.seed + 40,
        )
    versions = {"python": sys.version, "platform": platform.platform()}
    for package in ("numpy", "pandas", "scipy", "implicit", "matplotlib"):
        versions[package] = importlib.metadata.version(package)
    metrics = {
        "status": "complete", "label": label, "config": asdict(config),
        "selected_weights": weights, "audit": audit, "validation": val_info,
        "test": test_info, "comparisons": comparisons,
        "popularity_group_cutoffs": cutoffs, "versions": versions,
        "timing_note": "Scoring times sum shared component measurements; not isolated end-to-end benchmarks.",
        "protocol_note": "Per-user last-two holdout; unread popularity-weighted negatives; not a global-time split.",
    }
    write_json(out / "metrics.json", metrics)
    log(main[["model", "validation_accuracy", "test_accuracy"]].to_string(index=False))
    log(f"Completed. Results: {out.resolve() / 'main_results.csv'}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Train and evaluate locally, then produce the report.")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--output", type=Path, default=Path("results"))
    run.add_argument("--user-col", default="user")
    run.add_argument("--item-col", default="item")
    run.add_argument("--time-col", default="timestamp")
    run.add_argument("--order", choices=["timestamp", "file"], default="timestamp")
    run.add_argument("--label", default="Assignment 2")
    for name in ("seed", "factors", "epochs", "threads", "recent_k", "calibration_pairs", "bootstrap"):
        run.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Config(), name))
    for name in ("regularization", "learning_rate"):
        run.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(Config(), name))
    run.add_argument("--alpha-grid", type=float, nargs="+", default=list(Config().alpha_grid))
    run.add_argument("--ablation", action="store_true", help="Add recent-only and full-history comparisons; no extra BPR fits.")
    report = sub.add_parser("report", help="Regenerate tables/plots from saved results. Never trains.")
    report.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.command == "run":
        config = Config(**{name: getattr(args, name) for name in Config.__dataclass_fields__})
        try:
            run_experiment(args.data, args.output, config, args.user_col, args.item_col,
                           args.time_col, args.order, args.label)
        except (ValueError, FileNotFoundError, ImportError) as exc:
            parser.exit(2, f"Error: {exc}\n")
    from reporting import create_report
    create_report(args.output)


if __name__ == "__main__":
    main()
