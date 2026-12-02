"""EDA of the eight Goodreads genre subsets (Wan and McAuley, 2018).

Step 1 (parse): stream each goodreads_interactions_<genre>.json.gz into a compact
Parquet file (about 19 bytes per interaction) so that later steps fit in memory.
Step 2 (summarize): compute every table and figure that genre_eda.ipynb displays and
save them to the output folder. The notebook only reads these saved files.

    python genre_eda.py parse --data genre
    python genre_eda.py summarize --data genre --output results_genre_eda

Download the .json.gz files first with download.ipynb (interactions and books files
for each genre; the review files are not needed).
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = ["children", "comics_graphic", "fantasy_paranormal", "history_biography",
          "mystery_thriller_crime", "poetry", "romance", "young_adult"]
LABELS = {"children": "Children", "comics_graphic": "Comics & graphic",
          "fantasy_paranormal": "Fantasy & paranormal", "history_biography": "History & biography",
          "mystery_thriller_crime": "Mystery, thriller & crime", "poetry": "Poetry",
          "romance": "Romance", "young_adult": "Young adult"}
MONTHS = {m: i + 1 for i, m in enumerate(
    "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
MISSING = np.iinfo(np.int64).min
CHUNK = 2_000_000


# --------------------------------------------------------------------------- parsing

def parse_dates(values):
    """Vectorized parse of 'Mon Aug 21 12:11:00 -0700 2017' to Unix seconds (UTC).

    Empty or malformed strings become MISSING. Every Goodreads date in these files
    uses this fixed-width 30-character layout."""
    arr = np.array(values, dtype="S30")
    raw = arr.view(np.uint8).reshape(len(arr), 30).astype(np.int64)
    ok = (arr != b"") & (raw[:, 3] == ord(" ")) & (raw[:, 19] == ord(" ")) & (raw[:, 25] == ord(" "))

    def num(a, b):
        out = np.zeros(len(arr), dtype=np.int64)
        for c in range(a, b):
            out = out * 10 + (raw[:, c] - 48)
        return out

    key = raw[:, 4] * 65536 + raw[:, 5] * 256 + raw[:, 6]
    month = np.zeros(len(arr), dtype=np.int64)
    for name, number in MONTHS.items():
        a, b, c = name.encode()
        month[key == a * 65536 + b * 256 + c] = number
    year, day = num(26, 30), num(8, 10)
    hh, mm, ss = num(11, 13), num(14, 16), num(17, 19)
    sign = np.where(raw[:, 20] == ord("-"), -1, 1)
    offset = sign * (num(21, 23) * 3600 + num(23, 25) * 60)
    ok &= (month > 0) & (day >= 1) & (day <= 31) & (year > 0)
    # days from civil (Howard Hinnant's algorithm), vectorized
    y = year - (month <= 2)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    mp = (month + 9) % 12
    doy = (153 * mp + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    days = era * 146097 + doe - 719468
    seconds = days * 86400 + hh * 3600 + mm * 60 + ss - offset
    return np.where(ok, seconds, MISSING)


def parse_genre(path, out_dir):
    """Stream one interactions file into Parquet; returns a small parsing audit."""
    import orjson
    import pyarrow as pa
    import pyarrow.parquet as pq
    genre = path.name.removeprefix("goodreads_interactions_").removesuffix(".json.gz")
    target = out_dir / f"{genre}.parquet"
    temp = target.with_suffix(".tmp")
    start = time.time()
    writer, user_index, last_user, changes, rows, bad = None, {}, None, 0, 0, 0
    users_seen = []

    def flush(buf):
        nonlocal writer
        table = pa.table({
            "user": pa.array(np.array(buf["user"], dtype=np.int32)),
            "book": pa.array(np.array(buf["book"], dtype=np.int32)),
            "is_read": pa.array(np.array(buf["is_read"], dtype=np.bool_)),
            "rating": pa.array(np.array(buf["rating"], dtype=np.int8)),
            "reviewed": pa.array(np.array(buf["reviewed"], dtype=np.bool_)),
            "date_added": pa.array(parse_dates(buf["date_added"])),
            "read_at": pa.array(parse_dates(buf["read_at"])),
        })
        if writer is None:
            writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
        writer.write_table(table)

    def empty():
        return {k: [] for k in ["user", "book", "is_read", "rating", "reviewed",
                                "date_added", "read_at"]}

    buf = empty()
    with gzip.open(path, "rb") as f:
        for line in f:
            try:
                r = orjson.loads(line)
                u = r["user_id"]
                b = int(r["book_id"])
            except Exception:
                bad += 1
                continue
            if u != last_user:
                changes += 1
                last_user = u
            idx = user_index.get(u)
            if idx is None:
                idx = user_index[u] = len(user_index)
                users_seen.append(u)
            buf["user"].append(idx)
            buf["book"].append(b)
            buf["is_read"].append(bool(r["is_read"]))
            buf["rating"].append(int(r["rating"]))
            buf["reviewed"].append(bool(r["review_text_incomplete"]))
            buf["date_added"].append(r["date_added"].encode()[:30])
            buf["read_at"].append(r["read_at"].encode()[:30])
            rows += 1
            if len(buf["user"]) >= CHUNK:
                flush(buf)
                buf = empty()
    if buf["user"]:
        flush(buf)
    writer.close()
    temp.replace(target)
    # Cross-genre user overlap needs a shared ID; keep each genre's user list.
    pd.Series(users_seen, name="user_id").to_frame().to_parquet(out_dir / f"{genre}_users.parquet")
    audit = {"genre": genre, "rows": rows, "unparseable_lines": bad, "users": len(user_index),
             "user_blocks": changes, "seconds": round(time.time() - start, 1)}
    (out_dir / f"{genre}_audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def _number(value, kind=float):
    try:
        return kind(value)
    except (TypeError, ValueError):
        return np.nan


def parse_books(path, out_dir):
    """Keep the book metadata fields the EDA uses (one row per book)."""
    import orjson
    genre = path.name.removeprefix("goodreads_books_").removesuffix(".json.gz")
    rows = []
    with gzip.open(path, "rb") as f:
        for line in f:
            r = orjson.loads(line)
            authors = r.get("authors") or []
            series = r.get("series") or []
            rows.append((
                int(r["book_id"]), r.get("title", ""),
                int(authors[0]["author_id"]) if authors else -1,
                int(series[0]) if series else -1,
                _number(r.get("publication_year")), _number(r.get("num_pages")),
                _number(r.get("average_rating")), _number(r.get("ratings_count")),
                r.get("language_code", ""), r.get("is_ebook") == "true",
            ))
    books = pd.DataFrame(rows, columns=["book", "title", "author", "series", "publication_year",
                                        "num_pages", "average_rating", "ratings_count",
                                        "language_code", "is_ebook"])
    books.to_parquet(out_dir / f"{genre}_books.parquet")
    return {"genre": genre, "books": len(books)}


def parse_all(data, workers):
    data = Path(data)
    out_dir = data / "parsed"
    out_dir.mkdir(exist_ok=True)
    jobs = []
    for g in GENRES:
        for kind, func, done in [("interactions", parse_genre, f"{g}.parquet"),
                                 ("books", parse_books, f"{g}_books.parquet")]:
            if not (out_dir / done).exists():
                jobs.append((func, data / f"goodreads_{kind}_{g}.json.gz"))
    missing = [p.name for _, p in jobs if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Download these first: {missing}")
    # Largest files first so the slowest ones start immediately.
    jobs.sort(key=lambda j: -j[1].stat().st_size)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(func, path, out_dir) for func, path in jobs]
        for future in futures:
            print(future.result(), flush=True)


# --------------------------------------------------------------------------- summaries

LAGS = np.arange(1, 31)
YEARS = np.arange(2006, 2018)
GAP_EDGES = np.array([0, 1, 60, 3600, 86400, 7 * 86400, 30 * 86400, 365 * 86400, np.inf])
GAP_LABELS = ["same second", "< 1 minute", "1 min - 1 hour", "1 hour - 1 day", "1 day - 1 week",
              "1 week - 1 month", "1 month - 1 year", "> 1 year"]


def _user_batches(path, columns, batch_size=4_000_000):
    """Yield DataFrames that each contain complete users (users are contiguous in the file)."""
    import pyarrow.parquet as pq
    carry = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        frame = batch.to_pandas()
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
        last = frame.user.iloc[-1]
        carry = frame[frame.user == last]
        frame = frame[frame.user != last]
        if len(frame):
            yield frame
    if carry is not None and len(carry):
        yield carry


def _lookup(keys, values, query):
    """values[keys == query] for each query, or -1 when the book has no metadata."""
    pos = np.searchsorted(keys, query)
    pos = np.clip(pos, 0, len(keys) - 1)
    return np.where(keys[pos] == query, values[pos], -1)


def _gini(counts):
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def summarize_genre(genre, parsed):
    books = pd.read_parquet(parsed / f"{genre}_books.parquet").sort_values("book")
    bkeys = books.book.to_numpy()
    author_of = books.author.to_numpy()
    acc = {
        "rows": 0, "read": 0, "rated": 0, "reviewed": 0, "read_with_date": 0,
        "missing_date": 0, "outside_2006_2017": 0,
        "ratings": np.zeros(6, np.int64), "years": np.zeros(len(YEARS), np.int64),
        "gaps": np.zeros(len(GAP_LABELS), np.int64),
        "same_author": np.zeros(len(LAGS)), "author_pairs": np.zeros(len(LAGS)),
        "same_author_sep": np.zeros(len(LAGS)), "author_pairs_sep": np.zeros(len(LAGS)),
        "lag1": np.zeros(4), "within": np.zeros(2), "within_heavy": np.zeros(2),
    }
    user_counts, book_parts, author_parts = [], [], []
    year_edges = np.array([pd.Timestamp(f"{y}-01-01").timestamp() for y in
                           list(YEARS) + [YEARS[-1] + 1]])
    for d in _user_batches(parsed / f"{genre}.parquet",
                           ["user", "book", "is_read", "rating", "reviewed", "date_added", "read_at"]):
        t = d.date_added.to_numpy()
        valid_t = t != MISSING
        acc["rows"] += len(d)
        acc["read"] += int(d.is_read.sum())
        acc["rated"] += int((d.rating > 0).sum())
        acc["reviewed"] += int(d.reviewed.sum())
        acc["read_with_date"] += int((d.is_read & (d.read_at != MISSING)).sum())
        acc["missing_date"] += int((~valid_t).sum())
        acc["outside_2006_2017"] += int((valid_t & ((t < year_edges[0]) | (t >= year_edges[-1]))).sum())
        acc["ratings"] += np.bincount(d.rating.clip(0, 5), minlength=6)[:6]
        acc["years"] += np.histogram(t[valid_t], bins=year_edges)[0]
        user_counts.append(d.groupby("user", sort=False).size().to_numpy())
        b, c = np.unique(d.book.to_numpy(), return_counts=True)
        book_parts.append(pd.Series(c, index=b))

        # Order each user's shelf by date added; ties keep file order.
        order = np.lexsort((np.arange(len(d)), t, d.user.to_numpy()))
        u = d.user.to_numpy()[order]
        t = t[order]
        bk = d.book.to_numpy()[order]
        a = _lookup(bkeys, author_of, bk)
        author_parts.append(pd.Series(a[a >= 0]).value_counts())

        same_user = u[1:] == u[:-1]
        both = same_user & (t[1:] != MISSING) & (t[:-1] != MISSING)
        gap = (t[1:] - t[:-1])[both]
        acc["gaps"] += np.histogram(gap, bins=GAP_EDGES)[0]

        # Lag-1 pairs over all users (the headline number).
        ok = same_user & (a[1:] >= 0) & (a[:-1] >= 0)
        hit = ok & (a[1:] == a[:-1])
        sep = ok & (t[1:] != MISSING) & (t[:-1] != MISSING) & (np.abs(t[1:] - t[:-1]) >= 86400)
        acc["lag1"] += [ok.sum(), hit.sum(), sep.sum(), (sep & hit).sum()]

        # The lag curve uses only users with more than max(LAGS) entries, so every lag is
        # measured on the same users. Otherwise long lags would come only from heavy,
        # broad readers, and the curve would fall for that reason alone.
        _, first, n = np.unique(u, return_index=True, return_counts=True)
        n_row = np.repeat(n, n)  # u is sorted, so this lines up with the rows
        heavy = n_row > LAGS.max()
        for i, lag in enumerate(LAGS):
            if lag >= len(u):
                break
            pair = (u[lag:] == u[:-lag]) & heavy[lag:]
            ok_a = pair & (a[lag:] >= 0) & (a[:-lag] >= 0)
            hit = ok_a & (a[lag:] == a[:-lag])
            acc["author_pairs"][i] += ok_a.sum()
            acc["same_author"][i] += hit.sum()
            sep = ok_a & (t[lag:] != MISSING) & (t[:-lag] != MISSING) & (np.abs(t[lag:] - t[:-lag]) >= 86400)
            acc["author_pairs_sep"][i] += sep.sum()
            acc["same_author_sep"][i] += (sep & hit).sum()

        # Baseline: replace each lag-1 pair by two different books drawn at random from
        # the same user's shelf. Users are weighted by their number of lag-1 pairs (n - 1),
        # exactly as in the lag-1 estimate, so the two numbers are comparable.
        known = a >= 0
        ua = pd.DataFrame({"u": u[known], "a": a[known], "heavy": heavy[known]})
        per_author = ua.groupby(["u", "a"], sort=False).size()
        same = (per_author * (per_author - 1)).groupby(level="u").sum()
        n_u = ua.groupby("u", sort=False).size().loc[same.index]
        is_heavy = ua.groupby("u", sort=False).heavy.first().loc[same.index]
        for key, keep in [("within", n_u >= 2), ("within_heavy", is_heavy & (n_u >= 2))]:
            acc[key] += [float((same[keep] / n_u[keep]).sum()),  # sum of (n-1) * P_u
                         float((n_u[keep] - 1).sum())]

    users = np.concatenate(user_counts)
    book_counts = pd.concat(book_parts).groupby(level=0).sum()
    author_counts = pd.concat(author_parts).groupby(level=0).sum()
    share = author_counts / author_counts.sum()
    top1 = max(1, int(round(0.01 * len(book_counts))))
    sorted_books = np.sort(book_counts.to_numpy())[::-1]
    overview = {
        "genre": genre, "label": LABELS[genre],
        "interactions": acc["rows"], "users": len(users), "books": len(book_counts),
        "books_in_metadata": len(books),
        "density": acc["rows"] / (len(users) * len(book_counts)),
        "read_share": acc["read"] / acc["rows"], "rated_share": acc["rated"] / acc["rows"],
        "reviewed_share": acc["reviewed"] / acc["rows"],
        "read_with_date_share": acc["read_with_date"] / max(acc["read"], 1),
        "mean_rating_when_rated": float((np.arange(1, 6) * acc["ratings"][1:]).sum() / acc["ratings"][1:].sum()),
        "median_user_interactions": float(np.median(users)),
        "mean_user_interactions": float(users.mean()),
        "users_with_3plus": float((users >= 3).mean()),
        "median_book_interactions": float(np.median(book_counts)),
        "books_with_1_interaction": float((book_counts == 1).mean()),
        "top1pct_books_share": float(sorted_books[:top1].sum() / sorted_books.sum()),
        "gini_books": _gini(book_counts), "gini_users": _gini(users),
        "missing_date_share": acc["missing_date"] / acc["rows"],
        "outside_2006_2017_share": acc["outside_2006_2017"] / acc["rows"],
        "p_same_author_lag1": acc["lag1"][1] / acc["lag1"][0],
        "p_same_author_lag1_1day_apart": acc["lag1"][3] / acc["lag1"][2],
        "p_same_author_within_user": acc["within"][0] / acc["within"][1],
        "p_same_author_within_user_heavy": acc["within_heavy"][0] / max(acc["within_heavy"][1], 1),
        "heavy_users": int((users > LAGS.max()).sum()),
        "p_same_author_global": float((share ** 2).sum()),
    }
    ratings = pd.DataFrame({"genre": genre, "rating": np.arange(6), "count": acc["ratings"]})
    years = pd.DataFrame({"genre": genre, "year": YEARS, "count": acc["years"]})
    gaps = pd.DataFrame({"genre": genre, "gap": GAP_LABELS, "count": acc["gaps"]})
    lags = pd.DataFrame({
        "genre": genre, "lag": LAGS,
        "p_same_author": acc["same_author"] / np.maximum(acc["author_pairs"], 1),
        "p_same_author_1day_apart": acc["same_author_sep"] / np.maximum(acc["author_pairs_sep"], 1),
        "author_pairs": acc["author_pairs"]})
    dist = pd.concat([
        pd.Series(users).value_counts().sort_index().rename_axis("count").rename("frequency")
        .reset_index().assign(kind="user activity"),
        book_counts.value_counts().sort_index().rename_axis("count").rename("frequency")
        .reset_index().assign(kind="book popularity"),
    ]).assign(genre=genre)
    top = (book_counts.sort_values(ascending=False).head(10).rename("interactions")
           .rename_axis("book").reset_index()
           .merge(books[["book", "title", "publication_year", "average_rating"]], how="left")
           .assign(genre=genre, rank=np.arange(1, 11)))
    meta = books.assign(genre=genre)
    meta_summary = {
        "genre": genre,
        "median_publication_year": float(meta.publication_year[meta.publication_year.between(1000, 2018)].median()),
        "median_pages": float(meta.num_pages[meta.num_pages.between(1, 5000)].median()),
        "mean_average_rating": float(meta.average_rating[meta.ratings_count > 0].mean()),
        "share_in_series": float((meta.series >= 0).mean()),
        "share_english": float(meta.language_code.isin(["eng", "en-US", "en-GB", "en-CA"]).mean()),
        "share_language_known": float((meta.language_code != "").mean()),
        "share_ebook": float(meta.is_ebook.mean()),
    }
    return overview, meta_summary, ratings, years, gaps, lags, dist, top, book_counts.index.to_numpy()


def summarize(data, output):
    data, out = Path(data), Path(output)
    parsed = data / "parsed"
    out.mkdir(parents=True, exist_ok=True)
    parts = {k: [] for k in ["overview", "metadata", "ratings", "years", "gaps", "lags",
                             "distributions", "top_books"]}
    book_sets, user_sets = {}, {}
    for genre in GENRES:
        start = time.time()
        result = summarize_genre(genre, parsed)
        for key, value in zip(parts, result[:8]):
            parts[key].append(value)
        book_sets[genre] = result[8]
        ids = pd.read_parquet(parsed / f"{genre}_users.parquet").user_id
        user_sets[genre] = np.unique(ids.str[:16].map(lambda x: int(x, 16)).to_numpy(np.uint64))
        print(f"{genre}: {time.time() - start:.0f} s", flush=True)
    pd.DataFrame(parts["overview"]).to_csv(out / "overview.csv", index=False)
    pd.DataFrame(parts["metadata"]).to_csv(out / "book_metadata.csv", index=False)
    for key in ["ratings", "years", "gaps", "lags", "distributions", "top_books"]:
        pd.concat(parts[key]).to_csv(out / f"{key}.csv", index=False)
    # Cross-genre overlap of users and of books (Jaccard index).
    rows = []
    for kind, sets in [("users", user_sets), ("books", book_sets)]:
        for g1 in GENRES:
            for g2 in GENRES:
                inter = len(np.intersect1d(sets[g1], sets[g2], assume_unique=True))
                rows.append({"kind": kind, "genre_a": g1, "genre_b": g2, "intersection": inter,
                             "jaccard": inter / (len(sets[g1]) + len(sets[g2]) - inter),
                             "share_of_a": inter / len(sets[g1])})
    pd.DataFrame(rows).to_csv(out / "overlap.csv", index=False)
    multi = []
    for kind, sets in [("users", user_sets), ("books", book_sets)]:
        allids = np.concatenate([np.asarray(v, dtype=np.uint64) for v in sets.values()])
        _, n_genres = np.unique(allids, return_counts=True)
        counts = np.bincount(n_genres, minlength=9)[1:]
        multi += [{"kind": kind, "genres": i + 1, "count": int(c)} for i, c in enumerate(counts)]
    pd.DataFrame(multi).to_csv(out / "genres_per_entity.csv", index=False)
    audits = [json.loads((parsed / f"{g}_audit.json").read_text()) for g in GENRES]
    pd.DataFrame(audits).to_csv(out / "parse_audit.csv", index=False)
    print("Saved EDA tables to", out.resolve())


# --------------------------------------------------------------------------- pooled dataset

def build_pool(data, out_dir, n_users, seed):
    # pool all 8 genres for a random sample of users, keeping each user's full cross-genre history
    # (a user-book pair that shows up in several genre files is only kept once)
    import pyarrow.parquet as pq
    parsed, out_dir = Path(data) / "parsed", Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    user_lists = {g: pd.read_parquet(parsed / f"{g}_users.parquet").user_id.to_numpy() for g in GENRES}  # every user id in each genre
    everyone = np.unique(np.concatenate(list(user_lists.values())))  # union across genres
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(everyone, size=min(n_users, len(everyone)), replace=False))  # uniform sample of users (fixed seed)
    parts = []
    for g in GENRES:
        ids = user_lists[g]
        pos = np.searchsorted(sample, ids)
        pos = np.clip(pos, 0, len(sample) - 1)
        global_index = np.where(sample[pos] == ids, pos, -1)  # genre-local user -> sample index (-1 = not sampled)
        for batch in pq.ParquetFile(parsed / f"{g}.parquet").iter_batches(
                batch_size=4_000_000, columns=["user", "book", "is_read", "rating", "date_added"]):
            d = batch.to_pandas()
            u = global_index[d.user.to_numpy()]
            keep = u >= 0  # only rows from sampled users
            if keep.any():
                parts.append(pd.DataFrame({
                    "u": u[keep].astype(np.int32), "book": d.book.to_numpy()[keep],
                    "is_read": d.is_read.to_numpy()[keep], "rating": d.rating.to_numpy()[keep],
                    "timestamp": d.date_added.to_numpy()[keep]}))
        print(f"pool: {g} done", flush=True)
    d = pd.concat(parts, ignore_index=True)
    del parts
    raw_rows = len(d)
    d = d[d.timestamp != MISSING]  # need a date to order the books
    d = d.sort_values(["u", "book", "timestamp"], kind="stable")
    dup = d.duplicated(["u", "book"])  # same shelf entry from another genre file
    conflicting = int((d[dup].timestamp.to_numpy() != d.timestamp.shift()[dup].to_numpy()).sum())  # sanity check: duplicates should have identical dates
    d = d[~dup].sort_values(["u", "timestamp", "book"], kind="stable")  # drop dupes, then put each user's books in time order
    # book genres = whichever genre files list the book
    books = pd.DataFrame({"book": np.unique(d.book.to_numpy())})
    meta = []
    for g in GENRES:
        b = pd.read_parquet(parsed / f"{g}_books.parquet", columns=["book", "title", "author"])
        books[g] = books.book.isin(b.book).astype(np.int8)
        meta.append(b)
    meta = pd.concat(meta).drop_duplicates("book")
    books = books.merge(meta, on="book", how="left")
    books["item"] = "b" + books.book.astype(str)
    books.to_csv(out_dir / "pooled_books.csv", index=False)
    pooled = pd.DataFrame({"user": pd.Series(sample).str[:16].to_numpy()[d.u.to_numpy()],  # the csv assignment2.py reads (user, item, timestamp)
                           "item": "b" + d.book.astype(str).to_numpy(),
                           "timestamp": d.timestamp.to_numpy(),
                           "is_read": d.is_read.astype(np.int8).to_numpy(),
                           "rating": d.rating.to_numpy()})
    pooled.to_csv(out_dir / "goodreads_pooled.csv", index=False)
    audit = {"sampled_users": int(len(sample)), "users_in_all_genre_files": int(len(everyone)),
             "seed": seed, "rows_before_dedup": int(raw_rows), "rows": int(len(pooled)),
             "duplicate_rows_removed": int(dup.sum()),
             "duplicates_with_different_dates": conflicting,
             "users_with_rows": int(pooled.user.nunique()), "books": int(len(books)),
             "books_in_2plus_genres": int((books[GENRES].sum(axis=1) >= 2).sum())}
    (out_dir / "pooled_audit.json").write_text(json.dumps(audit, indent=2))
    print(audit, flush=True)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--data", default="genre")
    p.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("summarize")
    s.add_argument("--data", default="genre")
    s.add_argument("--output", default="results_genre_eda")
    pl = sub.add_parser("pool")
    pl.add_argument("--data", default="genre")
    pl.add_argument("--output", default="data")
    pl.add_argument("--users", type=int, default=100_000)
    pl.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.command == "parse":
        parse_all(args.data, args.workers)
    elif args.command == "pool":
        build_pool(args.data, args.output, args.users, args.seed)
    else:
        summarize(args.data, args.output)
