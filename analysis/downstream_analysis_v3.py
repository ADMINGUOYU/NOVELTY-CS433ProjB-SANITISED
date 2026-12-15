import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

PUB_PATH = "paper_cleaned_embeddings.npz"
SUB_PATH = "submission_embeddings.npz"
SUBS_PATH = "subs.csv"
REV_SCORES_PATH = "rev_scoresheet.csv"
CIT_PATHS = {"field": "paper_citations_field.csv",
             "all": "paper_citations_all.csv"}
OUT_PATH = "novelty_scores_v3.csv"
SINGLE_PATH = "results_v3_single.csv"
JOINT_PATH = "results_v3_joint.csv"

MIN_PRIOR_PUBS = 50
BATCH = 128
SEED = 433
TOP_KS = [1, 3, 5, 10, 15, 20, 30, 50, 100, 200, 1000]  # step 1
TOP_SHARES = [0.001, 0.01, 0.05]  # step 2
FIXED_POOL, FIXED_DRAWS = 3000, 3  # step 2
K_TIME = 10  # steps 3-5
DECAYS = {"none": None, "lin10": ("linear", 10), "lin20": ("linear", 20),
          "exp2": ("exp", 2), "exp5": ("exp", 5), "exp10": ("exp", 10), "exp20": ("exp", 20),
          "biexp2_20": ("biexp", (2, 20)),
          "win5": ("window", 5), "win10": ("window", 10)}
WINDOW_YEARS = [3, 5, 10, 15]  # step 3
FAME_SPEED_DECAY, FAME_SPEED_FACTOR = "exp5", 3.0
EVERGREEN = ["exp5", "exp10"]
FAME_TOP_SHARE = 0.10  # step 4
FAME_SHARE_SWEEP = [0.01, 0.05, 0.25]
FAME_MIN_AGE = 3
SPLIT_YEARS = [3, 5]  # step 5
CV_FOLDS = 5
RUN_STEP_7 = True  # False = skip step 7
RUN_STEP_8 = True  # False = skip step 8
SUB_WINDOWS = [1, 2, 3]
SUB_MIN_POOL = 50
DUP_SIM = 0.95
SUB_BATCH = 64
RIDGE_STRENGTHS = [0.01, 0.1, 1.0, 10.0, 100.0]
FORWARD_MIN_YEARS = 3
BENCHMARK_PATH = "results_v3_benchmark.csv"
RESIDUAL_MEASURES = ["top10_mean", "win5y_top10_mean", "recent5y_sim", "sub2y_top10_mean"]

V2_COLS = [f"{m}_{a}" for m in ["pearson", "cosine"] for a in ["max", "top50_mean", "all_mean"]]
JOINT_MODELS = {
    "closest 10": ["top10_mean"],
    "closest 10 + all papers": ["top10_mean", "all_mean"],
    "recent + older, 3-year split": ["recent3y_sim", "older3y_sim"],
    "recent + older, 5-year split": ["recent5y_sim", "older5y_sim"],
    "closest 10 + their age": ["top10_mean", "nn_age_top10"],
    "closest 10 + their age + interaction": ["top10_mean", "nn_age_top10", "top10_x_age"],
    "closest 10 + their fame (field)": ["top10_mean", "nn_famous_share_field"],
    "closest 10 + their fame (all)": ["top10_mean", "nn_famous_share_all"],
    "all together": ["top10_mean", "all_mean", "recent5y_sim", "older5y_sim", "nn_age_top10", "top10_x_age"],
    "closest 10 published + closest 10 submitted": ["top10_mean", "sub2y_top10_mean"],
    "all together + closest 10 submitted": ["top10_mean", "all_mean", "recent5y_sim", "older5y_sim", "nn_age_top10", "top10_x_age",
                                            "sub2y_top10_mean"],
}


def _normalize(mat, inplace=False, chunk=4096):
    norms = np.concatenate([np.linalg.norm(mat[i:i + chunk], axis=1, keepdims=True) for i in range(0, max(len(mat), 1), chunk)])
    if not inplace:
        return np.divide(mat, norms, out=np.full_like(mat, np.nan), where=norms > 0)
    np.divide(mat, norms, out=mat, where=norms > 0)
    mat[~(norms[:, 0] > 0)] = np.nan
    return mat


def _top_means(S, valid, ks=(), shares=()):
    rows = np.arange(S.shape[0])
    n_valid = valid.sum(axis=1)
    largest_k = max([1, *ks, *[int(np.ceil(p * n_valid.max())) for p in shares]])
    width = min(S.shape[1], largest_k)
    masked = np.where(valid, S, -np.inf)
    top = masked if width == S.shape[1] else -np.partition(-masked, width - 1, axis=1)[:, :width]
    top = -np.sort(-top, axis=1)
    csum = np.cumsum(np.where(np.isfinite(top), top, 0.0), axis=1, dtype=np.float64)

    def mean_of_top(k_per_row):
        k_eff = np.minimum(np.minimum(k_per_row, n_valid), width)
        out = np.full(S.shape[0], np.nan)
        ok = k_eff > 0
        out[ok] = csum[rows[ok], k_eff[ok] - 1] / k_eff[ok]
        return out

    fixed = {k: mean_of_top(np.full(S.shape[0], k)) for k in ks}
    by_share = {p: mean_of_top(np.maximum(1, np.ceil(p * n_valid).astype(int))) for p in shares}
    return fixed, by_share, n_valid


def _all_mean(S, valid):
    n_valid = valid.sum(axis=1)
    total = np.where(valid, S, 0.0).sum(axis=1, dtype=np.float64)
    return np.divide(total, n_valid, out=np.full(S.shape[0], np.nan), where=n_valid > 0)


def _decay(ages, spec):
    if spec is None:
        return np.ones_like(ages)
    kind, years = spec
    if kind == "linear":
        return np.clip(1.0 - ages / years, 0.01, 1.0)
    if kind == "window":
        return np.where(ages <= years, 1.0, 0.01)
    if kind == "biexp":
        return 0.5 * 0.5 ** (ages / years[0]) + 0.5 * 0.5 ** (ages / years[1])
    return 0.5 ** (ages / years)


def score_year(Q, q_dates, X_cos, X_pearson, pub_dates, n_jan1, rng, famous):
    Q_cos = _normalize(Q)
    Q_pearson = _normalize(Q - Q.mean(axis=1, keepdims=True))
    draws = [np.sort(rng.choice(n_jan1, min(FIXED_POOL, n_jan1), replace=False)) for _ in range(FIXED_DRAWS)]
    out = []
    for start in range(0, len(Q), BATCH):
        sl = slice(start, start + BATCH)
        S = Q_cos[sl] @ X_cos.T
        finite = ~np.isnan(S)
        res = {}

        jan1 = finite[:, :n_jan1]
        fixed, _, _ = _top_means(S[:, :n_jan1], jan1, ks=[1, 50])
        res["cosine_max"], res["cosine_top50_mean"] = fixed[1], fixed[50]
        res["cosine_all_mean"] = _all_mean(S[:, :n_jan1], jan1)
        P = Q_pearson[sl] @ X_pearson[:n_jan1].T
        p_ok = ~np.isnan(P)
        fixed, _, _ = _top_means(P, p_ok, ks=[1, 50])
        res["pearson_max"], res["pearson_top50_mean"] = fixed[1], fixed[50]
        res["pearson_all_mean"] = _all_mean(P, p_ok)
        del P

        dates_q = q_dates[sl][:, None]
        earlier = finite & (pub_dates[None, :] < dates_q)
        fixed, by_share, n_prior = _top_means(S, earlier, ks=TOP_KS, shares=TOP_SHARES)
        for k in TOP_KS:
            res[f"top{k}_mean"] = fixed[k]
        res["all_mean"] = _all_mean(S, earlier)
        res[f"top{K_TIME}_minus_all"] = fixed[K_TIME] - res["all_mean"]

        for p in TOP_SHARES:
            res[f"top{100 * p:g}pct_mean"] = by_share[p]
        pooled = [_top_means(S[:, cols], finite[:, cols], ks=[K_TIME, 50])[0] for cols in draws]
        res[f"fixed{FIXED_POOL}_top{K_TIME}_mean"] = np.mean([d[K_TIME] for d in pooled], axis=0)
        res[f"fixed{FIXED_POOL}_top50_mean"] = np.mean([d[50] for d in pooled], axis=0)
        res["n_prior"] = n_prior.astype(float)

        masked = np.where(earlier, S, -np.inf)
        k = min(K_TIME, S.shape[1])
        idx = np.argpartition(-masked, k - 1, axis=1)[:, :k]
        sims = np.take_along_axis(masked, idx, axis=1)
        order = np.argsort(-sims, axis=1)
        idx, sims = np.take_along_axis(idx, order, axis=1), np.take_along_axis(sims, order, axis=1)
        ok = np.isfinite(sims)
        n_ok = ok.sum(axis=1)
        some = n_ok > 0
        ages = (dates_q - pub_dates[idx]).astype("timedelta64[D]").astype(np.float64) / 365.25
        excess = np.where(ok, sims - res["all_mean"][:, None], 0.0)

        def weighted(w):
            w = np.where(ok, w, 0.0)
            return np.divide((w * excess).sum(axis=1), n_ok, out=np.full(len(n_ok), np.nan), where=some)

        weights = {tag: _decay(ages, spec) for tag, spec in DECAYS.items()}
        for tag, w in weights.items():
            res[f"fam_{tag}"] = weighted(w)

        for years in WINDOW_YEARS:
            inside = earlier & (pub_dates[None, :] >= dates_q - np.timedelta64(int(round(365.25 * years)), "D"))
            res[f"win{years}y_top{K_TIME}_mean"] = _top_means(S, inside, ks=[K_TIME])[0][K_TIME]

        for source, (flags, rank) in famous.items():
            is_famous = flags[FAME_TOP_SHARE][idx] & ok
            res[f"nn_famous_share_{source}"] = np.divide(is_famous.sum(axis=1), n_ok, out=np.full(len(n_ok), np.nan), where=some)
            for tag in EVERGREEN:
                res[f"fam_{tag}_evergreen_{source}"] = weighted(np.where(is_famous, 1.0, weights[tag]))
            res[f"fam_fame_{source}"] = weighted(np.where(is_famous, 2.0, 1.0))
            half_life = DECAYS[FAME_SPEED_DECAY][1] * (1.0 + FAME_SPEED_FACTOR * rank[idx])
            res[f"fam_{FAME_SPEED_DECAY}_famespeed_{source}"] = weighted(0.5 ** (ages / half_life))
            for share in FAME_SHARE_SWEEP:
                other, tag = flags[share][idx] & ok, f"top{100 * share:g}"
                res[f"nn_famous_share_{tag}_{source}"] = np.divide(other.sum(axis=1), n_ok, out=np.full(len(n_ok), np.nan), where=some)
                res[f"fam_{EVERGREEN[0]}_evergreen_{tag}_{source}"] = weighted(np.where(other, 1.0, weights[EVERGREEN[0]]))

        for years in SPLIT_YEARS:
            recent = earlier & (pub_dates[None, :] >= dates_q - np.timedelta64(int(round(365.25 * years)), "D"))
            res[f"recent{years}y_sim"] = _top_means(S, recent, shares=[0.01])[1][0.01]
            res[f"older{years}y_sim"] = _top_means(S, earlier & ~recent, shares=[0.01])[1][0.01]
            res[f"recent_minus_older_{years}y"] = res[f"recent{years}y_sim"] - res[f"older{years}y_sim"]
        age_sum = np.where(ok, ages, 0.0).sum(axis=1)
        res[f"nn_age_top{K_TIME}"] = np.divide(age_sum, n_ok, out=np.full(len(n_ok), np.nan), where=some)
        res["nn_age_top1"] = np.where(some, ages[:, 0], np.nan)
        out.append(pd.DataFrame(res))
    return pd.concat(out, ignore_index=True)


def score_submission_pool(ids, Z, when):
    n = len(ids)
    names = [f"sub{t}y_top{K_TIME}_mean" for t in SUB_WINDOWS] + [f"suball_top{K_TIME}_mean", "sub2y_all_mean", "n_sub2y",
                                                                   f"subnext2y_top{K_TIME}_mean"]
    res = {name: np.full(n, np.nan) for name in names}
    has_duplicate = np.zeros(n, dtype=bool)
    year = lambda t: np.timedelta64(int(round(365.25 * 86400 * t)), "s")
    for start in range(0, n, SUB_BATCH):
        sl = slice(start, min(n, start + SUB_BATCH))
        S = Z[sl] @ Z.T
        t_q = when[sl][:, None]
        known = ~np.isnan(S)
        before = known & (when[None, :] < t_q)
        has_duplicate[sl] = (before & (S >= DUP_SIM)).any(axis=1)
        earlier = before & (S < DUP_SIM)

        def closest(mask):
            value = _top_means(S, mask, ks=[K_TIME])[0][K_TIME]
            return np.where(mask.sum(axis=1) >= SUB_MIN_POOL, value, np.nan)

        for t in SUB_WINDOWS:
            inside = earlier & (when[None, :] >= t_q - year(t))
            res[f"sub{t}y_top{K_TIME}_mean"][sl] = closest(inside)
            if t == 2:
                res["sub2y_all_mean"][sl] = np.where(inside.sum(axis=1) >= SUB_MIN_POOL, _all_mean(S, inside), np.nan)
                res["n_sub2y"][sl] = inside.sum(axis=1)
        res[f"suball_top{K_TIME}_mean"][sl] = closest(earlier)
        later = known & (when[None, :] > t_q) & (when[None, :] <= t_q + year(2)) & (S < DUP_SIM)
        res[f"subnext2y_top{K_TIME}_mean"][sl] = closest(later)
    frame = pd.DataFrame(res)
    frame.insert(0, "id", ids)
    return frame, int(has_duplicate.sum())


def step_of(measure):
    if measure in V2_COLS:
        return "0 check (v2)"
    if measure.startswith(("sub", "n_sub")):
        return "7 earlier submissions"
    if "evergreen" in measure or "fame" in measure or "famous" in measure:
        return "4 fame"
    if measure.startswith(("fam_", "win")):
        return "3 time"
    if measure.startswith(("recent", "older", "nn_age")):
        return "5 hot or boring"
    if "pct" in measure or measure.startswith("fixed") or measure == "n_prior":
        return "2 pool size"
    return "1 how many"


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan, int(ok.sum())
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), int(ok.sum())


def _demean(values, groups):
    return values - pd.Series(values).groupby(pd.Series(groups).to_numpy()).transform("mean").to_numpy()


def single_measure_table(frames, measures):
    rows = []
    for level, df in frames.items():
        y, year = df["scoreNovelty"].to_numpy(float), df["sub_year"].to_numpy()
        for col in measures:
            x = df[col].to_numpy(float)
            r, n = _corr(x, y)
            ok = np.isfinite(x) & np.isfinite(y)
            r_within = _corr(_demean(x[ok], year[ok]), _demean(y[ok], year[ok]))[0] if ok.sum() > 2 else np.nan
            rows.append({"step": step_of(col), "measure": col, "level": level, "n": n, "r": r, "R2": r ** 2,
                         "r_within_year": r_within, "R2_within_year": r_within ** 2})
    return pd.DataFrame(rows)


def _ols(X, y):
    A = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    return beta, 1.0 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def joint_model_table(frames, models):
    rows = []
    for level, df in frames.items():
        for name, cols in models.items():
            if not all(c in df.columns for c in cols):
                continue
            data = df[["id", "sub_year", "scoreNovelty", *cols]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(data) < 10 * (len(cols) + 1):
                continue
            X, y = data[cols].to_numpy(float), data["scoreNovelty"].to_numpy(float)
            n, p = X.shape
            _, r2 = _ols(X, y)
            Xz, yz = (X - X.mean(0)) / X.std(0), (y - y.mean()) / y.std()
            betas = _ols(Xz, yz)[0][1:]
            ids = data["id"].to_numpy()
            unique = np.unique(ids)
            fold_of = dict(zip(unique, np.random.default_rng(SEED).permutation(len(unique)) % CV_FOLDS))
            fold = np.array([fold_of[i] for i in ids])
            sse = sst = 0.0
            for f in range(CV_FOLDS):
                train, test = fold != f, fold == f
                beta = _ols(X[train], y[train])[0]
                pred = np.column_stack([np.ones(test.sum()), X[test]]) @ beta
                sse += ((y[test] - pred) ** 2).sum()
                sst += ((y[test] - y[train].mean()) ** 2).sum()
            year = data["sub_year"].to_numpy()
            Xw = np.column_stack([_demean(X[:, j], year) for j in range(p)])
            rows.append({"model": name, "level": level, "n": n, "R2": r2,
                         "adj_R2": 1 - (1 - r2) * (n - 1) / (n - p - 1), "cv_R2": 1 - sse / sst,
                         "R2_within_year": _ols(Xw, _demean(y, year))[1],
                         "standardised_betas": "; ".join(f"{c}={b:+.3f}" for c, b in zip(cols, betas))})
    return pd.DataFrame(rows)


def icc_one_way(df):
    groups = df.dropna(subset=["scoreNovelty"]).groupby("id")["scoreNovelty"]
    n_i, mean_i = groups.size().to_numpy(float), groups.mean().to_numpy()
    N, g = n_i.sum(), len(n_i)
    grand = (n_i * mean_i).sum() / N
    msb = (n_i * (mean_i - grand) ** 2).sum() / (g - 1)
    msw = groups.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum() / (N - g)
    k0 = (N - (n_i ** 2).sum() / N) / (g - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw), (msb - msw) / msb, N / g


def _ridge_stats(rows, y, idx, chunk=2048):
    p = rows(idx[:1]).shape[1]
    gram, sx, sxy = np.zeros((p, p)), np.zeros(p), np.zeros(p)
    for c in range(0, len(idx), chunk):
        Xc = rows(idx[c:c + chunk])
        gram += Xc.T @ Xc
        sx += Xc.sum(axis=0)
        sxy += Xc.T @ y[idx[c:c + chunk]]
    return [gram, sx, sxy, y[idx].sum(), len(idx)]


def _ridge_fit(total):
    gram, sx, sxy, sy, n = total
    mean_x, mean_y = sx / n, sy / n
    values, vectors = np.linalg.eigh(gram - n * np.outer(mean_x, mean_x))
    values = np.maximum(values, 0.0)
    rhs = vectors.T @ (sxy - sx * mean_y)
    unit = max(values.sum() / len(sx), 1e-12)
    return mean_x, mean_y, np.column_stack([vectors @ (rhs / (values + c * unit)) for c in RIDGE_STRENGTHS])


def _ridge_predict(rows, idx, model, chunk=2048):
    out = np.empty((len(idx), len(RIDGE_STRENGTHS)))
    for c in range(0, len(idx), chunk):
        out[c:c + chunk] = (rows(idx[c:c + chunk]) - model[0]) @ model[2] + model[1]
    return out


def _add(a, b):
    return [x + z for x, z in zip(a, b)]


def ridge_out_of_sample(rows, y, block, forward=False):
    names = sorted(np.unique(block))
    where = {b: np.where(block == b)[0] for b in names}
    pred, base = np.full(len(y), np.nan), np.full(len(y), np.nan)
    middle = len(RIDGE_STRENGTHS) // 2

    def choose(total, b):
        return int(np.argmin(((y[where[b]][:, None] - _ridge_predict(rows, where[b], _ridge_fit(total))) ** 2).sum(axis=0)))

    if forward:
        earlier, last = None, None
        for i, b in enumerate(names):
            if i >= FORWARD_MIN_YEARS:
                k = choose(earlier, names[i - 1])
                model = _ridge_fit(_add(earlier, last))
                pred[where[b]], base[where[b]] = _ridge_predict(rows, where[b], model)[:, k], model[1]
            if last is not None:
                earlier = last if earlier is None else _add(earlier, last)
            last = _ridge_stats(rows, y, where[b])
    else:
        stats = {b: _ridge_stats(rows, y, where[b]) for b in names}
        for j, b in enumerate(names):
            train = [t for t in names if t != b]
            held = names[(j + 1) % len(names)]
            k = middle
            inner = [t for t in train if t != held]
            if inner:
                total = stats[inner[0]]
                for t in inner[1:]:
                    total = _add(total, stats[t])
                k = choose(total, held)
            total = stats[train[0]]
            for t in train[1:]:
                total = _add(total, stats[t])
            model = _ridge_fit(total)
            pred[where[b]], base[where[b]] = _ridge_predict(rows, where[b], model)[:, k], model[1]
    ok = np.isfinite(pred)
    if ok.sum() < 10:
        return pred, np.nan, int(ok.sum())
    return pred, 1.0 - ((y[ok] - pred[ok]) ** 2).sum() / ((y[ok] - base[ok]) ** 2).sum(), int(ok.sum())


def text_benchmark(frames, ids, Z):
    position = pd.Index(ids)
    usable = np.isfinite(Z).all(axis=1)
    rows_out, extra = [], []
    for level, df in frames.items():
        data = df[["id", "sub_year", "scoreNovelty", *[c for c in RESIDUAL_MEASURES if c in df.columns]]].copy()
        data["row"] = position.get_indexer(data["id"])
        data = data[(data["row"] >= 0) & data["scoreNovelty"].notna() & data["sub_year"].notna()]
        data = data[usable[data["row"].to_numpy()]]
        if len(data) < 200:
            continue
        row, y = data["row"].to_numpy(), data["scoreNovelty"].to_numpy(float)
        year = data["sub_year"].to_numpy().astype(int)
        unique = np.unique(data["id"].to_numpy())
        fold_of = dict(zip(unique, np.random.default_rng(SEED).permutation(len(unique)) % CV_FOLDS))
        fold = np.array([fold_of[i] for i in data["id"].to_numpy()])
        plain = lambda i: Z[row[i]].astype(np.float64)

        pred, r2, n = ridge_out_of_sample(plain, y, fold)
        rows_out.append({"test": "random folds", "level": level, "n": n, "R2_out_of_sample": r2})
        for col in [c for c in RESIDUAL_MEASURES if c in data.columns]:
            r, n_r = _corr(data[col].to_numpy(float), y - pred)
            extra.append({"measure": col, "level": level, "n": n_r, "r_with_unexplained_rating": r, "extra_R2": r ** 2})

        years = sorted(np.unique(year))
        year_pos = np.searchsorted(years, year)
        year_mean = np.vstack([Z[row[year == value]].mean(axis=0, dtype=np.float64) for value in years])
        within = lambda i: Z[row[i]].astype(np.float64) - year_mean[year_pos[i]]
        _, r2, n = ridge_out_of_sample(within, _demean(y, year), fold)
        rows_out.append({"test": "random folds, within year", "level": level, "n": n, "R2_out_of_sample": r2})

        _, r2, n = ridge_out_of_sample(plain, y, year, forward=True)
        rows_out.append({"test": "forward in time", "level": level, "n": n, "R2_out_of_sample": r2})
    return pd.DataFrame(rows_out), pd.DataFrame(extra)


def main():
    missing = [path for path in (PUB_PATH, SUB_PATH, SUBS_PATH, REV_SCORES_PATH) if not os.path.exists(path)]
    if missing:
        raise SystemExit("Missing in this folder: " + ", ".join(missing))
    with np.load(PUB_PATH) as data:
        pub_dates = pd.to_datetime(pd.Series(data["publication_date"]), errors="coerce").to_numpy()
        keep = ~np.isnat(pub_dates)
        order = np.argsort(pub_dates[keep], kind="stable")
        take = np.where(keep)[0][order]
        pub_dates = pub_dates[take].astype("datetime64[D]")
        pub_ids = data["openalex_id"][take].astype(str)
        X = data["embeddings"][take].astype(np.float32, copy=False)
    X_cos = _normalize(X)
    X -= X.mean(axis=1, keepdims=True)
    X_pearson = _normalize(X, inplace=True)
    del X
    pub_year = pub_dates.astype("datetime64[Y]").astype(int) + 1970
    print(f"published papers : {len(pub_dates):,} ({pub_dates.min()} -> {pub_dates.max()})")

    citations = {}
    for source, path in CIT_PATHS.items():
        if os.path.exists(path):
            table = pd.read_csv(path).set_index("openalex_id")
            table.columns = table.columns.astype(int)
            citations[source] = table.reindex(pub_ids).fillna(0)
            print(f"citations ({source:<5}): {int(table.index.isin(pub_ids).sum()):,} papers matched, years {table.columns.min()}-{table.columns.max()}")
        else:
            print(f"citations ({source:<5}): {path} not found -> this part of step 4 (fame) is skipped")

    with np.load(SUB_PATH) as data:
        dates = pd.to_datetime(pd.Series(data["submissionDate"]), errors="coerce")
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
        sub = pd.DataFrame({"id": data["submissionId"], "date": dates})
        sub_emb = data["embeddings"].astype(np.float32, copy=False)
    sub["year"] = sub["date"].dt.year
    print(f"submission rows : {len(sub):,}")
    print(f"unique submissions  : {sub['id'].nunique():,}")
    n_bad = int(sub.loc[sub["year"].isna(), "id"].nunique())
    if n_bad:
        print(f"  WARNING: {n_bad} submission(s) have an unparseable date and are not scored.")
    sub_years = sorted(int(y) for y in sub["year"].dropna().unique())
    print(f"  year range : {sub_years[0]} -> {sub_years[-1]}\n")

    rng = np.random.default_rng(SEED)
    year_results = []
    for Y in sub_years:
        rows = np.where(sub["year"].to_numpy() == Y)[0]
        groups = sub.iloc[rows].groupby("id", sort=True).indices
        ids = list(groups)
        Q = np.vstack([sub_emb[rows[pos]].mean(axis=0) for pos in groups.values()]).astype(np.float32)
        q_dates = np.array([sub["date"].to_numpy()[rows[pos]].min() for pos in groups.values()]).astype("datetime64[D]")
        n_jan1 = int(np.searchsorted(pub_dates, np.datetime64(f"{Y}-01-01"), side="left"))
        n_end = int(np.searchsorted(pub_dates, np.datetime64(f"{Y + 1}-01-01"), side="left"))
        if n_jan1 < MIN_PRIOR_PUBS:
            print(f"[{Y}] prior_pubs={n_jan1:>6,} < MIN_PRIOR_PUBS -> SKIP (NaN for {len(ids):,} subs)")
            res = pd.DataFrame({"id": ids, "sub_year": Y})
        else:
            famous = {}
            for source, table in citations.items():
                col = min(max(Y - 1, table.columns.min()), table.columns.max())
                count = table[col].to_numpy()[:n_end] if Y - 1 >= table.columns.min() else np.zeros(n_end)
                cohort = pd.Series(count).groupby(pub_year[:n_end])
                old_enough = pub_year[:n_end] <= Y - FAME_MIN_AGE
                flags = {}
                for share in [FAME_TOP_SHARE, *FAME_SHARE_SWEEP]:
                    threshold = cohort.transform(lambda v: v.quantile(1 - share)).to_numpy()
                    flags[share] = (count >= threshold) & (count > 0) & old_enough
                famous[source] = (flags, cohort.rank(pct=True).to_numpy())
            res = score_year(Q, q_dates, X_cos[:n_end], X_pearson, pub_dates[:n_end], n_jan1, rng, famous)
            res.insert(0, "sub_year", Y)
            res.insert(0, "id", ids)
            print(f"[{Y}] submissions={len(ids):>6,}  earlier papers (1 Jan)={n_jan1:>6,}")
        year_results.append(res)
    out = pd.concat(year_results, ignore_index=True).drop_duplicates("id", keep="first")
    del X_cos, X_pearson
    measures = [c for c in out.columns if c not in ("id", "sub_year")]
    z = lambda s: (s - s.mean()) / s.std()
    out["top10_x_age"] = z(out[f"top{K_TIME}_mean"]) * z(out[f"nn_age_top{K_TIME}"])
    out.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(out):,} rows -> {OUT_PATH}  (confidential: per-submission scores)")

    rev = pd.read_csv(REV_SCORES_PATH)
    rev = rev[rev["questionText"] == "Interestingness, innovativeness, and novelty"].copy()
    rev["scoreNovelty"] = rev["customAnswer_answerName"].astype(str).str.strip().str.lower().map(
        {"completely inadequate": 1, "weak": 2, "modest": 3, "strong": 4, "very strong": 5})
    rev = rev.dropna(subset=["scoreNovelty"])
    rl = (rev[["submissionId", "reviewerPersonId", "scoreNovelty"]].rename(columns={"submissionId": "id"})
          .merge(out, on="id", how="left"))
    subs = pd.read_csv(SUBS_PATH)
    subs["scoreNovelty"] = pd.to_numeric(subs["scoreNovelty"], errors="coerce")
    subs["submissionDate"] = pd.to_datetime(subs["submissionDate"], errors="coerce")
    sl = (subs[["submissionId", "submissionDate", "scoreNovelty"]]
          .sort_values("submissionDate", kind="stable", na_position="last")
          .drop_duplicates("submissionId", keep="first").rename(columns={"submissionId": "id"})
          .merge(out, on="id", how="left"))
    frames = {"reviewer": rl, "submission": sl}
    del rev, subs, rl, sl

    pd.set_option("display.width", 200, "display.max_rows", 300, "display.max_columns", 20)

    def show_single(table, names):
        wide = table.pivot(index="measure", columns="level", values=["r", "R2", "R2_within_year"])
        for step in sorted(table["step"].unique()):
            print(f"\n=== Step {step} ===")
            print(wide.loc[[m for m in names if step_of(m) == step]].round(5).to_string())

    def show_joint(table):
        print(table.drop(columns="standardised_betas").round(5).to_string(index=False))
        print("\nStandardised coefficients:")
        for row in table.itertuples():
            print(f"  [{row.level:<10}] {row.model:<44} {row.standardised_betas}")

    single = single_measure_table(frames, measures)
    single.to_csv(SINGLE_PATH, index=False)
    print("\nEach measure against the novelty rating. r = signed correlation; R2_within_year = with year effects removed.")
    print("fam_* = mean over the 10 closest of weight x (similarity above the submission's mean similarity to all papers).")
    show_single(single, measures)

    joint = joint_model_table(frames, JOINT_MODELS)
    joint.to_csv(JOINT_PATH, index=False)
    print(f"\n=== Step 6 together (cv_R2 = {CV_FOLDS}-fold cross-validated, folds by submission) ===")
    show_joint(joint)

    icc1, icck, k_mean = icc_one_way(frames["reviewer"])
    print("\n=== Ceiling: agreement between reviewers of the same submission ===")
    print(f"  ratings per submission (mean) : {k_mean:.2f}")
    print(f"  ICC(1), single rating         : {icc1:.4f}   <- most a paper-level measure can explain per rating")
    print(f"  ICC(k), mean rating           : {icck:.4f}   <- the same for the mean of the reviewers")
    print(f"\nSaved {SINGLE_PATH} and {JOINT_PATH} (aggregate results only). Steps 0-6 are complete.", flush=True)

    if not (RUN_STEP_7 or RUN_STEP_8):
        return
    print("\nSteps 7 and 8 follow. The results above are already saved.", flush=True)
    later_models = {name: cols for name, cols in JOINT_MODELS.items() if name not in set(joint["model"])}
    needed = {"id", "reviewerPersonId", "sub_year", "scoreNovelty", *RESIDUAL_MEASURES, *[c for cols in later_models.values() for c in cols]}
    frames = {level: df[[c for c in df.columns if c in needed]].copy() for level, df in frames.items()}

    try:
        dated = np.where(sub["date"].notna().to_numpy())[0]
        groups = sub.iloc[dated].groupby("id", sort=True).indices
        when = sub["date"].to_numpy()
        all_ids = np.array(list(groups))
        all_when = np.array([when[dated[pos]].min() for pos in groups.values()]).astype("datetime64[s]")
        first = np.array([dated[pos].min() for pos in groups.values()])
        for pos, row in zip(groups.values(), first):
            if len(pos) > 1:
                sub_emb[row] = sub_emb[dated[pos]].mean(axis=0)
        by_row = np.argsort(first)
        all_ids, all_when, first = all_ids[by_row], all_when[by_row], first[by_row]
        for i, row in enumerate(first):
            if row != i:
                sub_emb[i] = sub_emb[row]
        all_Z = _normalize(sub_emb[:len(first)], inplace=True)
    except Exception as error:
        print(f"\n[steps 7 and 8] skipped ({type(error).__name__}: {error})")
        return
    del sub_emb

    if RUN_STEP_7:
        try:
            pool, n_duplicates = score_submission_pool(all_ids, all_Z, all_when)
            new = [c for c in pool.columns if c != "id"]
            out = out.merge(pool, on="id", how="left")
            out.to_csv(OUT_PATH, index=False)
            frames = {level: df.merge(pool, on="id", how="left") for level, df in frames.items()}
            added = single_measure_table(frames, new)
            single = pd.concat([single, added], ignore_index=True)
            single.to_csv(SINGLE_PATH, index=False)
            print(f"\n{n_duplicates:,} submissions have an earlier submission with similarity >= {DUP_SIM}. "
                  "Such pairs are treated as one manuscript and ignored.")
            show_single(added, new)
            more = joint_model_table(frames, later_models)
            if len(more):
                joint = pd.concat([joint, more], ignore_index=True)
                joint.to_csv(JOINT_PATH, index=False)
                print("\n=== Step 7 together with the earlier measures ===")
                show_joint(more)
            print(f"\nSaved step 7 -> {OUT_PATH}, {SINGLE_PATH}, {JOINT_PATH}", flush=True)
        except Exception as error:
            print(f"\n[step 7] skipped ({type(error).__name__}: {error})")

    if RUN_STEP_8:
        try:
            benchmark, extra = text_benchmark(frames, all_ids, all_Z)
            print("\n=== Step 8 benchmark: the rating predicted from the text vector itself (ridge regression) ===")
            print("R2_out_of_sample: measured on submissions the model was not fitted on. Compare with the R2 of the measures above.")
            print(benchmark.round(5).to_string(index=False))
            print("\nDo the novelty measures add to the benchmark? (correlation with the part of the rating it does not predict)")
            print(extra.round(5).to_string(index=False))
            both = pd.concat([benchmark.assign(table="benchmark"), extra.assign(table="measure on top of benchmark")])
            first = ["table", "test", "measure", "level", "n"]
            both[[c for c in first if c in both.columns] + [c for c in both.columns if c not in first]].to_csv(BENCHMARK_PATH, index=False)
            print(f"\nSaved {BENCHMARK_PATH} (aggregate results only).")
        except Exception as error:
            print(f"\n[step 8] skipped ({type(error).__name__}: {error})")


if __name__ == "__main__":
    main()
