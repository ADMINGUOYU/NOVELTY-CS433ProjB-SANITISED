# file: measures.py
# Similarity, age, citation and submission-pool measures used by the remote pipeline

# for type hinting
from __future__ import annotations

# import libraries
import argparse
import numpy as np
import pandas as pd



# [Function] Calculate several top-k and top-share means from one sorted similarity block
def _top_means(S: np.ndarray, valid: np.ndarray, ks = (), shares = ()) -> tuple:
    if S.shape[1] == 0:
        empty = np.full(S.shape[0], np.nan)
        return ({k: empty.copy() for k in ks}, {p: empty.copy() for p in shares}, np.zeros(S.shape[0], dtype = int))
    rows = np.arange(S.shape[0])
    n_valid = valid.sum(axis = 1)
    largest_k = max([1, *ks, *[int(np.ceil(p * n_valid.max())) for p in shares]])
    width = min(S.shape[1], largest_k)
    masked = np.where(valid, S, -np.inf)
    top = masked if width == S.shape[1] else -np.partition(-masked, width - 1, axis = 1)[:, :width]
    top = -np.sort(-top, axis = 1)
    csum = np.cumsum(np.where(np.isfinite(top), top, 0.0), axis = 1, dtype = np.float64)

    def mean_of_top(k_per_row):
        k_eff = np.minimum(np.minimum(k_per_row, n_valid), width)
        out = np.full(S.shape[0], np.nan)
        ok = k_eff > 0
        out[ok] = csum[rows[ok], k_eff[ok] - 1] / k_eff[ok]
        return out

    fixed = {k: mean_of_top(np.full(S.shape[0], k)) for k in ks}
    by_share = {p: mean_of_top(np.maximum(1, np.ceil(p * n_valid).astype(int))) for p in shares}
    return fixed, by_share, n_valid


# [Function] Average only eligible, finite similarities
def _all_mean(S, valid):
    n_valid = valid.sum(axis = 1)
    total = np.where(valid, S, 0.0).sum(axis = 1, dtype = np.float64)
    return np.divide(total, n_valid, out = np.full(S.shape[0], np.nan), where = n_valid > 0)


# [Function] Apply the source analysis decay rules without altering reviewer labels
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


# [Function] Run public-dictionary measures for one submission year in bounded batches
def score_year(Q, q_dates, X_cos, X_pearson, pub_dates, n_jan1, rng, famous, args: argparse.Namespace):
    # Normalise cosine and component-centred Pearson vectors separately.
    Q_cos = Q / np.linalg.norm(Q, axis = 1, keepdims = True)
    centred = Q - Q.mean(axis = 1, keepdims = True)
    norms = np.linalg.norm(centred, axis = 1, keepdims = True)
    Q_pearson = np.divide(centred, norms, out = np.full_like(centred, np.nan), where = norms > 0)
    draws = [np.sort(rng.choice(n_jan1, min(args.fixed_pool, n_jan1), replace = False)) for _ in range(args.fixed_draws)]
    out = []
    for start in range(0, len(Q), args.batch_size):
        sl = slice(start, start + args.batch_size)
        S = Q_cos[sl] @ X_cos.T
        finite = ~np.isnan(S)
        res = {}

        # Step 0: reproduce the v2 year-start cosine and Pearson baselines.
        jan1 = finite[:, :n_jan1]
        fixed, _, _ = _top_means(S[:, :n_jan1], jan1, ks = [1, 50])
        res["cosine_max"], res["cosine_top50_mean"] = fixed[1], fixed[50]
        res["cosine_all_mean"] = _all_mean(S[:, :n_jan1], jan1)
        P = Q_pearson[sl] @ X_pearson[:n_jan1].T
        p_ok = ~np.isnan(P)
        fixed, _, _ = _top_means(P, p_ok, ks = [1, 50])
        res["pearson_max"], res["pearson_top50_mean"] = fixed[1], fixed[50]
        res["pearson_all_mean"] = _all_mean(P, p_ok)
        del P

        # Steps 1-2: exact-date top-k, top-share and fixed year-start pools.
        dates_q = q_dates[sl][:, None]
        earlier = finite & (pub_dates[None, :] < dates_q)
        fixed, by_share, n_prior = _top_means(S, earlier, ks = args.top_ks, shares = args.top_shares)
        for k in args.top_ks:
            res[f"top{k}_mean"] = fixed[k]
        res["all_mean"] = _all_mean(S, earlier)
        res[f"top{args.k_time}_minus_all"] = fixed[args.k_time] - res["all_mean"]

        for p in args.top_shares:
            res[f"top{100 * p:g}pct_mean"] = by_share[p]
        pooled = [_top_means(S[:, cols], finite[:, cols], ks = [args.k_time, 50])[0] for cols in draws]
        res[f"fixed{args.fixed_pool}_top{args.k_time}_mean"] = np.mean([d[args.k_time] for d in pooled], axis = 0)
        res[f"fixed{args.fixed_pool}_top50_mean"] = np.mean([d[50] for d in pooled], axis = 0)
        res["n_prior"] = n_prior.astype(float)

        masked = np.where(earlier, S, -np.inf)
        k = min(args.k_time, S.shape[1])
        idx = np.argpartition(-masked, k - 1, axis = 1)[:, :k]
        sims = np.take_along_axis(masked, idx, axis = 1)
        order = np.argsort(-sims, axis = 1)
        idx, sims = np.take_along_axis(idx, order, axis = 1), np.take_along_axis(sims, order, axis = 1)
        ok = np.isfinite(sims)
        n_ok = ok.sum(axis = 1)
        some = n_ok > 0
        ages = (dates_q - pub_dates[idx]).astype("timedelta64[D]").astype(np.float64) / 365.25
        ages = np.where(ok, ages, 0.0)
        excess = np.where(ok, sims - res["all_mean"][:, None], 0.0)

        def weighted(w):
            w = np.where(ok, w, 0.0)
            return np.divide((w * excess).sum(axis = 1), n_ok, out = np.full(len(n_ok), np.nan), where = some)

        # Steps 3-4: time decay and optional citation-based modifiers.
        weights = {tag: _decay(ages, spec) for tag, spec in args.decays.items()}
        for tag, w in weights.items():
            res[f"fam_{tag}"] = weighted(w)

        for years in args.window_years:
            inside = earlier & (pub_dates[None, :] >= dates_q - np.timedelta64(int(round(365.25 * years)), "D"))
            res[f"win{years}y_top{args.k_time}_mean"] = _top_means(S, inside, ks = [args.k_time])[0][args.k_time]

        for source, (flags, rank) in famous.items():
            is_famous = flags[args.fame_top_share][idx] & ok
            res[f"nn_famous_share_{source}"] = np.divide(is_famous.sum(axis = 1), n_ok, out = np.full(len(n_ok), np.nan), where = some)
            for tag in args.evergreen:
                res[f"fam_{tag}_evergreen_{source}"] = weighted(np.where(is_famous, 1.0, weights[tag]))
            res[f"fam_fame_{source}"] = weighted(np.where(is_famous, 2.0, 1.0))
            half_life = args.decays[args.fame_speed_decay][1] * (1.0 + args.fame_speed_factor * rank[idx])
            res[f"fam_{args.fame_speed_decay}_famespeed_{source}"] = weighted(0.5 ** (ages / half_life))
            for share in args.fame_share_sweep:
                other, tag = flags[share][idx] & ok, f"top{100 * share:g}"
                res[f"nn_famous_share_{tag}_{source}"] = np.divide(other.sum(axis = 1), n_ok, out = np.full(len(n_ok), np.nan), where = some)
                res[f"fam_{args.evergreen[0]}_evergreen_{tag}_{source}"] = weighted(np.where(other, 1.0, weights[args.evergreen[0]]))

        # Step 5: compare recent and older top-one-percent similarity.
        for years in args.split_years:
            recent = earlier & (pub_dates[None, :] >= dates_q - np.timedelta64(int(round(365.25 * years)), "D"))
            res[f"recent{years}y_sim"] = _top_means(S, recent, shares = [0.01])[1][0.01]
            res[f"older{years}y_sim"] = _top_means(S, earlier & ~recent, shares = [0.01])[1][0.01]
            res[f"recent_minus_older_{years}y"] = res[f"recent{years}y_sim"] - res[f"older{years}y_sim"]
        age_sum = np.where(ok, ages, 0.0).sum(axis = 1)
        res[f"nn_age_top{args.k_time}"] = np.divide(age_sum, n_ok, out = np.full(len(n_ok), np.nan), where = some)
        res["nn_age_top1"] = np.where(some, ages[:, 0], np.nan)
        out.append(pd.DataFrame(res))
    return pd.concat(out, ignore_index = True)


# [Function] Measure similarity to earlier submissions and a separate future control
def score_submission_pool(ids: np.ndarray, Z: np.ndarray, when: np.ndarray, args: argparse.Namespace):
    n = len(ids)
    names = [f"sub{t}y_top{args.k_time}_mean" for t in args.sub_windows] + [f"suball_top{args.k_time}_mean", "sub2y_all_mean", "n_sub2y",
                                                                   f"subnext2y_top{args.k_time}_mean"]
    res = {name: np.full(n, np.nan) for name in names}
    has_duplicate = np.zeros(n, dtype = bool)
    # Duplicate-like earlier pairs are excluded, without merging manuscript identities.
    for start in range(0, n, args.batch_size):
        sl = slice(start, min(n, start + args.batch_size))
        S = Z[sl] @ Z.T
        t_q = when[sl][:, None]
        known = ~np.isnan(S)
        before = known & (when[None, :] < t_q)
        has_duplicate[sl] = (before & (S >= args.duplicate_similarity)).any(axis = 1)
        earlier = before & (S < args.duplicate_similarity)

        def closest(mask):
            value = _top_means(S, mask, ks = [args.k_time])[0][args.k_time]
            return np.where(mask.sum(axis = 1) >= args.sub_min_pool, value, np.nan)

        for t in args.sub_windows:
            inside = earlier & (when[None, :] >= t_q - np.timedelta64(int(round(365.25 * 86400 * t)), "s"))
            res[f"sub{t}y_top{args.k_time}_mean"][sl] = closest(inside)
            if t == 2:
                res["sub2y_all_mean"][sl] = np.where(inside.sum(axis = 1) >= args.sub_min_pool, _all_mean(S, inside), np.nan)
                res["n_sub2y"][sl] = inside.sum(axis = 1)
        res[f"suball_top{args.k_time}_mean"][sl] = closest(earlier)
        # Future submissions are a diagnostic negative control, never a predictive input.
        later = known & (when[None, :] > t_q) & (when[None, :] <= t_q + np.timedelta64(int(round(365.25 * 86400 * 2)), "s")) & (S < args.duplicate_similarity)
        res[f"subnext2y_top{args.k_time}_mean"][sl] = closest(later)
    frame = pd.DataFrame(res)
    frame.insert(0, "id", ids)
    return frame, int(has_duplicate.sum())
