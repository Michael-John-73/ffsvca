"""We analyzed the paired ROBIN scores at a separate threshold for each seed.

We resampled each prompt with all five seeds. We calibrated M3 on unmodified
negatives and M3_max on negatives from all 17 conditions. We report rates as
fractions and differences in percentage points in columns ending in _pp.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binom, ks_2samp, mannwhitneyu, norm

# We processed conditions in lexical order to reproduce the bootstrap draws.
ATTACKS = sorted([
    "none", "jpeg_q30", "jpeg_q50", "jpeg_q70", "jpeg_q90", "blurring",
    "noise_s001", "noise_s003", "noise_s005", "noise_s008", "rotation",
    "cropping", "jpeg+cropping", "cropping+jpeg", "blurring+noise",
    "rotation+cropping+jpeg", "noise+blurring+jpeg",
])
NONE = ATTACKS.index("none")
THREE = [j for j, name in enumerate(ATTACKS) if name.count("+") == 2]
S, N, M = 5, 500, 500
BUDGETS = (1, 5, 10)  # We expressed the budgets as integer percentages.
LEVEL = 0.05
BOOT = 20_000
SPLITS_ALL, SPLITS_NONE = 1_000, 2_000
SIZES = (30, 50, 100, 200, 500)
REPEATS = 100
AUX = "M3_max"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read_grid(path, keys, expected, extra):
    frame = pd.read_csv(path, dtype={"latent_seed": "string"}, float_precision="round_trip")
    missing = set(keys + extra) - set(frame.columns)
    require(not missing, f"{path.name}: missing fields {sorted(missing)}")
    require(len(frame) == expected, f"{path.name}: expected {expected} rows, saw {len(frame)}")
    for key, size in (("seed", S), ("prompt_id", N + M), ("label", 2)):
        if key in keys:
            require(pd.api.types.is_integer_dtype(frame[key])
                    and frame[key].between(0, size - 1).all(),
                    f"{path.name}: invalid {key} (expected integers from 0 through {size-1})")
    require(not frame.duplicated(keys).any(), f"{path.name}: duplicate key in {keys}")
    return frame.sort_values(keys, ignore_index=True)


def seed_ids(frame):
    values = frame.latent_seed
    require(values.str.fullmatch(r"[0-9]+").fillna(False).all(), "Invalid latent_seed")
    return values.map(int).to_numpy()


def load_data(root):
    """We indexed the scores by condition, label, generation seed and prompt."""
    plan = read_grid(root / "plan.csv", ["seed", "prompt_id"], S * (N + M),
                     ["split", "latent_seed"])
    seeds = seed_ids(plan)
    require(len(set(seeds)) == S * (N + M), "Repeated latent_seed in plan.csv")
    require(plan.split.isin(["cal", "test"]).all(), "Invalid split in plan.csv")
    split = plan.split.to_numpy().reshape(S, N + M)
    require((split == split[0]).all(), "Partition differs across seeds")
    ci, ti = (np.flatnonzero(split[0] == label) for label in ("cal", "test"))
    require((len(ci), len(ti)) == (N, M), "Expected 500 calibration and 500 test prompts")
    keys = ["attack_id", "label", "seed", "prompt_id"]
    df = read_grid(root / "main.csv", keys, len(ATTACKS) * 2 * S * (N + M), ["score_z"])
    require(set(df.attack_id) == set(ATTACKS), "Incorrect evaluation conditions")
    if "latent_seed" in df:
        require((seed_ids(df).reshape(-1, seeds.size) == seeds).all(),
                "Score and plan latent_seed values differ")
    if "split" in df:
        require(df.split.isin(["cal", "test"]).all()
                and (df.split.to_numpy().reshape(-1, S, N + M) == split).all(),
                "Score and plan partitions differ")
    require(pd.api.types.is_numeric_dtype(df.score_z)
            and not pd.api.types.is_bool_dtype(df.score_z), "Non-numeric scores")
    z = df.score_z.to_numpy(dtype=float)
    require(np.isfinite(z).all(), "Non-finite scores")
    if "distance" in df:
        require(np.allclose(z, -df.distance.to_numpy(dtype=float), rtol=1e-9, atol=1e-12),
                "Inconsistent score convention")
    return z.reshape(len(ATTACKS), 2, S, N + M), ci, ti


def rank(n, pct):
    """We computed the one-based rank ceil((n + 1) * (1 - alpha)) using integer arithmetic."""
    return n + 1 - (n + 1) * pct // 100


def youden(neg, pos):
    # We included the current observation at selection and used strict > at test.
    # We placed negatives first in ties. With equally sized classes, we maximized
    # the cumulative count difference to maximize the Youden index.
    scores = np.r_[neg, pos]
    idx = np.argsort(-scores, kind="stable")
    step = np.where(idx >= len(neg), 1, -1).cumsum()
    j = int(step.argmax())
    value = scores[idx[j]]
    return value, step[j] / len(neg), (np.sum(pos > value) - np.sum(neg > value)) / len(neg)


def holm(values):
    p = np.asarray(values, dtype=float)
    require(p.ndim == 1 and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)),
            "Invalid p values")
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def add_holm(rows, keys):
    for name in keys:
        adjusted = holm([row[name] for row in rows])
        for row, adj in zip(rows, adjusted):
            row[name + "_holm"] = float(adj)
            row[name + "_reject"] = bool(adj <= LEVEL)


def wilson(count, size):
    z = 1.96
    p = count / size
    denominator = 1 + z ** 2 / size
    center = (p + z ** 2 / (2 * size)) / denominator
    radius = z * np.sqrt(p * (1 - p) / size + z ** 2 / (4 * size ** 2)) / denominator
    return max(0, center - radius), min(1, center + radius)


def bootstrap(hits, pct, rng):
    """We counted X* >= 2X - N alpha under the centered prompt bootstrap."""
    cutoff = 2 * int(hits.sum()) - (len(hits) * S * pct // 100)
    tail = equal = 0
    for start in range(0, BOOT, 1000):
        ids = rng.integers(0, len(hits), size=(min(BOOT - start, 1000), len(hits)))
        counts = hits[ids].sum(axis=1)
        tail += int((counts >= cutoff).sum())
        equal += int((counts == cutoff).sum())
    return cutoff, tail, equal


def tests(fp, pct, rng):
    """We adjusted each test separately for each budget.

    We indexed false positives by condition, seed and prompt.
    """
    alpha = pct / 100
    single, pooled = [], []
    for j, attack in enumerate(ATTACKS):
        for seed, x in enumerate(fp[j].sum(axis=1)):
            single.append(dict(alpha=alpha, attack_id=attack, seed=seed, fp=x, n=M,
                               fpr=x/M, excess_pp=100*x/M-pct,
                               p_exact=binom.sf(x - 1, M, alpha)))
        hits = fp[j].sum(axis=0)
        count = int(hits.sum())
        rate = count / (M * S)
        se = hits.std(ddof=1) / (S * np.sqrt(M))
        cutoff, tail, ties = bootstrap(hits, pct, rng)
        # We assigned p = 1 to zero-variance comparisons in each Holm family
        # and flagged these comparisons as uninformative.
        valid = se > 0
        pz = float(norm.sf((rate - alpha) / se)) if valid else 1.0
        deff = hits.var(ddof=1) / (S * rate * (1-rate)) if 0 < rate < 1 else None
        pooled.append(dict(
            alpha=alpha, attack_id=attack, fp=count, n=S*M, fpr=rate,
            excess_pp=100*rate-pct, n_prompts=M, se=se, design_effect=deff,
            valid=bool(valid), p_z=pz, bootstrap_draws=BOOT, bootstrap_cutoff=cutoff,
            bootstrap_tail=tail, bootstrap_ties=ties, p_boot=tail/BOOT if valid else 1.0))
    add_holm(single, ["p_exact"])
    add_holm(pooled, ["p_z", "p_boot"])
    return single, pooled


def resplits(nw, fixed):
    """We used the first 1,000 permutations for all conditions and all 2,000 for unmodified images."""
    rng = np.random.default_rng(12345)
    records, summaries = [], []
    all_draws = np.empty((len(BUDGETS), SPLITS_ALL, len(ATTACKS), S), dtype=np.int32)
    none_draws = np.empty((len(BUDGETS), SPLITS_NONE, S), dtype=np.int32)
    for b in range(SPLITS_NONE):
        perm = rng.permutation(N + M)
        ordered = np.sort(nw[NONE][:, perm[:N]], axis=1)
        active = nw if b < SPLITS_ALL else nw[NONE:NONE+1]
        test = np.take(active, perm[N:], axis=2)
        for h, pct in enumerate(BUDGETS):
            counts = (test > ordered[:, rank(N, pct)-1, None]).sum(axis=2)
            if b < SPLITS_ALL:
                all_draws[h, b] = counts
                none_draws[h, b] = counts[NONE]
            else:
                none_draws[h, b] = counts[0]
    for h, pct in enumerate(BUDGETS):
        alpha = pct / 100
        within = (all_draws[h] * 100 <= pct * M).sum(axis=(1, 2))
        summaries.append(dict(alpha=alpha, n_splits=SPLITS_ALL,
                              within_observed=int((fixed[pct] * 100 <= pct*M).sum()),
                              within_mean=within.mean(), within_q025=np.quantile(within, .025),
                              within_q975=np.quantile(within, .975)))
        for j in [*range(len(ATTACKS)), None]:
            idx = NONE if j is None else j
            draws = none_draws[h] if j is None else all_draws[h, :, j]
            x = fixed[pct][idx].sum()
            totals = draws.sum(axis=1)
            rates = totals / (M*S)
            records.append(dict(
                alpha=alpha, attack_id=ATTACKS[idx], n_splits=len(draws),
                observed_fp=x, observed_fpr=x/(S*M), count_le=int((totals <= x).sum()),
                count_eq=int((totals == x).sum()), pct_le=100*np.mean(totals <= x),
                count_above=int((totals * 100 > M*S*pct).sum()),
                freq_above=np.mean(totals * 100 > M*S*pct),
                mean_above_seeds=np.mean((draws * 100 > M*pct).sum(axis=1)),
                fpr_mean=rates.mean(), fpr_q025=np.quantile(rates, .025),
                fpr_q975=np.quantile(rates, .975), sd_all_seed_splits=draws.std(ddof=1)/M))
    return records, summaries


def e4(clean, negative_test):
    """We assessed calibration size against the budget for unmodified negatives."""
    rng = np.random.default_rng(42)
    rows = []
    for s in range(S):
        # We counted scores strictly above the cutoff using the right insertion index.
        pooled = np.sort(negative_test[:, s].ravel())
        unmodified = np.sort(negative_test[NONE, s])
        for n in SIZES:
            # We used the same random stream for the calibration-size analysis.
            for pct in (5, 10, 1):
                k = rank(n, pct)
                subsamples = np.array([rng.choice(clean[s], size=n, replace=False)
                                       for _ in range(REPEATS)])
                cutoff = (np.sort(subsamples, axis=1)[:, k-1] if k <= n
                          else np.full(REPEATS, np.inf))
                row = dict(alpha=pct/100, seed=s, n_cal=n, rank=k,
                           infinite_threshold=k > n, repeats=REPEATS)
                for tag, scores in (("pooled", pooled), ("none", unmodified)):
                    rates = (scores.size - np.searchsorted(scores, cutoff, side="right")) / scores.size
                    row[tag + "_fpr"] = float(rates.mean())
                    row[tag + "_sd"] = float(rates.std()) if k <= n and n < N else 0.0
                row["none_abs_diff"] = abs(row["none_fpr"] - pct/100)
                rows.append(row)
    return rows


def power():
    """We computed exact binomial power for a single seed at a grid of alternative rates."""
    rows = []
    for pct in BUDGETS:
        alpha = pct / 100
        k = int(binom.isf(LEVEL, M, alpha)) + 1
        require(binom.sf(k-1, M, alpha) <= LEVEL < binom.sf(k-2, M, alpha), "Critical count")
        # We specified the alternative rates independently of the observations.
        for bp in range(0, 401, 4):
            alt = (pct * 100 + bp) / 10000
            rows.append(dict(alpha=alpha, level=LEVEL, n=M, critical_count=k,
                             true_fpr=alt, excess_pp=bp/100, power=binom.sf(k-1, M, alt)))
    return rows


def paired_order(decisions, pct):
    """We compared the two processing orders on the same prompts."""
    left = decisions[ATTACKS.index("jpeg+cropping")]
    right = decisions[ATTACKS.index("cropping+jpeg")]
    rows = []
    for label, outcome in enumerate(["fpr", "tpr"]):
        a, b = left[label], right[label]
        diff = b.astype(int) - a.astype(int)
        for seed in range(S):
            rows.append(dict(alpha=pct/100, seed=seed, metric=outcome,
                             jpeg_then_crop=a[seed].mean(), crop_then_jpeg=b[seed].mean(),
                             gained=(diff[seed] == 1).sum(), lost=(diff[seed] == -1).sum(),
                             delta_pp=100*diff[seed].mean()))
    return rows


def score_diagnostics(raw, test):
    """We measured paired shifts on test images and the full-pool Kolmogorov-Smirnov distance."""
    rows = []
    for seed in range(S):
        for j, attack in enumerate(ATTACKS):
            for label in range(2):
                a, b = test[NONE, label, seed], test[j, label, seed]
                full = raw[:, label, seed]
                rows.append(dict(
                    seed=seed, attack_id=attack, label=label, mean_test=b.mean(),
                    sd_test=b.std(ddof=1), mean_shift_test=(b-a).mean(),
                    sd_ratio_test=(b.std() / a.std()) if a.std() > 0 else None,
                    ks_test=ks_2samp(a, b, method="asymp").statistic,
                    ks_full=ks_2samp(full[NONE], full[j], method="asymp").statistic,
                    auc_test=(mannwhitneyu(test[j, 1, seed], test[j, 0, seed],
                                          method="asymptotic").statistic / M**2
                              if label == 0 else None)))
    return rows


def compute(raw, ci, ti):
    cal, test = raw[:, :, :, ci], raw[:, :, :, ti]
    clean, marked = cal[NONE]
    m1 = (clean.mean(axis=1) + marked.mean(axis=1)) / 2
    m2, j_inclusive, j_strict = np.array([youden(x, y) for x, y in zip(clean, marked)]).T
    sorted_nulls = np.sort(cal[:, 0], axis=-1)
    rng = np.random.default_rng(0)
    rates, per_seed, thresholds, tests_seed, tests_pooled = [], [], [], [], []
    failures, ranges, order, mitigation, cal_thresholds, group_rates = [], [], [], [], [], []
    fixed = {}
    base = raw[NONE, 0]
    correlations = []
    for s in range(S):
        for t in range(s+1, S):
            corr = (np.corrcoef(base[s], base[t])[0, 1]
                    if base[s].std() > 0 and base[t].std() > 0 else None)
            correlations.append(dict(seed1=s, seed2=t, pearson_none=corr))
    for pct in BUDGETS:
        alpha = pct / 100
        k = rank(N, pct)
        null_q = sorted_nulls[:, :, k-1]
        m3 = null_q[NONE]
        # We chose the auxiliary threshold on the calibration partition alone.
        mmax = null_q.max(axis=0)
        for j, attack in enumerate(ATTACKS):
            for seed in range(S):
                cal_thresholds.append(dict(seed=seed, attack_id=attack, alpha=alpha,
                                           threshold=null_q[j, seed], is_max=null_q[j, seed] == mmax[seed]))
        for method, tau in (("M1", m1), ("M2", m2), ("M3", m3), (AUX, mmax)):
            decisions = test > tau[:, None]
            if method == "M3":
                reference = decisions
                fixed[pct] = decisions[:, 0].sum(axis=2)
                st, pt = tests(decisions[:, 0], pct, rng)
                tests_seed.extend(st)
                tests_pooled.extend(pt)
                order.extend(paired_order(decisions, pct))
            if method == AUX:
                require(not np.any(decisions & ~reference), "Max-threshold nesting failed")
            fp, tp = decisions[:, 0].sum(2), decisions[:, 1].sum(2)
            exceeds = fp * 100 > pct * M
            counts = exceeds.sum(axis=0)
            for seed in range(S):
                thresholds.append(dict(seed=seed, alpha=alpha, method=method, threshold=tau[seed],
                                       rank=k if method in ("M3", AUX) else None,
                                       j_cumulative=j_inclusive[seed] if method == "M2" else None,
                                       j_strict=j_strict[seed] if method == "M2" else None))
                failures.append(dict(seed=seed, alpha=alpha, method=method, exceeded=counts[seed],
                                     fraction=counts[seed] / len(ATTACKS),
                                     conditions="|".join(np.array(ATTACKS)[exceeds[:, seed]]),
                                     max_three_stage_pp=100*fp[THREE, seed].max()/M-pct))
            ranges.append(dict(
                alpha=alpha, method=method, n_pairs=fp.size, above_seed=int(exceeds.sum()),
                within_seed=int((~exceeds).sum()), above_mean=int((fp.sum(1)*100 > S*M*pct).sum()),
                n_conditions=len(ATTACKS), count_mean=counts.mean(), count_sd=counts.std(ddof=1),
                fraction_mean=counts.mean()/len(ATTACKS), fraction_sd=counts.std(ddof=1)/len(ATTACKS),
                max_three_stage_pp=100*fp[THREE].max()/M-pct))
            for stages in (1, 2, 3):
                mask = np.array([a.count("+") + 1 == stages for a in ATTACKS])
                high, low = fp[mask].max(axis=0), tp[mask].min(axis=0)
                freq1 = (fp[mask] == high).sum(axis=1)
                freq2 = (tp[mask] == low).sum(axis=1)
                names = np.array(ATTACKS)[mask]
                group_rates.append(dict(
                    alpha=alpha, method=method, stages=stages,
                    n_pairs=int(mask.sum()*S), above_seed=int(exceeds[mask].sum()),
                    mean_max_fpr=high.mean()/M, mean_min_tpr=low.mean()/M,
                    frequent_max_fpr="|".join(names[freq1 == freq1.max()]),
                    frequent_min_tpr="|".join(names[freq2 == freq2.max()])))
            for j, attack in enumerate(ATTACKS):
                key = dict(attack_id=attack, method=method, alpha=alpha)
                for seed in range(S):
                    f, t = int(fp[j, seed]), int(tp[j, seed])
                    flo, fhi = wilson(f, M)
                    tlo, thi = wilson(t, M)
                    per_seed.append(dict(
                        **key, seed=seed, threshold=tau[seed], n_per_label=M,
                        fp=f, tp=t, fpr=f/M, tpr=t/M, fpr_lo=flo, fpr_hi=fhi, tpr_lo=tlo,
                        tpr_hi=thi, above=bool(exceeds[j, seed]), excess_pp=100*f/M-pct))
                fpr, tpr = fp[j].mean()/M, tp[j].mean()/M
                rates.append(dict(
                    **key, fpr=fpr, tpr=tpr, fpr_sd=fp[j].std(ddof=1)/M, tpr_sd=tp[j].std(ddof=1)/M,
                    above_seeds=exceeds[j].sum(), above_mean=fp[j].sum()*100 > S*M*pct,
                    excess_pp=100*fpr-pct, fpr_vs_none_pp=100*(fpr - fp[NONE].mean()/M),
                    tpr_vs_none_pp=100*(tpr - tp[NONE].mean()/M)))
                if method == AUX:
                    rf, rt = reference[j].mean(axis=(1, 2))
                    mitigation.append(dict(
                        alpha=alpha, attack_id=attack, m3_fpr=rf, max_fpr=fpr,
                        m3_tpr=rt, max_tpr=tpr, fpr_reduction_pp=100*(rf-fpr),
                        tpr_loss_pp=100*(rt-tpr)))
    splits, within = resplits(raw[:, 0], fixed)
    return dict(thresholds=thresholds, rates_seed=per_seed, rates=rates,
                tests_seed=tests_seed, tests_pooled=tests_pooled, calibration_size=e4(clean, test[:, 0]),
                failures=failures, operating_range=ranges, groups=group_rates,
                order=order, mitigation=mitigation, calibration_by_condition=cal_thresholds,
                resplits=splits, resplit_overview=within, power=power(),
                score_distributions=score_diagnostics(raw, test), correlations=correlations)


def summary(frames, hashes):
    info = dict(
        inputs=hashes, software=dict(python=platform.python_version(), numpy=np.__version__,
                                     pandas=pd.__version__, scipy=scipy.__version__),
        seed_count=S, latent_seed_count=S*(N+M), calibration_per_seed=N, test_per_label_per_seed=M,
        primary_alpha=.05, level=LEVEL, rng=dict(bootstrap=0, resplits=12345, calibration_size=42),
        rows={k: len(v) for k, v in frames.items()}, budgets=[])
    text = [
        "# ROBIN fixed-threshold score analysis", "",
        "We used M3 as our primary rule. We kept the same prompt partition across five runs "
        "and assigned a distinct initial latent seed to each prompt–run pair. We calibrated "
        "one threshold per run and budget and retained it across all 17 conditions. We "
        "resampled whole prompts for pooled tests. At each budget, we applied Holm adjustment "
        "separately to 85 individual tests and to each family of 17 pooled tests.", "",
        "| Budget | Unmodified FPR | Unmodified TPR | Exceeding observations | Exceeding means | "
        "Individual rejections | Prompt z rejections | Prompt bootstrap rejections |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines = []
    for pct in BUDGETS:
        a = pct/100
        r = frames["rates"]
        ref = r[(r.alpha == a) & (r.method == "M3")]
        one = ref[ref.attack_id == "none"].iloc[0]
        z = frames["tests_pooled"]
        t = z[z.alpha == a]
        indiv = frames["tests_seed"]
        q = indiv[indiv.alpha == a]
        order = frames["order"]
        differences = order[order.alpha == a].groupby("metric").delta_pp.mean()
        block = dict(
            alpha=a, none_fpr=float(one.fpr), none_tpr=float(one.tpr),
            above_seed=int(ref.above_seeds.sum()), above_mean=int(ref.above_mean.sum()),
            rejected_seed=int(q.p_exact_reject.sum()),
            rejected_z=t.loc[t.p_z_reject, "attack_id"].tolist(),
            rejected_boot=t.loc[t.p_boot_reject, "attack_id"].tolist(),
            invalid_pooled=t.loc[~t.valid, "attack_id"].tolist(),
            order_fpr_pp=float(differences["fpr"]), order_tpr_pp=float(differences["tpr"]))
        info["budgets"].append(block)
        text.append(f"| {pct}% | {one.fpr:.2%} | {one.tpr:.2%} | {block['above_seed']}/85 | "
                    f"{block['above_mean']}/17 | {block['rejected_seed']} | "
                    f"{len(block['rejected_z'])} | {len(block['rejected_boot'])} |")
        lines.append(f"- At {pct}%, we subtracted the JPEG-first rate from the crop-first rate and obtained "
                     f"{differences['fpr']:+.2f} percentage points for FPR and "
                     f"{differences['tpr']:+.2f} for TPR.")
        if block["invalid_pooled"]:
            lines.append(f"- At {pct}%, we observed zero variance for {', '.join(block['invalid_pooled'])}. "
                         "We conservatively retained p = 1 in both pooled families.")
    text.extend(["", "## Paired order comparison", "", *lines, "",
                 "We restrict the order contrast to the two fixed crop and JPEG sequences. "
                 "We cannot isolate order by comparing blur followed by noise with noise "
                 "followed by blur and JPEG because we also change the compression step.", "",
                 "## Statistical methods", "",
                 "- We tested whether FPR exceeded its budget. We do not infer compliance from "
                 "a nonsignificant test. We divided the sample SD of prompt means by the square "
                 "root of the number of test prompts to estimate the standard error. We divided "
                 "the sample variance of prompt hit counts by 5 p(1−p) to estimate the design "
                 "effect, using the pooled FPR for p.",
                 "- We counted ties in the centered bootstrap and in re-split percentiles. We "
                 "used the first 1,000 of 2,000 shared partitions for all 17 conditions and all "
                 "2,000 for unmodified inputs. We reused the same scores.",
                 "- We used both calibration labels for M1 and M2. For M2, we included the "
                 "current score in the rank scan and used a strict threshold for evaluation. "
                 "We fitted M3 on unmodified negatives and took the largest of the 17 negative "
                 "calibration thresholds for M3_max. We compared both rules on the same test set.",
                 "- We report proportions and use the suffix _pp for percentage points. We "
                 "grouped the control with single operations and retained all tied extremes. "
                 "We calculated pointwise 95% Wilson intervals per seed.",
                 "- We drew 100 samples without replacement at each size from each fixed "
                 "calibration pool. We report unmodified FPR separately from the average across "
                 "17 conditions. We set the cutoff to infinity for an unattainable rank.",
                 "- We calculated power for one unadjusted, one-sided exact binomial test with "
                 "500 independent negatives. We did not estimate power for the pooled tests or "
                 "for the Holm procedure.",
                 "- We verified that all recorded initial seed arguments were distinct. We "
                 "cannot establish independence or verify image generation from the CSVs alone.", ""])
    return info, "\n".join(text)


def run(root):
    root = Path(root)
    paths = [root/"main.csv", root/"plan.csv"]
    hashes = {p.name: file_hash(p) for p in paths}
    raw, ci, ti = load_data(root)
    frames = {key: pd.DataFrame(rows) for key, rows in compute(raw, ci, ti).items()}
    require(hashes == {p.name: file_hash(p) for p in paths}, "Input changed during analysis")
    info, note = summary(frames, hashes)
    out = root / "results" / "main"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for key, df in frames.items():
            df.to_csv(stage / f"{key}.csv", index=False, lineterminator="\n")
        (stage/"summary.md").write_text(note, encoding="utf-8")
        info["outputs"] = {p.name: file_hash(p) for p in sorted(stage.iterdir())}
        complete = stage / "summary.json"
        complete.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in info["outputs"]:
            (stage/name).replace(out/name)
        complete.replace(out/"summary.json")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Run folder with main.csv and plan.csv")
    args = parser.parse_args()
    print(json.dumps(run(args.root)["budgets"], indent=2))
