"""We compared four detectors on the same prompts and unmarked images across three seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import external as ext
else:
    import external as ext

check = ext.require
ATTACKS = ext.CONDITIONS
SEEDS = (0, 1, 2)
BUDGETS = (5, 1, 10)   # integer percentages
METRICS = ("fpr", "tpr")
N = 500
REPS = 20_000
RNG = 235906
METHODS = {
    "ROBIN": ("main.csv", 5, "ROBIN diffusion generation", "inverted latent score"),
    "Tree-Ring": ("tree.csv", 3, "Tree-Ring diffusion generation", "inverted latent score"),
    "DWT-DCT-SVD": ("matched/dwt.csv", 3, "embedding in decoded control", "64-bit accuracy"),
    "WAM-MIT": ("matched/wam.csv", 3, "embedding in decoded control", "mean presence probability"),
}
DWT_OVERLAP = ("none", "jpeg_q50", "cropping")
WAM_OVERLAP = ("none", "jpeg_q50", "noise_s003", "noise_s005", "noise_s008", "blurring+noise")
REFERENCE = {
    "DWT-DCT-SVD": ("e9.csv", ext.DWT, DWT_OVERLAP),
    "WAM-MIT": ("learned.csv", WAM_OVERLAP, WAM_OVERLAP),
}
LABELS = (
    "Unmodified", "JPEG 30", "JPEG 50", "JPEG 70", "JPEG 90", "Blur",
    "Noise 0.01", "Noise 0.03", "Noise 0.05", "Noise 0.08",
    "Rotation", "Crop", "JPEG > crop", "Crop > JPEG", "Blur > noise",
    "Rotate > crop > JPEG", "Noise > blur > JPEG",
)
SUMMARY_FILES = (
    "results/external/summary.json", "results/learned/summary.json",
    "results/external/e9.csv", "results/external/e10.csv",
    "results/external/e10_means.csv", "results/learned/wam.csv",
)
ALL_FILES = ("plan.csv", "e9.csv", "e9_meta.json", "learned.csv", "learned_meta.json",
             *(d[0] for d in METHODS.values()), *SUMMARY_FILES)


def digest_inputs(root):
    return {name: ext.sha((root/name).read_bytes()) for name in ALL_FILES}


def validate_sources(root, hashes):
    """We checked the input and summary digests for each matched comparison."""
    read = lambda f: json.loads((root/f).read_bytes())
    external = read("results/external/summary.json")
    learned = read("results/learned/summary.json")
    for file in ("plan.csv", "tree.csv", "main.csv", "e9_meta.json", "e9.csv"):
        check(external["input_sha256"][file] == hashes[file], "External input changed: " + file)
    for file in ("e9.csv", "e10.csv", "e10_means.csv"):
        check(external["output_sha256"][file] == hashes["results/external/"+file],
              "External result changed: " + file)
    check(learned["metadata_sha256"] == hashes["learned_meta.json"] and
          learned["wam_csv_sha256"] == hashes["results/learned/wam.csv"],
          "WAM reduction changed")
    for stem in ("learned", "e9"):
        check(read(stem+"_meta.json")["csv_sha256"] == hashes[stem+".csv"],
              "Seed-0 reference scores changed: " + stem)


def verify_raw(root, method, series):
    """We compared float64 representations, including the marked calibration scores."""
    ref, conditions, common = REFERENCE[method]
    saved = ext.scores_by_method(root, ref, (0,), conditions)
    rows = []
    for attack in common:
        actual = series.xs((0, attack), level=("seed", "attack_id")).sort_index()
        prior = saved.xs((0, attack), level=("seed", "attack_id")).sort_index()
        label = f"{method}, seed 0, {attack}"
        check(len(actual) == 2_000 and actual.index.equals(prior.index),
              "Raw identifier mismatch: " + label)
        equal = actual.to_numpy().view(np.uint64) == prior.to_numpy().view(np.uint64)
        if not equal.all():
            first = tuple(map(int, actual.index[np.flatnonzero(~equal)[0]]))
            raise ValueError(f"Raw score mismatch: {label}, {int((~equal).sum())} rows, "
                             f"first prompt/label {first}")
        rows.append(dict(check="float64_bits", reference=ref, detector=method,
                         attack_id=attack, rows=len(actual), status="PASS"))
    return rows


def interval(sums, rng, *, reference=False, switches=None):
    """Pointwise empirical cluster bootstrap of one rate or one paired change.

    Each of the 500 original prompt totals is an integer in [-3,3]. A
    multinomial draw of their empirical frequencies is exactly equivalent in
    distribution to drawing 500 whole prompts with replacement for this one
    statistic. This intentionally does not estimate a joint covariance.
    """
    check(sums.shape == (N,) and np.abs(sums).max() <= len(SEEDS), "Prompt totals")
    values, frequencies = np.unique(sums, return_counts=True)
    minority = N - int(frequencies.max())
    if reference:
        return None, None, "reference", minority
    if switches == 0:
        return None, None, "no_discordant_pairs", minority
    if len(values) == 1:
        return None, None, "constant_prompt_totals", minority
    weights = rng.multinomial(N, frequencies/N, size=REPS)
    totals = np.sort(weights @ values)
    # Inverse empirical CDF without interpolating between discrete counts.
    lo, hi = totals[[REPS//40 - 1, REPS*39//40 - 1]] / (N*len(SEEDS))
    if hi <= lo:
        return None, None, "collapsed_bootstrap", minority
    return lo, hi, ("sparse" if minority < 5 else "estimated"), minority


def reduce_method(method, series, cal, test, rng):
    """We computed each cutoff and decision from detector-specific scores."""
    filename, _, positive, score = METHODS[method]
    base = dict(detector=method, source=filename, positive_source=positive, score_type=score)
    unmarked = np.stack([ext.matrix(series, s, cal, "none")[:, 0] for s in SEEDS])
    matrix = np.stack([[ext.matrix(series, s, test, a) for a in ATTACKS] for s in SEEDS])
    check(matrix.shape == (3, 17, 500, 2) and unmarked.shape == (3, 500), "Matched grid")
    pooled, individual, thresholds = [], [], []
    for pct in BUDGETS:
        alpha = pct/100
        rank = N + 1 - ((N+1)*pct)//100
        tau = np.sort(unmarked, axis=1)[:, rank-1]
        ties = (unmarked == tau[:, None]).sum(axis=1)
        for s in SEEDS:
            thresholds.append({**base, "seed": s, "alpha": alpha, "n_cal": N,
                               "rank": rank, "tau": tau[s], "calibration_ties": ties[s],
                               "calibration_above": int((unmarked[s] > tau[s]).sum())})
        decisions = (matrix > tau[:, None, None, None]).astype(np.int8)
        for j, attack in enumerate(ATTACKS):
            for y, metric in enumerate(METRICS):
                key = dict(**base, alpha=alpha, attack_id=attack, metric=metric, label=y)
                hits, ref = decisions[:, j, :, y], decisions[:, 0, :, y]
                delta = hits - ref
                k, k0 = hits.sum(axis=1), ref.sum(axis=1)
                gain, loss = (delta > 0).sum(axis=1), (delta < 0).sum(axis=1)
                check(np.array_equal(k - k0, gain - loss), "Paired count mismatch")
                for s in SEEDS:
                    individual.append(dict(
                        **key, seed=s, tau=tau[s], calibration_ties=ties[s],
                        n=N, k=k[s], rate=k[s]/N, none_k=k0[s], none_rate=k0[s]/N,
                        ties=int((matrix[s, j, :, y] == tau[s]).sum()),
                        gain=gain[s], loss=loss[s], delta_none=(k[s]-k0[s])/N,
                        delta_budget=(k[s]/N-alpha) if y == 0 else None,
                    ))
                den = N * len(SEEDS)
                hit_counts = hits.sum(axis=0)
                diff_counts = delta.sum(axis=0)
                lo, hi, status, rare = interval(hit_counts, rng)
                switches = int(gain.sum()+loss.sum())
                dlo, dhi, dstatus, drare = interval(
                    diff_counts, rng, reference=(j == 0), switches=switches)
                row = dict(
                    **key, n_seeds=len(SEEDS), n_prompt_clusters=N, n=den,
                    k=k.sum(), rate=k.sum()/den, seed_sd=(k/N).std(ddof=1),
                    se_prompt=hit_counts.std(ddof=1)/(len(SEEDS)*np.sqrt(N)),
                    ci_lo=lo, ci_hi=hi, ci_status=status, nonmodal_prompts=rare,
                    none_k=k0.sum(), none_rate=k0.sum()/den, gain=gain.sum(), loss=loss.sum(),
                    discordant_prompts=int(np.any(delta != 0, axis=0).sum()),
                    delta_none=(k.sum()-k0.sum())/den,
                    delta_se_prompt=diff_counts.std(ddof=1)/(len(SEEDS)*np.sqrt(N)),
                    delta_ci_lo=dlo, delta_ci_hi=dhi, delta_ci_status=dstatus,
                    delta_nonmodal_prompts=drare,
                    delta_budget=(k.sum()/den-alpha) if y == 0 else None,
                    seeds_up=int((k > k0).sum()), seeds_down=int((k < k0).sum()),
                )
                pooled.append(row)
    return pooled, individual, thresholds


def check_overlap(root, by_seed, means):
    """We compared all shared fields for the three budgets, including ties."""
    keys = ["detector", "attack_id", "alpha", "metric"]
    audit = []
    specs = [
        ("external/e10", ("ROBIN", "Tree-Ring"), ATTACKS, SEEDS),
        ("external/e9", ("DWT-DCT-SVD",), DWT_OVERLAP, (0,)),
        ("learned/wam", ("WAM-MIT",), WAM_OVERLAP, (0,)),
        ("external/e10_means", ("ROBIN", "Tree-Ring"), ATTACKS, None),
    ]
    for file, detectors, attacks, seeds in specs:
        path = "results/" + file + ".csv"
        ref = pd.read_csv(root/path, float_precision="round_trip")
        check(set(ref.detector) == set(detectors), "Wrong detector set: " + path)
        if file == "external/e9":
            check(set(ref.attack_id) == set(ext.DWT), "Unexpected E9 conditions")
            ref = ref[ref.attack_id != "cropping_center75"]
        for method in detectors:
            lhs = by_seed if seeds else means
            lhs = lhs[(lhs.detector == method) & lhs.attack_id.isin(attacks)]
            if seeds:
                lhs = lhs[lhs.seed.isin(seeds)]
            rhs = ref[ref.detector == method]
            idx = keys + (["seed"] if seeds else [])
            lhs, rhs = [df.set_index(idx).sort_index() for df in (lhs, rhs)]
            check(lhs.index.is_unique and rhs.index.is_unique, "Duplicate overlap cells: " + path)
            count = len(attacks)*len(BUDGETS)*len(METRICS)*(len(seeds) if seeds else 1)
            check(len(lhs) == count and lhs.index.equals(rhs.index), "Bad overlap grid: " + path)
            exact = (["n", "k", "tau", "ties", "calibration_ties", "none_k", "gain", "loss"]
                     if seeds else ["n_seeds", "seeds_up", "seeds_down"])
            same = ["rate", "none_rate", "delta_none", "delta_budget" if seeds else "seed_sd"]
            for field in exact:
                check(np.array_equal(lhs[field].to_numpy(), rhs[field].to_numpy()),
                      f"Mismatch in {path} {method} {field}")
            for field in same:
                check(np.allclose(lhs[field], rhs[field], atol=1e-15, rtol=0, equal_nan=True),
                      f"Mismatch in {path} {method} {field}")
            audit.append(dict(check="aggregate", reference=path, detector=method,
                              attack_id="|".join(attacks), rows=count, status="PASS"))
    return audit


def analyze(root: Path):
    root = Path(root)
    sources = digest_inputs(root)
    validate_sources(root, sources)
    cal, test, _ = ext.read_plan(root)
    results, per_seed, cutoffs, audit = [], [], [], []
    rng = np.random.default_rng(RNG)
    for method, (filename, count, _, _) in METHODS.items():
        scores = ext.scores_by_method(root, filename, range(count), ATTACKS)
        if method in REFERENCE:
            check(scores.between(0, 1).all(), method + " invalid score range")
            if method == "DWT-DCT-SVD":
                check((scores*64 == np.rint(scores*64)).all(), "Expected 64-bit accuracy")
            audit.extend(verify_raw(root, method, scores))
        pooled, individual, thresholds = reduce_method(method, scores, cal, test, rng)
        results.extend(pooled)
        per_seed.extend(individual)
        cutoffs.extend(thresholds)
    means, by_seed, threshold = map(pd.DataFrame, (results, per_seed, cutoffs))
    check((len(means), len(by_seed), len(threshold)) == (408, 1224, 36), "Incomplete output")
    audit.extend(check_overlap(root, by_seed, means))
    raw_rows = {name: sum(row["rows"] for row in audit
                          if row["detector"] == name and row["check"] == "float64_bits")
                for name in REFERENCE}
    check(raw_rows == {"WAM-MIT": 12000, "DWT-DCT-SVD": 6000}, "Raw overlap count")
    tables = {"by_seed.csv": by_seed, "means.csv": means, "thresholds.csv": threshold,
              "validation.csv": pd.DataFrame(audit)}
    payloads = {name: ext.csv_bytes(df) for name, df in tables.items()}
    check(digest_inputs(root) == sources, "Input file changed during matched analysis")
    report = dict(
        input_sha256=sources, output_sha256={k: ext.sha(v) for k,v in payloads.items()},
        rows={k: len(v) for k,v in tables.items()},
        raw_matched_rows=raw_rows, primary_alpha=.05, budgets=[pct/100 for pct in BUDGETS],
        seeds=SEEDS, n_prompt_clusters=N, calibration_negatives_per_seed=N,
        conditions=ATTACKS, detectors=list(METHODS), score_key=list(ext.E9_KEYS),
        decision="Detector- and seed-specific unmodified M3. Positive iff score_z > tau.",
        scale="Rates and changes are fractions. k counts FP or TP according to metric, n is the denominator.",
        tree_ring="In by_seed.csv, Tree-Ring TPR rows give k true positives among 500 marked images.",
        changes="Paired difference vs unmodified for the same method, label, prompt and seed.",
        intervals="Pointwise 95% percentile bootstrap across 500 prompts, conditional on fitted "
                  "thresholds. Each prompt retains its three seeds. For paired changes it also "
                  "retains both conditions. Multinomial counts of the discrete prompt totals "
                  "suffice for each marginal interval. Percentiles use the inverse empirical CDF.",
        ci_status="Missing if reference, zero discordance, constant prompt totals or collapsed "
                  "percentiles. Sparse flags fewer than five nonmodal prompt totals.",
        bootstrap_replicates=REPS, bootstrap_seed=RNG,
        inference="Descriptive. No independent-seed assumption, detector ranking or joint intervals.",
        comparisons="Exact raw seed-0 overlap for both labels across calibration and test. "
                    "All three budgets checked in external and learned results. The auxiliary "
                    "center-75% crop has no counterpart on the common grid.",
    )
    dest = root/"results"/"matched"
    for name, payload in payloads.items():
        ext.save(dest/name, payload)
    ext.save(dest/"summary.json", ext.json_bytes(report))
    print("Verified matched comparison", report["rows"], "exact raw matches", raw_rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root.resolve(strict=True))
