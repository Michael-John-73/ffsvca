"""We analyzed paired changes and calibration sensitivity for the five runs.
We used a distinct latent seed for each prompt and generation seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binom, norm

NSEED, NCAL, NTEST = 5, 500, 500
ATTACKS = (
    "none", "jpeg_q30", "jpeg_q50", "jpeg_q70", "jpeg_q90", "blurring",
    "noise_s001", "noise_s003", "noise_s005", "noise_s008", "rotation",
    "cropping", "jpeg+cropping", "cropping+jpeg", "blurring+noise",
    "rotation+cropping+jpeg", "noise+blurring+jpeg",
)
PERCENT = (1, 5, 10)
OUTCOMES = ("FPR", "TPR")
LEVEL = 0.05
Z = norm.ppf(1 - LEVEL / 2)
REPLICATES = 20_000
RNG = 87234
KEY = ["seed", "prompt_id", "attack_id", "label"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def scores(path):
    frame = read_csv(path)
    require(set(KEY + ["score_z"]) <= set(frame.columns), "Missing score fields")
    require(len(frame) == NSEED * (NCAL + NTEST) * len(ATTACKS) * 2, "Incomplete score grid")
    require(not frame.duplicated(KEY).any(), "Duplicate score records")
    require(set(frame.attack_id) == set(ATTACKS), "Unexpected condition list")
    for field, size in (("seed", NSEED), ("prompt_id", NCAL + NTEST), ("label", 2)):
        require(pd.api.types.is_integer_dtype(frame[field])
                and set(frame[field]) == set(range(size)), "Invalid " + field)
    require(pd.api.types.is_numeric_dtype(frame.score_z)
            and not pd.api.types.is_bool_dtype(frame.score_z)
            and np.isfinite(frame.score_z).all(), "Invalid scores")
    if "distance" in frame:
        require(np.allclose(frame.score_z, -frame.distance, rtol=1e-9, atol=1e-12), "Score sign")
    return frame.set_index(KEY).score_z.sort_index()


def fresh_data(root):
    directory = root/"results"/"main"
    paths = [root/"main.csv", root/"plan.csv", directory/"summary.json"]
    record = json.loads(paths[2].read_text(encoding="utf8"))
    for path in paths[:2]:
        require(record["inputs"][path.name] == sha(path), "Primary inputs changed")
    expected = {"rates_seed.csv", "thresholds.csv", "tests_pooled.csv", "order.csv", "mitigation.csv"}
    require(expected <= set(record["outputs"]), "Primary analysis incomplete")
    for name, digest in record["outputs"].items():
        require(Path(name).name == name and sha(directory/name) == digest,
                "Missing or stale primary result " + name)
    plan = read_csv(paths[1])
    require(len(plan) == NSEED * (NCAL + NTEST) and
            not plan.duplicated(["seed", "prompt_id"]).any(), "Incomplete run plan")
    for field, size in (("seed", NSEED), ("prompt_id", NCAL + NTEST)):
        require(pd.api.types.is_integer_dtype(plan[field]) and
                set(plan[field]) == set(range(size)), "Invalid plan " + field)
    require(pd.api.types.is_integer_dtype(plan.latent_seed)
            and (plan.latent_seed >= 0).all() and plan.latent_seed.nunique() == len(plan),
            "Repeated or invalid fresh latent seed")
    plan = plan.sort_values(["seed", "prompt_id"])
    latent = plan.latent_seed.to_numpy().reshape(NSEED, -1)
    split = plan.split.to_numpy().reshape(NSEED, -1)
    require((split == split[0]).all(), "Prompt partition is not shared")
    ci, ti = (np.flatnonzero(split[0] == p) for p in ("cal", "test"))
    require(len(ci) == NCAL and len(ti) == NTEST, "Calibration or test count")
    return scores(paths[0]), ci, ti, latent, paths


def expected_files(root):
    return [root/"main.csv", root/"plan.csv", root/"results"/"main"/"summary.json"]


def block(values, attack, label, indices):
    frame = values.xs((attack, label), level=("attack_id", "label")).unstack("prompt_id")
    return frame.loc[list(range(NSEED)), indices].to_numpy()


def rate_cutoffs(cal, pct):
    # We rounded upward using integer arithmetic on a grid of conditions, seeds and prompts.
    k = ((NCAL+1)*(100-pct)+99)//100
    return np.partition(cal, k-1, axis=-1)[..., k-1]


def holm(raw):
    """We included all six order tests in one Holm family, retaining zero-variance contrasts."""
    p = np.asarray(raw)
    require(len(p) == len(PERCENT)*len(OUTCOMES), "Unexpected test family")
    adjusted = np.ones(len(p))
    running = 0.0
    for rank, j in enumerate(np.argsort(p)):
        running = max(running, (len(p)-rank) * p[j])
        adjusted[j] = min(1.0, running)
    return adjusted


def contrast(first, second):
    # We paired the two decisions for each test source and seed.
    delta = second.astype(int) - first.astype(int)
    by_prompt = delta.mean(axis=0)
    mean = by_prompt.mean()
    se = by_prompt.std(ddof=1) / np.sqrt(NTEST)
    row = dict(first_rate=first.mean(), second_rate=second.mean(),
               positive_switches=int((delta == 1).sum()),
               negative_switches=int((delta == -1).sum()),
               n_seed_prompt=delta.size, n_prompts=NTEST, delta_pp=100*mean,
               se_prompt_pp=100*se, ci_lo_pp=100*(mean-Z*se) if se > 0 else None,
               ci_hi_pp=100*(mean+Z*se) if se > 0 else None)
    return row, delta


def paired_test(delta):
    mean = delta.mean()
    se = delta.mean(axis=0).std(ddof=1) / np.sqrt(NTEST)
    valid = bool(se > 0 and np.isfinite(se))
    return dict(valid=valid, se_pp=100*se if valid else None,
                lo_pp=100*(mean-Z*se) if valid else None,
                hi_pp=100*(mean+Z*se) if valid else None,
                p_two_sided=2*norm.sf(abs(mean/se)) if valid else 1.0)


def order_results(rows, deltas):
    # We shared bootstrap indices across budgets, outcomes and processing orders.
    prompt_sums = np.stack([d.sum(axis=0) for d in deltas], axis=1)
    rng = np.random.default_rng(RNG)
    values = np.empty((REPLICATES, len(rows)))
    for b in range(0, REPLICATES, 500):
        batch = min(500, REPLICATES-b)
        sel = rng.integers(0, NTEST, size=(batch, NTEST))
        values[b:b+batch] = prompt_sums[sel].sum(axis=1) * 100 / (NTEST * NSEED)
    intervals = np.quantile(values, [.025, .975], axis=0)
    tests = [paired_test(d) for d in deltas]
    adj = holm([t["p_two_sided"] for t in tests])
    for i, (row, test) in enumerate(zip(rows, tests)):
        row.update(valid=test["valid"], p_two_sided=test["p_two_sided"],
                   p_holm=adj[i], reject_holm=bool(adj[i] <= LEVEL),
                   boot_lo_pp=intervals[0,i] if test["valid"] else None,
                   boot_hi_pp=intervals[1,i] if test["valid"] else None)
    return rows


def scenarios(pct, rates):
    # We report single-seed power for true rates above alpha and
    # null rejection probabilities for true rates at or below alpha.
    k = 1 + np.arange(NTEST + 1)
    null_tail = binom.sf(k-1, NTEST, pct/100)
    critical = int(k[null_tail <= LEVEL][0])
    first_holm = int(k[null_tail <= LEVEL/(NSEED*len(ATTACKS))][0])
    cases = [("fixed_grid", "", (pct*100+bp)/10_000) for bp in range(0, 401, 4)]
    cases += [("observed_rate_scenario", a, float(r)) for a,r in zip(ATTACKS, rates)]
    rows = []
    for group, name, p in cases:
        rows.append(dict(source=group, alpha=pct/100, n=NTEST, attack_id=name,
                         true_rate_scenario=p, difference_pp=100*p-pct, alternative=p>pct/100,
                         nominal_level=LEVEL, critical=critical, actual_size=null_tail[critical-1],
                         rejection_probability=binom.sf(critical-1, NTEST, p),
                         first_holm_cutoff=first_holm,
                         first_holm_crossing_probability=binom.sf(first_holm-1, NTEST, p)))
    return rows


def analyse(values, ci, ti):
    cal = np.stack([block(values, a, 0, ci) for a in ATTACKS])
    test = np.stack([[block(values, a, y, ti) for a in ATTACKS] for y in (0,1)])
    order, deltas, effects, mitigation, thresholds, overview, power = [], [], [], [], [], [], []
    j1, j2 = ATTACKS.index("jpeg+cropping"), ATTACKS.index("cropping+jpeg")
    i1, i2 = ATTACKS.index("blurring+noise"), ATTACKS.index("noise+blurring+jpeg")
    for pct in PERCENT:
        alpha = pct/100
        q = rate_cutoffs(cal, pct)
        # We used q[0] for unmodified negatives and took the maximum over calibration quantiles.
        tau, mx = q[0], q.max(axis=0)
        for s in range(NSEED):
            most = [a for j,a in enumerate(ATTACKS) if q[j,s] == mx[s]]
            thresholds.append(dict(seed=s, alpha=alpha, m3=tau[s], max_cutoff=mx[s],
                                   maximizing_conditions="|".join(most)))
        original, guarded = test > tau[:, None], test > mx[:, None]
        require(not (guarded & ~original).any(), "Mitigation nesting")
        power.extend(scenarios(pct, original[0].mean(axis=(1,2))))
        for method, decisions in (("M3", original), ("M3_max", guarded)):
            fp = decisions[0].sum(axis=-1)
            overview.append(dict(alpha=alpha, method=method, mean_fpr=decisions[0].mean(),
                                 mean_tpr=decisions[1].mean(), max_mean_fpr=decisions[0].mean(axis=(1,2)).max(),
                                 above_seed=int((100*fp > pct*NTEST).sum()),
                                 above_mean=int((100*fp.sum(axis=1) > pct*NSEED*NTEST).sum())))
        for label, outcome in enumerate(OUTCOMES):
            dec = original[label]
            row, diff = contrast(dec[j1], dec[j2])
            order.append(dict(alpha=alpha, metric=outcome, first=ATTACKS[j1], second=ATTACKS[j2], **row))
            deltas.append(diff)
            row, _ = contrast(dec[i1], dec[i2])
            effects.append(dict(alpha=alpha, metric=outcome, kind="different_order_and_JPEG",
                                first=ATTACKS[i1], second=ATTACKS[i2], **row))
            for j, attack in enumerate(ATTACKS):
                if j != 0:
                    row, _ = contrast(dec[0], dec[j])
                    effects.append(dict(alpha=alpha, metric=outcome, kind="vs_unmodified",
                                        first="none", second=attack, **row))
                row, _ = contrast(dec[j], guarded[label,j])
                mitigation.append(dict(alpha=alpha, metric=outcome, attack_id=attack, **row))
    output = dict(
        order=order_results(order, deltas),
        descriptive=effects, mitigation=mitigation, thresholds=thresholds,
        overview=overview, power=power)
    return {name: pd.DataFrame(rows) for name,rows in output.items()}


def crosscheck(root, output):
    # We checked the raw counts independently of the primary analysis.
    ref = read_csv(root/"results"/"main"/"rates.csv")
    keys = ["alpha","attack_id"]
    for method, column in [("M3","first_rate"),("M3_max","second_rate")]:
        table = ref[ref.method==method].set_index(keys).sort_index()
        joined = output["mitigation"].pivot(index=keys, columns="metric", values=column).sort_index()
        require(table.index.equals(joined.index) and
                np.allclose(table[["fpr","tpr"]].to_numpy(), joined[["FPR","TPR"]].to_numpy(),
                            rtol=0, atol=1e-12), "Rate disagreement for "+method)
    orders = read_csv(root/"results"/"main"/"order.csv")
    check = orders.groupby(["alpha","metric"]).delta_pp.mean()
    for row in output["order"].itertuples():
        require(abs(check.loc[row.alpha,row.metric.lower()] - row.delta_pp) < 1e-12,
                "Primary paired order mismatch")


def run(root):
    root = root.resolve(strict=True)
    out = root/"results"/"secondary"
    paths = expected_files(root)
    source_hashes = {str(f.relative_to(root)): sha(f) for f in paths}
    values, ci, ti, latent, _ = fresh_data(root)
    overlap = int(np.isin(latent[:,ti], latent[:,ci]).sum())
    frames = analyse(values, ci, ti)
    crosscheck(root, frames)
    require(source_hashes == {str(f.relative_to(root)): sha(f) for f in paths},
            "Input changed during secondary analysis")
    tag = "fresh_unique_latents"
    record = dict(source=tag, inputs=source_hashes, code_sha256=sha(Path(__file__)),
                  versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
                  latent_ids=int(np.unique(latent).size), test_pairs_sharing_calibration_id=overlap,
                  n_prompt_clusters=NTEST, seed_count=NSEED, two_sided_holm_family=6,
                  bootstrap_replicates=REPLICATES, bootstrap_rng=RNG, confidence_level=1-LEVEL,
                  claims="We report exploratory pointwise intervals conditional on the fitted thresholds.",
                  order_sign="crop then JPEG minus JPEG then crop",
                  mitigation_sign="M3_max minus M3",
                  rows={k:len(v) for k,v in frames.items()})
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for key, frame in frames.items():
            frame.insert(0, "source_run", tag)
            frame.to_csv(stage/(key+".csv"), index=False, lineterminator="\n")
        record["outputs"] = {p.name:sha(p) for p in sorted(stage.iterdir())}
        manifest = stage/"manifest.json"
        manifest.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        for name in record["outputs"]:
            (stage/name).replace(out/name)
        manifest.replace(out/"manifest.json")
    print(tag, out, record["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    run(parser.parse_args().root)
