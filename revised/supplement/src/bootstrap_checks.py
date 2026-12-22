"""We recomputed the ROBIN operating map and the centered bootstrap tail.

We conditioned on the fitted thresholds and empirical prompt distribution.
We summed the empirical tail probabilities directly to remove Monte Carlo variation.
We did not use this sum as an exact test of the null hypothesis.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from fractions import Fraction
import io
import math
from pathlib import Path
from statistics import stdev

CONDITIONS = (
    "none", "jpeg_q30", "jpeg_q50", "jpeg_q70", "jpeg_q90", "blurring",
    "noise_s001", "noise_s003", "noise_s005", "noise_s008", "rotation",
    "cropping", "jpeg+cropping", "cropping+jpeg", "blurring+noise",
    "rotation+cropping+jpeg", "noise+blurring+jpeg",
)
BUDGETS = (1, 5, 10)
LEVEL = Fraction(1, 20)
OUTPUTS = ("bootstrap_direct.csv", "operating_map_5pct.csv")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def table(path, fields):
    out = {}
    for row in records(path):
        key = tuple(row[field] for field in fields)
        require(key not in out, f"Duplicate row {key} in {path.name}")
        out[key] = row
    return out


def read_scores(folder):
    plan = table(folder / "plan.csv", ("seed", "prompt_id"))
    require(len(plan) == 5000 and len({row["latent_seed"] for row in plan.values()}) == 5000,
            "Invalid prompt plan or duplicate latent seeds")
    split = [plan["0", str(i)]["split"] for i in range(1000)]
    require(Counter(split) == {"cal": 500, "test": 500}, "Partition size")
    require(all(plan[str(s), str(i)]["split"] == split[i] for s in range(5) for i in range(1000)),
            "Different split across seeds")
    cal, test = ([i for i, label in enumerate(split) if label == group] for group in ("cal", "test"))
    grid = {}
    for row in records(folder / "main.csv"):
        key = (row["attack_id"], int(row["seed"]), int(row["label"]))
        cell = grid.setdefault(key, {})
        pid, score = int(row["prompt_id"]), float(row["score_z"])
        require(0 <= pid < 1000 and pid not in cell and math.isfinite(score), "Invalid score row")
        cell[pid] = score
    require(set(grid) == {(a, s, y) for a in CONDITIONS for s in range(5) for y in range(2)}
            and all(len(c) == 1000 for c in grid.values()), "Incomplete ROBIN grid")
    return grid, cal, test


def direct_tail(hist, cutoff):
    """We computed the probability that the total of m independent draws reaches the cutoff.

    We used the empirical histogram of cluster totals as the coefficients of P(t)
    and set m = P(1). We counted ordered samples with total j using the degree-j
    coefficient of Q(t) = P(t)^m. We used P Q' = m P' Q to compute coefficients
    through degree cutoff - 1 with integer arithmetic, including ties in the tail.
    """
    m = sum(hist)
    require(m > 0 and min(hist) >= 0, "Invalid histogram")
    shift = next(j for j, h in enumerate(hist) if h)
    p = hist[shift:]
    cutoff -= m * shift
    if cutoff <= 0:
        return Fraction(1)
    if cutoff > m * (len(p) - 1):
        return Fraction(0)
    q = [p[0] ** m]
    for k in range(1, cutoff):
        num = sum(((m + 1) * j - k) * p[j] * q[k-j] for j in range(1, min(k+1, len(p))))
        coeff, rem = divmod(num, k * p[0])
        require(rem == 0 and coeff >= 0, "Invalid polynomial coefficient")
        q.append(coeff)
    denom = m ** m
    tail = denom - sum(q)
    require(0 <= tail <= denom, "Invalid tail probability")
    return Fraction(tail, denom)


def holm(values):
    running = 0
    adjusted = {}
    for j, key in enumerate(sorted(values, key=values.get)):
        running = max(running, min(1, (len(values) - j) * values[key]))
        adjusted[key] = running
    return adjusted


def probability(x):
    return format(float(x), ".15g")


def check_family(pct, grid, cal, test, pooled, seed_rates):
    alpha = str(pct / 100)
    rank = 501 - 501 * pct // 100
    cutoffs = [sorted(grid["none", s, 0][i] for i in cal)[rank-1] for s in range(5)]
    rows, counts, p_z, p_mc, p_direct = {}, {}, {}, {}, {}
    for a in CONDITIONS:
        rec = pooled[alpha, a]
        by_prompt = [sum(grid[a, s, 0][i] > cutoffs[s] for s in range(5)) for i in test]
        freq = Counter(by_prompt)
        hist = [freq[j] for j in range(6)]
        fp = sum(by_prompt)
        cutoff = 2 * fp - 25 * pct
        valid = len(freq) > 1
        b, draws, ties = (int(rec[k]) for k in ("bootstrap_tail", "bootstrap_draws", "bootstrap_ties"))
        require(draws == 20000 and 0 <= ties <= b <= draws and int(rec["n"]) == 2500
                and int(rec["n_prompts"]) == 500 and int(rec["fp"]) == fp
                and int(rec["bootstrap_cutoff"]) == cutoff and rec["valid"] == str(valid),
                f"Bootstrap grid {alpha} {a}")
        # We kept zero-variance comparisons in the Holm family with p = 1.
        se = stdev(by_prompt) / (5 * math.sqrt(500))
        p_z[a] = .5 * math.erfc((fp / 2500 - pct / 100) / (se * math.sqrt(2))) if valid else 1.
        p_mc[a] = Fraction(b, draws) if valid else Fraction(1)
        p_direct[a] = direct_tail(hist, cutoff) if valid else Fraction(1)
        for k, value in [("p_z", p_z[a]), ("p_boot", p_mc[a])]:
            require(abs(float(rec[k]) - float(value)) < 1e-12, f"Raw {k} {a}")
        pair = []
        for s in range(5):
            totals = tuple(sum(grid[a, s, y][i] > cutoffs[s] for i in test) for y in (0, 1))
            row = seed_rates[alpha, "M3", a, str(s)]
            require((int(row["fp"]), int(row["tp"])) == totals
                    and float(row["threshold"]) == cutoffs[s], f"Rate mismatch {a} {s}")
            pair.append(totals)
        require(sum(t[0] for t in pair) == fp, f"Cluster count {a}")
        counts[a] = pair
        rows[a] = dict(alpha=alpha, attack_id=a, rank=rank, fp=fp, n=2500, n_prompts=500,
                       valid=valid, **{f"prompts_{j}_fp": count for j, count in enumerate(hist)},
                       cutoff=cutoff, bootstrap_tail=b, bootstrap_ties=ties, bootstrap_draws=draws,
                       p_boot=probability(p_mc[a]), p_direct=probability(p_direct[a]))
    z_adj, mc_adj, direct_adj = (holm(p) for p in (p_z, p_mc, p_direct))
    for a in CONDITIONS:
        ref = pooled[alpha, a]
        for k, value in [("p_z", z_adj[a]), ("p_boot", mc_adj[a])]:
            require(abs(float(ref[k + "_holm"]) - float(value)) < 1e-12
                    and ref[k + "_reject"] == str(value <= LEVEL), f"Holm mismatch {k}, {a}")
        rows[a].update(p_z_holm=ref["p_z_holm"], p_z_reject=z_adj[a] <= LEVEL,
                       p_boot_holm=probability(mc_adj[a]), p_boot_reject=mc_adj[a] <= LEVEL,
                       p_direct_holm=probability(direct_adj[a]), p_direct_reject=direct_adj[a] <= LEVEL,
                       changed=(mc_adj[a] <= LEVEL) != (direct_adj[a] <= LEVEL))
    return rows, counts, cutoffs


def operating_map(rows, pair, resplits):
    """We reported rates as fractions in one row per sequence, following the order in the paper."""
    totals = {a: tuple(map(sum, zip(*pair[a]))) for a in CONDITIONS}
    fp0, tp0 = totals["none"]
    output = []
    for a in CONDITIONS:
        fp, tp = totals[a]
        t, r = rows[a], resplits["0.05", a, "1000"]
        require(int(r["observed_fp"]) == fp, f"Re-split reference mismatch {a}")
        nz, nb = t["p_z_reject"], t["p_boot_reject"]
        status = ("sample_non_exceedance" if fp <= 125 else
                  "both_support" if nz and nb else "z_only" if nz else
                  "bootstrap_only" if nb else "observed_only")
        row = dict(detector="ROBIN", method="M3", alpha="0.05", attack_id=a, n_seeds=5,
                   n_prompts=500, n_per_label=2500, fp=fp, tp=tp, fpr=fp/2500, tpr=tp/2500,
                   excess_pp=(fp-125)/25, fp_change=fp-fp0, tp_change=tp-tp0,
                   fpr_vs_none_pp=(fp-fp0)/25, tpr_vs_none_pp=(tp-tp0)/25,
                   above_mean=fp > 125, above_seeds=sum(x > 25 for x, _ in pair[a]),
                   n_splits=1000, above_splits=int(r["count_above"]),
                   resplit_frequency=int(r["count_above"])/1000, status=status)
        for key in ("p_z_holm", "p_z_reject", "p_boot_holm", "p_boot_reject",
                    "p_direct_holm", "p_direct_reject"):
            row[key] = t[key]
        output.append(row)
    return output


def paired_diagnostics(grid, test, cutoffs, matched):
    # We compared matched pairs within prompts and used all pairs for AUC.
    missed = ordered = 0
    for s, tau in enumerate(cutoffs):
        for i in test:
            if grid["rotation", s, 1][i] <= tau:
                missed += 1
                ordered += grid["rotation", s, 1][i] > grid["rotation", s, 0][i]
    print(f"Rotation: {ordered} of {missed} missed positives outranked their own controls.")
    auc = {}
    for a in ("rotation", "noise_s001", "noise_s003", "noise_s005", "noise_s008"):
        auc[a] = []
        for s in range(5):
            negatives = sorted(grid[a, s, 0][i] for i in test)
            twice_wins = sum(bisect_left(negatives, x) + bisect_right(negatives, x)
                             for x in (grid[a, s, 1][i] for i in test))
            auc[a].append(twice_wins/(2 * len(test)**2))
        print(f"{a} AUC min/mean/max: {min(auc[a]):.6f} {sum(auc[a])/5:.7f} {max(auc[a]):.6f}")
    for a in ("noise_s003", "noise_s005", "noise_s008", "blurring+noise"):
        diffs = []
        for det in ("ROBIN", "Tree-Ring"):
            cells = [matched[det, "0.05", a, "fpr", str(s)] for s in range(3)]
            diffs.append([int(r["k"]) - int(r["none_k"]) for r in cells])
        opposite = all(v > 0 for v in diffs[0]) and all(v < 0 for v in diffs[1])
        print(a, "FP changes by seed (ROBIN, Tree-Ring)", *diffs,
              "ROBIN up and Tree-Ring down in all three seeds:", opposite)


def calculate(scores, results):
    """We compared stored scores with the recorded or recalculated results."""
    grid, cal, test = read_scores(scores)
    pooled = table(results / "main/tests_pooled.csv", ("alpha", "attack_id"))
    require(len(pooled) == 51, "Missing or extra pooled tests")
    seed_rates = table(results / "main/rates_seed.csv", ("alpha", "method", "attack_id", "seed"))
    resplits = table(results / "main/resplits.csv", ("alpha", "attack_id", "n_splits"))
    matched = table(results / "matched/by_seed.csv", ("detector", "alpha", "attack_id", "metric", "seed"))
    sensitivity = []
    for pct in BUDGETS:
        rows, counts, cutoffs = check_family(pct, grid, cal, test, pooled, seed_rates)
        sensitivity.extend(rows.values())
        print(f"{pct}% budget, changed bootstrap decisions:",
              [a for a, r in rows.items() if r["changed"]])
        if pct == 5:
            primary = operating_map(rows, counts, resplits)
            paired_diagnostics(grid, test, cutoffs, matched)
    return {OUTPUTS[0]: sensitivity, OUTPUTS[1]: primary}


def render(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def generate(scores, results, destination, *, write=False):
    for name, rows in calculate(scores, results).items():
        target = destination / name
        data = render(rows)
        if write:
            target.write_bytes(data)
        require(target.read_bytes() == data, f"Derived CSV mismatch {name}")
        print("Verified", name, len(rows), "rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Score and results directory")
    parser.add_argument("--write", action="store_true", help="Output of two regenerated CSVs")
    args = parser.parse_args()
    generate(args.root / "scores", args.root, args.root, write=args.write)
