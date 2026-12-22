"""We checked Tables 3, 4, 7 and 10 using stored scores and the Python standard library.

We used the recorded re-split frequencies and bootstrap tail counts. We computed
the direct tails, Holm adjustments and paired tests for photographs.
In the full analysis, we repeated the random draws.
"""
import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import stdev

CONDITIONS = (
    "none", "jpeg_q30", "jpeg_q50", "jpeg_q70", "jpeg_q90", "blurring",
    "noise_s001", "noise_s003", "noise_s005", "noise_s008", "rotation",
    "cropping", "jpeg+cropping", "cropping+jpeg", "blurring+noise",
    "rotation+cropping+jpeg", "noise+blurring+jpeg",
)
COCO = ("none", "jpeg_q50", "noise_s003", "noise_s005", "noise_s008", "blurring+noise")
LEVEL = Fraction(1, 20)


def check(value, context):
    if not value:
        raise ValueError("Check failed: " + str(context))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def index(path, *keys):
    out = {}
    for row in rows(path):
        key = tuple(row[k] for k in keys)
        check(key not in out, (path, key, "duplicate"))
        out[key] = row
    return out


def compare(x, y, what):
    check(math.isclose(float(x), float(y), rel_tol=2e-11, abs_tol=1e-14), (what, x, y))


def display(x):
    return str(Decimal(str(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def holm(values):
    adjusted = {}
    last = 0
    for i, k in enumerate(sorted(values, key=values.get)):
        last = min(1, max(last, values[k] * (len(values)-i)))
        adjusted[k] = last
    return adjusted


def split(root):
    plan = index(root/"scores/plan.csv", "seed", "prompt_id")
    check(len(plan) == 5000, "split size")
    for s in range(5):
        for i in range(1000):
            r = plan[str(s), str(i)]
            check(r["split"] == plan["0", str(i)]["split"] and
                  int(r["latent_seed"]) == 100000000 + 1000000*s + i, (s, i))
    c, t = ([i for i in range(1000) if plan["0", str(i)]["split"] == tag]
            for tag in ("cal", "test"))
    check(len(c) == len(t) == 500, "partition")
    return c, t


def grid(path, seeds):
    score = {(a, s, y): [None]*1000 for a in CONDITIONS for s in range(seeds) for y in (0, 1)}
    total = 0
    for r in rows(path):
        v = score[r["attack_id"], int(r["seed"]), int(r["label"])]
        i, z = int(r["prompt_id"]), float(r["score_z"])
        check(0 <= i < 1000 and math.isfinite(z) and v[i] is None, (path, i))
        v[i] = z
        total += 1
    check(total == len(score)*1000, (path, total))
    return score


def m3(score, cal, n, pct):
    k = 501 - (501*pct)//100
    return [sorted(score["none", s, 0][i] for i in cal)[k-1] for s in range(n)]


def test_counts(score, test, tau, a, y):
    return [sum(score[a, s, y][i] > threshold for i in test)
            for s, threshold in enumerate(tau)]


def photos(root, cutoff):
    data = index(root/"scores/coco.csv", "attack_id", "image_id")
    ids = set(json.loads((root/"inputs/coco_ids.json").read_text(encoding="utf-8-sig")))
    check(len(ids) == 1000 and len(data) == 6000, "COCO grid")
    ref = index(root/"external/e7.csv", "attack_id", "alpha")
    raw, result = {}, []
    critical = 1.96  # We used 1.96 for the reported Wilson intervals.
    for a in COCO:
        hits = {k for k in ids if float(data[a, k]["score_z"]) > cutoff}
        if a == "none":
            base = hits
        gain, loss = len(hits-base), len(base-hits)
        n, count = len(ids), len(hits)
        phat, c2 = count/n, critical**2
        center = (phat + c2/(2*n))/(1+c2/n)
        radius = critical*math.sqrt((phat*(1-phat)+c2/(4*n))/n)/(1+c2/n)
        lo, hi = center-radius, center+radius
        r = ref[a, "0.05"]
        for field, actual in {"gain": gain, "loss": loss, "k": count, "n": n, "tau": cutoff,
                              "rate": phat, "wilson_lo": lo, "wilson_hi": hi}.items():
            compare(actual, r[field], ("Table 7", a, field))
        if a in COCO[2:]:
            # We assigned equal probabilities to gains and losses under the paired null.
            d = gain+loss
            raw[a] = min(1, Fraction(2*sum(math.comb(d, k) for k in range(min(gain, loss)+1)), 2**d))
        result.append(dict(attack_id=a, n=n, fp=count, fpr_pct=f"{100*phat:.1f}",
                           wilson_lo_pct=f"{100*lo:.1f}", wilson_hi_pct=f"{100*hi:.1f}",
                           gain=gain if a != "none" else "", loss=loss if a != "none" else "",
                           p_mcnemar_two_sided=float(raw[a]) if a in raw else "",
                           p_holm_four="", p_holm_display=""))
    adj = holm(raw)
    check(len(adj) == 4, "COCO Holm family")
    for item in result:
        a = item["attack_id"]
        if a in adj:
            item.update(p_holm_four=float(adj[a]), p_holm_display=display(adj[a]))
    check([r["p_holm_display"] for r in result] == ["", "", "0.8005", "0.8005", "0.0859", "1.0000"],
          "Table 7 printed p-values")
    check([r["fp"] for r in result] == [10, 5, 6, 5, 2, 9], "Table 7 counts")
    return result


def empirical_tail(hits, boundary):
    """We convolved the integer histograms and retained totals below the boundary."""
    if boundary <= 0:
        return Fraction(1)
    freq = Counter(hits)
    coeff = [1]
    for _ in hits:
        nxt = [0]*min(boundary, len(coeff)+max(freq))
        for offset, multiplier in freq.items():
            for k in range(max(0, min(len(coeff), len(nxt)-offset))):
                nxt[k+offset] += coeff[k]*multiplier
        coeff = nxt
    denom = len(hits)**len(hits)
    return Fraction(denom-sum(coeff), denom)


def table4(root, score, cal, test):
    pooled = index(root/"main/tests_pooled.csv", "alpha", "attack_id")
    archived = index(root/"bootstrap_direct.csv", "alpha", "attack_id")
    indiv = index(root/"main/tests_seed.csv", "alpha", "attack_id", "seed")
    check(len(pooled) == len(archived) == 51 and len(indiv) == 255, "test grid")
    expected = {1: (34, 10, 3, 2, 1, 2), 5: (35, 7, 8, 4, 4, 4), 10: (39, 9, 6, 3, 3, 3)}
    summaries, diagnostics, supports = [], [], {}
    for pct in (1, 5, 10):
        alpha = str(pct/100)
        tau = m3(score, cal, 5, pct)
        single, z, mc, direct, plus, fp = {}, {}, {}, {}, {}, {}
        # We computed exact binomial tails under the specified budget for each seed.
        mass = [math.comb(500, k)*pct**k*(100-pct)**(500-k) for k in range(501)]
        for a in CONDITIONS:
            counts = test_counts(score, test, tau, a, 0)
            fp[a] = sum(counts)
            for s, k in enumerate(counts):
                single[a, s] = Fraction(sum(mass[k:]), 100**500)
                r = indiv[alpha, a, str(s)]
                check(int(r["fp"]) == k, ("test count", a, s))
                compare(single[a, s], r["p_exact"], ("binomial", a, s))
            hits = [sum(score[a, s, 0][i] > tau[s] for s in range(5)) for i in test]
            se = stdev(hits)/(5*math.sqrt(len(test)))
            r = pooled[alpha, a]
            b, B = int(r["bootstrap_tail"]), int(r["bootstrap_draws"])
            cut = 2*fp[a] - 25*pct
            check(B == 20000 and 0 <= b <= B and int(r["bootstrap_cutoff"]) == cut and
                  int(r["fp"]) == fp[a] and se > 0, ("bootstrap records", alpha, a))
            z[a] = math.erfc((fp[a]/2500-pct/100)/(se*math.sqrt(2)))/2
            mc[a] = Fraction(b, B)
            plus[a] = Fraction(b+1, B+1)
            direct[a] = empirical_tail(hits, cut)
            compare(direct[a], archived[alpha, a]["p_direct"], ("direct tail", alpha, a))
            compare(z[a], r["p_z"], ("normal tail", alpha, a))
        single_h, zh, mh, dh, ph = map(holm, (single, z, mc, direct, plus))
        for (a, s), p in single_h.items():
            compare(p, indiv[alpha, a, str(s)]["p_exact_holm"], ("binomial Holm", alpha, a, s))
        for a in CONDITIONS:
            r = archived[alpha, a]
            for method, p in (("z", zh[a]), ("boot", mh[a]), ("direct", dh[a])):
                compare(p, r[f"p_{method}_holm"], (method, alpha, a))
                check((p <= LEVEL) == (r[f"p_{method}_reject"] == "True"), (method, alpha, a))
            check((ph[a] <= LEVEL) == (mh[a] <= LEVEL), ("plus-one decision", a))
            if pct == 5:
                check((zh[a] <= LEVEL) == (mh[a] <= LEVEL), ("test disagreement", a))
                supports[a] = "Both" if zh[a] <= LEVEL else ("Neither" if fp[a] > 125 else "-")
            diagnostics.append(dict(alpha=alpha, attack_id=a, fp=fp[a], cutoff=2*fp[a]-25*pct,
                                    archived_bootstrap_tail=r["bootstrap_tail"], draws=r["bootstrap_draws"],
                                    p_z_holm=float(zh[a]), p_boot_holm=float(mh[a]), p_plus_one_holm=float(ph[a]),
                                    p_direct=float(direct[a]), p_direct_holm=float(dh[a]),
                                    changed=(mh[a] <= LEVEL) != (dh[a] <= LEVEL)))
        n_indiv = sum(int(r["fp"]) > 5*pct for (b, _, _), r in indiv.items() if b == alpha)
        n_mean = sum(k > 25*pct for k in fp.values())
        n_bin, n_z, n_mc, n_direct = (sum(p <= LEVEL for p in fam.values()) for fam in (single_h, zh, mh, dh))
        check((n_indiv, n_mean, n_bin, n_z, n_mc, n_direct) == expected[pct], ("Table 4", alpha))
        summaries.append(dict(alpha_pct=pct, above_seed=n_indiv, above_mean=n_mean, reject_binomial=n_bin,
                              reject_z=n_z, reject_bootstrap=n_mc, minimum_z_holm=display(min(zh.values())),
                              minimum_boot_holm="0*" if not min(mh.values()) else display(min(mh.values())),
                              reject_direct=n_direct, minimum_direct_holm=float(min(dh.values()))))
    check([(r["alpha"], r["attack_id"]) for r in diagnostics if r["changed"]] == [("0.01", "noise_s005")],
          "bootstrap sensitivity")
    return summaries, diagnostics, supports


def table3(root, score, cal, test, supports):
    cutoffs = {"M1": [], "M2": [], "M3": m3(score, cal, 5, 5)}
    for s in range(5):
        neg, pos = ([score["none", s, y][i] for i in cal] for y in (0, 1))
        cutoffs["M1"].append(math.fsum(neg+pos)/1000)
        # We sorted scores in descending order, placing negatives first for ties.
        pairs = [(v, -1) for v in neg] + [(v, 1) for v in pos]
        total, best = 0, -1001
        for value, step in sorted(pairs, key=lambda x: -x[0]):
            total += step
            if total > best:
                best, cutoff = total, value
        cutoffs["M2"].append(cutoff)
    rates = index(root/"main/rates_seed.csv", "alpha", "method", "attack_id", "seed")
    resplits = index(root/"main/resplits.csv", "alpha", "attack_id", "n_splits")
    result = []
    for a in CONDITIONS:
        row = {"attack_id": a}
        for method, tau in cutoffs.items():
            fp, tp = (test_counts(score, test, tau, a, y) for y in (0, 1))
            for s in range(5):
                r = rates["0.05", method, a, str(s)]
                check((int(r["fp"]), int(r["tp"])) == (fp[s], tp[s]), ("Table 3", a, method, s))
                compare(tau[s], r["threshold"], ("threshold", method, s))
            row[method+"_fpr_pct"] = f"{sum(fp)/25:.2f}"
            row[method+"_tpr_pct"] = f"{sum(tp)/25:.2f}"
        ref = resplits["0.05", a, "1000"]
        check(int(ref["observed_fp"]) == sum(fp), ("M3 resplit reference", a))
        row.update(seeds_above=sum(k > 25 for k in fp),
                   resplits_above_pct=f"{int(ref['count_above'])/10:.1f}", support=supports[a])
        result.append(row)
    check(Counter(supports.values()) == {"Both": 4, "Neither": 3, "-": 10}, "Table 3 support")
    return result


def table10(root, robin, cal, test):
    ref = index(root/"matched/by_seed.csv", "detector", "alpha", "attack_id", "seed", "metric")
    means = index(root/"matched/means.csv", "detector", "alpha", "attack_id", "metric")
    result = {a: {"attack_id": a} for a in CONDITIONS}
    for det, fn in (("ROBIN", None), ("Tree-Ring", "tree.csv"),
                    ("DWT-DCT-SVD", "matched/dwt.csv"), ("WAM-MIT", "matched/wam.csv")):
        scores = robin if fn is None else grid(root/"scores"/fn, 3)
        tau = m3(scores, cal, 3, 5)
        for a in CONDITIONS:
            for y, metric in enumerate(("fpr", "tpr")):
                counts = test_counts(scores, test, tau, a, y)
                for s, k in enumerate(counts):
                    r = ref[det, "0.05", a, str(s), metric]
                    check(int(r["k"]) == k and int(r["n"]) == 500, ("Table 10", det, s, a, metric))
                    compare(r["tau"], tau[s], ("Table 10 threshold", det, s))
                compare(means[det, "0.05", a, metric]["rate"], sum(counts)/1500, ("mean", det, a, metric))
                result[a][det+"_"+metric+"_pct"] = f"{sum(counts)/15:.2f}"
    return list(result.values())


def run(root, out):
    check(root.is_dir() and root != out and root not in out.parents, "Output directory overlaps the input directory")
    check(not out.exists() or (out.is_dir() and not any(out.iterdir())), "Output directory is nonempty or unavailable")
    cal, test = split(root)
    robin = grid(root/"scores/main.csv", 5)
    t7 = photos(root, m3(robin, cal, 5, 5)[0])
    t4, diagnostics, supports = table4(root, robin, cal, test)
    t3 = table3(root, robin, cal, test, supports)
    t10 = table10(root, robin, cal, test)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("table03.csv", t3), ("table04.csv", t4),
                       ("table04_sensitivity.csv", diagnostics), ("table07.csv", t7),
                       ("table10.csv", t10)):
        with (out/name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(f"Verified {name} ({len(data)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.root.resolve(), args.out.resolve())
    except (OSError, KeyError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
