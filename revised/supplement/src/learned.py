"""We tabulated the seed-0 WAM-MIT scores at three false-positive rate budgets."""
import pandas as pd

if __package__:
    from . import external as ext
else:
    import external as ext

check = ext.require
CONDITIONS = ("none", "jpeg_q50", "noise_s003", "noise_s005", "noise_s008", "blurring+noise")


def summarize(scores, cal, test):
    neg = ext.matrix(scores, 0, cal, "none")[:,0]
    base = ext.matrix(scores, 0, test, "none")
    rows = []
    for alpha in ext.BUDGETS:
        tau = ext.m3(neg, alpha)
        for name in CONDITIONS:
            z = ext.matrix(scores, 0, test, name)
            for y, metric in enumerate(("fpr", "tpr")):
                rows.append({"detector": "WAM-MIT", "seed": 0, "attack_id": name,
                             "calibration_ties": int((neg == tau).sum()),
                             **ext.rate_stats(z[:,y], base[:,y], tau, alpha, metric)})
    report = pd.DataFrame(rows)
    check((report.k - report.none_k == report.gain - report.loss).all(), "Paired counts disagree")
    return report
