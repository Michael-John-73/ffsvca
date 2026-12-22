"""We plotted regeneration rates and paired intervals from stored scores."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

INK = "#192F47"
STRENGTHS = ("0.2", "0.3", "0.5")


def percent(x, places=1, signed=False):
    # We removed floating-point roundoff before rounding interval endpoints.
    value = (100 * Decimal(x)).quantize(Decimal("1e-10"), rounding=ROUND_HALF_UP)
    value = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    if value.is_zero():
        return str(abs(value))
    return ("+" if signed and value > 0 else "") + str(value).replace("-", "−")


def summaries(root):
    records = {}
    with (root / "external" / "e8.csv").open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            if row["seed"] != "all" or Decimal(row["alpha"]) != Decimal("0.05"):
                continue
            key = row["metric"], row["strength"]
            counts = tuple(int(row[c]) for c in ("n_prompt_clusters", "n_source_images", "n_draws"))
            if key in records or counts != (200, 600, 1200):
                raise ValueError(f"Unexpected regeneration row: {key}, {counts}")
            source = int(row["none_hits"]) / counts[1]
            rate = int(row["draw_hits"]) / counts[2]
            for col, expected in (("none_rate", source), ("rate", rate), ("delta_none", rate - source)):
                if abs(float(row[col]) - expected) > 1e-12:
                    raise ValueError(f"Inconsistent {col} for {key}")
            records[key] = row
    if set(records) != {(m, s) for m in ("fpr", "tpr") for s in STRENGTHS}:
        raise ValueError("Unexpected 5% regeneration grid")
    for m in ("fpr", "tpr"):
        for field in ("none_hits", "none_rate", "none_ci_lo", "none_ci_hi"):
            if len({Decimal(records[m, s][field]) for s in STRENGTHS}) != 1:
                raise ValueError(f"Inconsistent source {m} across regeneration strengths")
    return records


def render(root, output):
    records = summaries(root)
    panels = (("fpr", "Control FPR (%)", "#1F5A88", .103, 20),
              ("tpr", "TPR (%)", "#087267", .565, 100))
    fig = Figure(figsize=(7.1, 2.13))
    fig.text(.094, .88, "Strength", ha="right", color=INK, weight="bold")
    for metric, title, color, left, upper in panels:
        ax = fig.add_axes((left, .145, .178, .69))
        labels = ["Source", *STRENGTHS] if metric == "fpr" else [""] * 4
        ax.set(xlim=(-.02 * upper, upper * 1.02), ylim=(3.52, -.52),
               xticks=range(0, upper + 1, upper // 4))
        ax.set_yticks(range(4), labels=labels)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.42, color="#C6D0D8")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=3, colors=INK)
        if metric == "fpr":
            ax.axvline(5, color="#54626B", linestyle=(0, (3, 2)), lw=.95, zorder=1)
        ax.set_title(title, color=color, weight="bold", pad=7.1)
        fig.text(left + .192, .88, "Rate and change [95% CI]", color=INK,
                 weight="bold", fontsize=7.55)
        for i, strength in enumerate((None, *STRENGTHS)):
            row = records[metric, strength or STRENGTHS[0]]
            prefix = "none_" if i == 0 else ""
            v, lo, hi = [row[prefix + key] for key in ("rate", "ci_lo", "ci_hi")]
            value, low, high = [100 * float(x) for x in (v, lo, hi)]
            if not 0 <= low <= value <= high <= upper:
                raise ValueError(f"Invalid panel limits: {metric}, {strength}")
            if i == 0 and metric == "tpr":
                # We detected all marked source images in every prompt resample.
                # We omitted the whisker because the resampled rates were identical.
                if low != high or row["none_hits"] != row["n_source_images"]:
                    raise ValueError("Expected a constant, fully detected source sample")
                label = f"{percent(v)}% ({row['none_hits']}/{row['n_source_images']})"
                ax.plot(value, i, "D", markersize=4.5, markerfacecolor="white",
                        markeredgecolor=color, markeredgewidth=1.2, clip_on=False)
            else:
                ax.hlines(i, low, high, color=color, linewidth=1.4)
                ax.vlines([low, high], i-.10, i+.10, color=color, linewidth=.9)
                ax.plot(value, i, "o", color=color, markersize=4.5, clip_on=False)
                label = f"{percent(v)} [{percent(lo)}, {percent(hi)}]"
            ax.text(1.08, i-.20, label, transform=ax.get_yaxis_transform(),
                    ha="left", va="center", color=INK)
            delta = "Reference"
            if i:
                change, a, b = [percent(row[k], places=2, signed=True)
                                for k in ("delta_none", "delta_ci_lo", "delta_ci_hi")]
                delta = f"Δ {change} [{a}, {b}]"
            ax.text(1.08, i+.18, delta, transform=ax.get_yaxis_transform(),
                    ha="left", va="center", color=color, fontsize=7.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", bbox_inches=None,
                metadata={"CreationDate": None, "ModDate": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Score analysis folder")
    parser.add_argument("--output", type=Path, required=True, help="Destination PDF")
    args = parser.parse_args()
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "axes.titlesize": 8.5, "savefig.bbox": None}):
        render(args.root, args.output)


if __name__ == "__main__":
    main()
