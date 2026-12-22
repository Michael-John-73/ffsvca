"""We plotted the operating points for five seeds from the recalculated rates."""
from __future__ import annotations

from pathlib import Path
import json
import hashlib
import math
import numpy as np
import pandas as pd

LEVELS = (0.01, 0.05, 0.10)
NAMES = {
    "none": "Unmodified",
    "jpeg_q30": "JPEG 30", "jpeg_q50": "JPEG 50", "jpeg_q70": "JPEG 70", "jpeg_q90": "JPEG 90",
    "blurring": "Blur",
    "noise_s001": "Noise 0.01", "noise_s003": "Noise 0.03", "noise_s005": "Noise 0.05",
    "noise_s008": "Noise 0.08", "rotation": "Rotation", "cropping": "Crop",
    "jpeg+cropping": "JPEG → crop", "cropping+jpeg": "Crop → JPEG",
    "blurring+noise": "Blur → noise", "rotation+cropping+jpeg": "Rotate → crop → JPEG",
    "noise+blurring+jpeg": "Noise → blur → JPEG",
}
P = .05


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(ok, message):
    if not ok:
        raise ValueError(message)


class Results:
    def __init__(self, root):
        root = Path(root)
        out = root/"results"
        p = out/"main"
        s = out/"secondary"
        main = json.loads((p/"summary.json").read_text(encoding="utf8"))
        sec = json.loads((s/"manifest.json").read_text(encoding="utf8"))
        sec["inputs"] = {k.replace(chr(92), "/"): v for k,v in sec["inputs"].items()}
        checked(sec["source"] == "fresh_unique_latents" and main["latent_seed_count"] == 5000
                and sec["test_pairs_sharing_calibration_id"] == 0 and main["primary_alpha"] == P,
                "Expected the completed study with unique latent seeds")
        checked(sec["inputs"]["results/main/summary.json"] == digest(p/"summary.json"),
                "Primary and secondary analyses do not match")
        for file in ("main.csv", "plan.csv"):
            checked(main["inputs"][file] == sec["inputs"][file] == digest(root/file),
                    "Input score or partition change since analysis")
        tables = [
            (p, main, ("rates", "rates_seed", "thresholds", "tests_seed", "tests_pooled",
                       "calibration_size", "resplits", "resplit_overview", "operating_range",
                       "score_distributions", "correlations", "failures", "groups")),
            (s, sec, ("order", "overview", "power", "mitigation"))]
        for base, record, tableset in tables:
            for name in tableset:
                filename = name+".csv"
                checked(digest(base/filename) == record["outputs"][filename],
                        "Unexpected result hash for " + filename)
                frame = pd.read_csv(base/filename, float_precision="round_trip")
                checked(len(frame) == record["rows"][name], "Missing rows in " + filename)
                setattr(self, name, frame)
        checked(set(self.rates.attack_id) == set(NAMES) and len(self.tests_pooled) == 51
                and len(self.tests_seed) == 255 and len(self.order) == 6,
                "Missing conditions or tests")
        self.r = self.rates.set_index(["method", "alpha", "attack_id"]).sort_index()
        self.t = self.tests_pooled.set_index(["alpha", "attack_id"]).sort_index()
        self.b = self.operating_range.set_index(["method", "alpha"]).sort_index()
        self.x = self.resplits.set_index(["alpha", "attack_id", "n_splits"]).sort_index()
        self.o = self.order.set_index(["alpha", "metric"]).sort_index()
        self.mean = self.overview.set_index(["method", "alpha"]).sort_index()
        self.primary = self.r.loc["M3", P].loc[list(NAMES)]
        self.top = self.primary.fpr.idxmax()
        self.clean = self.primary.loc["none"]

    def tests(self, alpha):
        return self.t.loc[alpha].loc[list(NAMES)]

    def seed_tests(self, alpha):
        return self.tests_seed[self.tests_seed.alpha == alpha]


def figure(d, path):
    # We plotted exact rates on separate axes and marked the seed ranges with horizontal lines.
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    navy, blue, teal, rust = "#192F47", "#1F5A88", "#087267", "#A03C17"
    sub = d.rates_seed.query("alpha == 0.05 and method == 'M3'")
    table = {k: sub.pivot(index="attack_id", columns="seed", values=k).loc[list(NAMES)] * 100
             for k in ("fpr", "tpr")}
    upper = max(6.0, float(table["fpr"].to_numpy().max())*1.04)
    step = next(v for v in (1,2,3,5,10,20) if upper/v <= 7)
    upper = min(100, math.ceil(upper/step)*step)
    with mpl.rc_context({"font.family":"DejaVu Sans", "font.size":8, "pdf.fonttype":42,
                         "pdf.compression":6, "text.color":navy, "axes.unicode_minus":False}):
        fig = Figure(figsize=(7.12, 3.91), facecolor="white")
        FigureCanvasPdf(fig)
        frame = fig.add_axes([.006,.075,.988,.817])
        frame.set(xlim=(0,1),ylim=(16.65,-.65))
        frame.set_axis_off()
        for row,(a,title) in enumerate(NAMES.items()):
            if row in (0,5,10,11):
                frame.axhspan(row-.47,row+.47,color="#EFF4F8",lw=0)
            frame.text(.002,row,title,ha="left",va="center",fontsize=7.65,
                       fontweight="bold" if row == 0 else "normal")
        for row in (.5,4.5,5.5,9.5,11.5,14.5):
            frame.axhline(row,color="#C9D4DF",lw=.55)
        frame.text(.002,-1.97,"Condition",weight="bold",fontsize=8.7,va="center")
        for metric,left,right,color,title,high in [
            ("fpr", .267,.522,blue,"False-positive rate (%)",upper),
            ("tpr", .666,.918,teal,"True-positive rate (%)",100)]:
            ax = fig.add_axes([.006+left*.988,.075,(right-left)*.988,.817],facecolor="none")
            ax.set(xlim=(-.028*high,1.028*high),ylim=(16.65,-.65),yticks=[])
            ax.set_xticks(np.arange(0,high+.01,step if metric=="fpr" else 20))
            ax.tick_params(axis="x", pad=2, labelsize=7, colors="#384C60",length=2, width=.5)
            for side,spine in ax.spines.items():
                spine.set_visible(side=="bottom")
                spine.set_color("#AEBBC7")
                spine.set_linewidth(.6)
            ax.grid(axis="x",color="#DCE3E9",lw=.45)
            ax.set_axisbelow(True)
            frame.text(left,-1.97,title,weight="bold",fontsize=8.35,va="center",color=color)
            frame.text(right+.071,-1.97,"Mean",ha="right",weight="bold",fontsize=7.7,va="center")
            if metric=="fpr":
                ax.axvline(5, ls=(0,(3,2)),lw=.9,color=rust)
                ax.text(5,1.012,"5%",color=rust,fontsize=7,va="bottom",ha="center",transform=ax.get_xaxis_transform())
            for row,values in enumerate(table[metric].to_numpy()):
                rate = values.mean()
                above = metric=="fpr" and bool(d.primary.iloc[row].above_mean)
                ink = rust if above else color
                ax.plot([values.min(),values.max()],[row,row],color="#788FA0",lw=1.25,zorder=1)
                ax.scatter(values,np.full(5,row),s=7.5,color="#788FA0",lw=0,zorder=2)
                ax.scatter([rate],[row],s=22,marker="D" if above else "o",color=ink,
                           edgecolor="white",lw=.5,zorder=3)
                frame.text(right+.071,row,f"{rate:.2f}",ha="right",va="center",
                           fontsize=7.5,color=ink,weight="bold" if above else "normal")
        fig.savefig(path,format="pdf",metadata={"CreationDate":None, "ModDate":None,
                                              "Title":"ROBIN operating range at the 5% FPR budget"})
