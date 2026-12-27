"""Tables, figures and numbers of Section 6 from the stored results.

python make_outputs.py [--results FOLDER] [--out FOLDER]

evaluations.json contains all geometric means, also those that the paper does not show.
"""
import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullLocator

logging.getLogger("fontTools").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
OURS, PLAIN = "FIBiG", "FIBiG, theta = 0"
COMPARED = ["BiG-SAM", "Bi-FPG", "IR-VFISTA", "Malitsky"]
LABEL = {"Malitsky": "Malitsky's method", PLAIN: r"FIBiG, $\theta=0$"}
CLASSES = [("example", "Example 3.1", ("1000", "4000")), ("images", "Image restoration", ("coins", "coffee", "chelsea")), ("classification", "Classification", ("heart", "ionosphere", "digits"))]
TITLE = {"coins": "Coins", "coffee": "Coffee", "chelsea": "Cat", "heart": "Heart", "ionosphere": "Ionosphere", "digits": "Digits"}
TOLERANCES = (1e-1, 1e-2, 1e-3)
STYLE = {"BiG-SAM": ("#eda100", (0, (1, 1.2))), "Bi-FPG": ("#1baf7a", (0, (4, 1.5, 1, 1.5))), "IR-VFISTA": ("#2a78d6", (0, (5, 1.5))), "Malitsky": ("#4a3aa7", (0, (2.5, 1.2))),
         PLAIN: ("#c8501e", (0, (1.2, 1.2))), OURS: ("#c8501e", "-")}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6})


def load(folder):
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(folder).glob("*_*_*.json"))]
    return {(r["kind"], r["name"], r["seed"]): r for r in runs}


def geometric_mean(v):
    return float(np.exp(np.mean(np.log(np.asarray(v, float)))))


def evaluations(runs, kind, method, i, names=None):
    """Geometric mean of the evaluations to TOLERANCES[i] and the number of runs that do not reach it (they enter with the budget)."""
    values = [(r["results"][method]["stay"][i], r["budget"]) for (k, n, _), r in runs.items() if k == kind and (names is None or n in names)]
    return geometric_mean([b if v is None else v for v, b in values]), sum(v is None for v, _ in values), len(values)


def text(mean, missed):
    decimal = mean < 9.95 and abs(mean - round(mean)) > 1e-9            # one decimal below 10, if the mean is not an integer
    return ("$>$" if missed else "") + ("%.1f" if decimal else "%.0f") % mean


def table(runs, methods, bold_among):
    columns = [(kind, i) for kind, _, _ in CLASSES for i in range(3)]
    value = {m: [evaluations(runs, kind, m, i) for kind, i in columns] for m in methods}
    best = [min(value[m][j][0] for m in bold_among) for j in range(len(columns))]
    lines = [r"\begin{tabular}{@{}l*{9}{r}@{}}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{%s}" % t.replace("Example 3.1", r"Example~\ref{ex:L2v2}") for _, t, _ in CLASSES) + r"\\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
             "Method & " + " & ".join(["$10^{-1}$ & $10^{-2}$ & $10^{-3}$"] * 3) + r"\\", r"\midrule"]
    for m in methods:
        cells = [(r"\textbf{%s}" if v[0] == b else "%s") % text(*v[:2]) for v, b in zip(value[m], best)]
        lines.append(LABEL.get(m, m) + " & " + " & ".join(cells) + r"\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def curves(runs, kind, name, method, column=0):
    rows = [r for (k, n, _), r in runs.items() if k == kind and n == name]
    data = np.array([[row[column] for row in r["results"][method]["trace"]] for r in rows], float)
    return np.array(rows[0]["grid"]), np.exp(np.mean(np.log(np.maximum(data, 1e-300)), axis=0))


def draw(ax, runs, kind, name, xmax, ymin):
    for m in COMPARED + [PLAIN, OURS]:
        color, style = STYLE[m]
        k, e = curves(runs, kind, name, m)
        keep = (k <= xmax) & (e >= ymin / 3)
        ax.loglog(k[keep], e[keep], color=color, ls=style, lw=1.7 if m == OURS else 1.2, label=LABEL.get(m, m), zorder=3 if m == OURS else 2)
    ax.set_xlim(1, xmax)
    ax.set_ylim(ymin, None)
    ax.yaxis.set_major_locator(LogLocator(base=100 if ymin >= 1e-7 else 1000, numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("evaluations")


def figure_example(runs, out):
    fig, ax = plt.subplots(figsize=(4.9, 2.7))
    draw(ax, runs, "example", "1000", 10000, 1e-9)
    ax.set_ylabel("relative error")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), handlelength=2.6)
    fig.savefig(out / "fig_example.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def figure_panels(runs, kind, names, file, xmax, ymin):
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.25), sharey=True)
    for ax, name in zip(axes, names):
        draw(ax, runs, kind, name, xmax, ymin)
        ax.set_title(TITLE[name], fontsize=8)
    axes[0].set_ylabel("relative error")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, bbox_to_anchor=(.5, -.1), handlelength=2.4, columnspacing=1.1)
    fig.tight_layout(w_pad=.8)
    fig.savefig(file, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def figure_restored(folder, runs, out, names=("coins", "coffee")):
    """Original, data and the iterates after 20 evaluations of the first run of each image."""
    keys = [("image", "original"), ("start", "data"), ("IR_VFISTA", "IR-VFISTA"), ("Malitsky", "Malitsky's method"), ("FIBiG", "FIBiG"), ("solution", r"$x^\ast$")]
    fig, axes = plt.subplots(len(names), len(keys), figsize=(6.3, 1.27 * len(names) + .15))
    psnr = {}
    for row, name in zip(axes, names):
        with np.load(Path(folder) / ("images_%s.npz" % name)) as z:
            original = z["image"].astype(float)
            for ax, (key, title) in zip(row, keys):
                x = z[key].astype(float).reshape(original.shape)
                ax.imshow(x, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
                if key != "image":
                    psnr[name, key] = float(-10 * np.log10(np.mean((x - original) ** 2)))
                    ax.set_xlabel("%.1f dB" % psnr[name, key], fontsize=7, labelpad=2)
                if name == names[0]:
                    ax.set_title(title, fontsize=7.5)
    fig.tight_layout(pad=.3, w_pad=.35, h_pad=1.1)
    fig.savefig(out / "fig_restored.pdf", bbox_inches="tight", dpi=300, metadata={"CreationDate": None})
    plt.close(fig)
    return psnr


def summary(runs):
    """All means, the comparison with the best compared method and the effect of the multiplier step."""
    S = {"classes": {}, "single": {}}
    ratios, won, instances, first = [], 0, 0, 0
    for kind, _, names in CLASSES:
        for i, t in enumerate(TOLERANCES):
            mean = {m: evaluations(runs, kind, m, i) for m in COMPARED + [PLAIN, OURS]}
            best = min(COMPARED, key=lambda m: mean[m][0])
            ratios.append(mean[OURS][0] / mean[best][0])
            won += mean[OURS][0] <= mean[best][0]
            here = 0
            for (k, n, s), r in runs.items():
                if k == kind:
                    v = r["results"][OURS]["stay"][i]
                    others = [r["results"][m]["stay"][i] for m in COMPARED if r["results"][m]["stay"][i] is not None]
                    here += v is not None and all(v <= o for o in others)
            total = mean[OURS][2]
            instances += total
            first += here
            S["classes"]["%s %.0e" % (kind, t)] = dict({m: dict(mean=v[0], missed=v[1]) for m, v in mean.items()}, best_compared=best, first=here, instances=total)
        for n in names:
            S["single"][n] = {m: [dict(zip(("mean", "missed"), evaluations(runs, kind, m, i, (n,))[:2])) for i in range(3)] for m in COMPARED + [PLAIN, OURS]}
    nine = lambda m: geometric_mean([evaluations(runs, kind, m, i)[0] for kind, _, _ in CLASSES for i in range(3)])
    part = lambda m, kind: geometric_mean([evaluations(runs, kind, m, i)[0] for i in range(3)])
    S.update(cells_won=won, ratio=geometric_mean(ratios), instances=instances, first=first, mean_with=nine(OURS), mean_without=nine(PLAIN),
             saved=dict({kind: 1 - part(OURS, kind) / part(PLAIN, kind) for kind, _, _ in CLASSES}, all=1 - nine(OURS) / nine(PLAIN)))
    S["seconds"] = {n: {m: geometric_mean([r["results"][m]["seconds"] for (k, q, _), r in runs.items() if k == kind and q == n]) for m in COMPARED + [PLAIN, OURS]} for kind, _, names in CLASSES for n in names}
    S["quality"] = {n: dict(solution=float(np.mean([r["info"].get("psnr_solution", r["info"].get("accuracy_solution")) for (k, q, _), r in runs.items() if q == n]))) for kind, _, names in CLASSES[1:] for n in names}
    S["checks"] = {"%s_%s_%d" % k: r["checks"] for k, r in runs.items() if not all(r["checks"].values())}
    S["largest"] = dict(error_bound=max(r["info"]["error_bound"] for r in runs.values()), a4=max(r["info"]["a4"] for r in runs.values()),
                        multiplier=max(r["results"][OURS]["largest_multiplier"] for r in runs.values()))
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    base = HERE.parent / "results" if (HERE.parent / "results" / "runs").exists() else HERE.parent / "results" / "final_v3"
    ap.add_argument("--results", default=str(base / "runs" if (base / "runs").exists() else base))
    ap.add_argument("--out", default=str(base / "paper"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load(a.results)
    if not runs:
        raise SystemExit("no results in %s" % a.results)
    (out / "tab_main.tex").write_text(table(runs, COMPARED + [OURS], COMPARED + [OURS]), encoding="utf-8", newline="\n")
    (out / "tab_ablation.tex").write_text(table(runs, [PLAIN, OURS], [PLAIN, OURS]), encoding="utf-8", newline="\n")
    figure_example(runs, out)
    figure_panels(runs, "images", CLASSES[1][2], out / "fig_images.pdf", 1000, 1e-6)
    figure_panels(runs, "classification", CLASSES[2][2], out / "fig_classification.pdf", 10000, 1e-6)
    S = summary(runs)
    S["psnr_restored"] = {"%s %s" % k: v for k, v in figure_restored(a.results, runs, out).items()}
    (out / "evaluations.json").write_text(json.dumps(S, indent=1), encoding="utf-8", newline="\n")
    print("%d instances, FIBiG first in %d of 9 combinations, mean ratio to the best compared method %.2f, checks failed: %d" % (len(runs), S["cells_won"], S["ratio"], len(S["checks"])))


if __name__ == "__main__":
    main()
