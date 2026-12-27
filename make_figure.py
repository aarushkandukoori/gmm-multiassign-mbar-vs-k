"""Collect results/*.json into summary.json, table.md and mbar_vs_k.png / .pdf."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
runs = []
for f in sorted(glob.glob(os.path.join(HERE, "results", "*.json"))):
    r = json.load(open(f))
    if "k" in r:
        runs.append(r)


def group(n):
    out = {}
    for r in runs:
        if r["n"] == n:
            out.setdefault(r["k"], []).append(r)
    return dict(sorted(out.items()))


sweep = group(200000)
anchor = group(1000000)
by_ratio = {}
for r in runs:
    if r["n"] != 1000000:
        by_ratio.setdefault(round(r["n"] / r["k"]), {}).setdefault(r["k"], []).append(r)

rows = []
seen = set()
for r0 in sorted(runs, key=lambda r: (r["n"] != 200000, r["n"], r["k"])):
    key = (r0["n"], r0["k"])
    if key in seen:
        continue
    seen.add(key)
    rs = [r for r in runs if (r["n"], r["k"]) == key]
    def vals(stage, tau="1/K"):
        return [x[stage]["mbar"][tau] for x in rs]
    a = vals("after_em")
    rows.append({
        "n": key[0], "k": key[1], "points_per_cluster": round(key[0] / key[1], 1), "seeds": len(rs),
        "mbar_warm_start_1/K": round(float(np.mean(vals("warm_start_before_em"))), 3),
        "mbar_after_em_1/K_mean": round(float(np.mean(a)), 3),
        "mbar_after_em_1/K_min": round(float(np.min(a)), 3),
        "mbar_after_em_1/K_max": round(float(np.max(a)), 3),
        "mbar_after_em_0.5/K": round(float(np.mean(vals("after_em", "0.5/K"))), 3),
        "mbar_after_em_2/K": round(float(np.mean(vals("after_em", "2/K"))), 3),
        "median_sigma2_after_em": round(float(np.mean([x["after_em"]["median_sigma2"] for x in rs])), 1),
        "seconds_per_run": round(float(np.mean([x["seconds"] for x in rs])), 0),
    })
json.dump(rows, open(os.path.join(HERE, "summary.json"), "w"), indent=2)

with open(os.path.join(HERE, "table.md"), "w") as f:
    f.write("| N | K | points/cluster | seeds | m-bar warm start (1/K) | m-bar after EM (1/K), mean [min, max] | after EM, 0.5/K | after EM, 2/K |\n")
    f.write("|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['n']:,} | {r['k']} | {r['points_per_cluster']} | {r['seeds']} | {r['mbar_warm_start_1/K']:.3f} | "
                f"{r['mbar_after_em_1/K_mean']:.3f} [{r['mbar_after_em_1/K_min']:.3f}, {r['mbar_after_em_1/K_max']:.3f}] | "
                f"{r['mbar_after_em_0.5/K']:.3f} | {r['mbar_after_em_2/K']:.3f} |\n")

# Okabe-Ito colorblind-safe colors
BLUE, ORANGE, GREEN, BLACK, PURPLE = "#0072B2", "#E69F00", "#009E73", "#000000", "#CC79A7"
mean = lambda rs, st="after_em": float(np.mean([r[st]["mbar"]["1/K"] for r in rs]))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
ks = list(sweep)
for k in ks:
    for r in sweep[k]:
        ax.scatter(k, r["after_em"]["mbar"]["1/K"], s=12, color=BLUE, alpha=0.6, zorder=3)
ax.plot(ks, [mean(sweep[k]) for k in ks], color=BLUE, marker="o", label="after EM, N = 200k")
ax.plot(ks, [mean(sweep[k], "warm_start_before_em") for k in ks], color=ORANGE, marker="s",
        linestyle="--", label="k-means warm start only, N = 200k")
for k, rs in anchor.items():
    ax.scatter(k, mean(rs), marker="D", s=36, color=GREEN, zorder=4, label="after EM, full SIFT1M")
ax.scatter(1024, 1.49, marker="*", s=100, color=BLACK, zorder=5, label="paper (Flash-GMM, SIFT1M)")
ax.set_title("(a) fixed N = 200k", fontsize=9)
ax.set_ylabel("m-bar (lists per vector, tau = 1/K)")
for b, color in ((49, PURPLE), (195, BLUE)):
    g = dict(sorted(by_ratio.get(b, {}).items()))
    if len(g) > 1:
        bx.plot(list(g), [mean(v) for v in g.values()], marker="o", color=color, label=f"about {b} points per cluster")
        for k, v in g.items():
            for r in v:
                bx.scatter(k, r["after_em"]["mbar"]["1/K"], s=12, color=color, alpha=0.6)
bx.set_title("(b) fixed points per cluster (N/K)", fontsize=9)
for a_ in (ax, bx):
    a_.set_xscale("log", base=2)
    a_.set_xticks(ks)
    a_.set_xticklabels([str(k) for k in ks])
    a_.set_xlabel("number of clusters K")
    a_.grid(alpha=0.3)
    a_.legend(fontsize=6.5, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "mbar_vs_k.png"), dpi=200)
fig.savefig(os.path.join(HERE, "mbar_vs_k.pdf"))
print(open(os.path.join(HERE, "table.md")).read())
