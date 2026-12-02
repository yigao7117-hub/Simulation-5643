"""Compare distractor effects across tasks: success per condition, absolute drop and share kept relative to C0.

Usage: python scripts/compare_tasks.py <out_dir> <name>=<summary.csv> [<name>=<summary.csv> ...]
  e.g. python scripts/compare_tasks.py results/task_comparison "Task A=results/combined/summary.csv" \
           "Task B=results/task_b/run1/summary_all.csv"
Outputs: <out_dir>/summary.csv and <out_dir>/success_by_task.png
"""
import csv
import os
import sys

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
tasks = [a.split("=", 1) for a in sys.argv[2:]]
CONDS = ["C0", "C1", "C2", "C3", "C4", "C5"]

rows = []
for name, path in tasks:
    s = {r["condition"]: r for r in csv.DictReader(open(path))}
    c0 = float(s["C0"]["success_rate"])
    for c in CONDS:
        r = s[c]
        p = float(r["success_rate"])
        rows.append({"task": name, "condition": c, "episodes": r["episodes"], "successes": r["successes"],
                     "success_rate": round(p, 3), "ci95_low": round(float(r["ci95_low"]), 3),
                     "ci95_high": round(float(r["ci95_high"]), 3), "drop_vs_C0": round(c0 - p, 3),
                     "share_of_C0_kept": round(p / c0, 3)})
with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

colors = ["#4C72B0", "#DD8452", "#55A868"]
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
width = 0.8 / len(tasks)
for i, (name, _) in enumerate(tasks):
    rs = [r for r in rows if r["task"] == name]
    xs = [j + (i - (len(tasks) - 1) / 2) * width for j in range(len(CONDS))]
    ys = [r["success_rate"] for r in rs]
    err = [[y - r["ci95_low"] for y, r in zip(ys, rs)], [r["ci95_high"] - y for y, r in zip(ys, rs)]]
    ax.bar(xs, ys, width, color=colors[i % 3], label=f"{name} (n={rs[0]['episodes']} per condition)")
    ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor="#333", capsize=3, lw=1)
labels = ["C0\nnone", "C1\n+2 ordinary", "C2\n+5 ordinary", "C3\n+5 similar", "C4\n+5 cubes,\nordinary colours",
          "C5\n+5 shapes,\nsimilar colours"]
ax.set_xticks(range(len(CONDS)))
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Success rate (95% Wilson CI)")
ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "success_by_task.png"))
print("figure saved")
