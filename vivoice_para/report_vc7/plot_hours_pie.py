"""Pie chart of VC7's audio hours per inserted tag (row durations from headers.jsonl, dataset_metrics.py)
-> D:/Code/Datascience/para_tts/report/figures/vc7_hours_by_tag_pie.png (copy of report/plot_hours_pie.py, 7 classes)"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = Path("D:/Code/Datascience/para_tts/report/figures/vc7_hours_by_tag_pie.png")
CLASSES = [("breathing", "Breathing"), ("laughter", "Laughter"), ("sigh", "Sigh"), ("cough", "Cough"),
           ("throatclearing", "Throat clearing"), ("sneeze", "Sneeze"), ("sniff", "Sniff")]
# seven slots of the default categorical palette, ordered so that every adjacent wedge pair, including the
# wrap-around pair, passes the CVD and normal-vision checks (validate_palette.js); every wedge is direct-labelled
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e87ba4", "#008300"]
INK, MUTED, SURFACE = "#1f1f1e", "#5f5e5a", "#ffffff"

heads = [json.loads(line) for line in (HERE / "headers.jsonl").read_text(encoding="utf-8").splitlines() if line]
hours = [sum(h["row_s"] for h in heads if h["tag"] == c) / 3600 for c, _ in CLASSES]
total = sum(hours)

fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=200)
wedges, _ = ax.pie(hours, colors=COLORS, startangle=90, counterclock=False,
                   wedgeprops={"edgecolor": SURFACE, "linewidth": 2})
for w, (_, name), h in zip(wedges, CLASSES, hours):
    ang = (w.theta1 + w.theta2) / 2
    x, y = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    ax.annotate(f"{name}\n{h:.1f} h ({100 * h / total:.0f}%)", xy=(0.98 * x, 0.98 * y), xytext=(1.32 * x, 1.22 * y),
                ha="left" if x >= 0 else "right", va="center", fontsize=9.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
ax.set_title(f"Audio hours by inserted tag (VC7, {total:.1f} h)", fontsize=11, color=INK, pad=14)
ax.set_aspect("equal")
fig.patch.set_facecolor(SURFACE)
fig.tight_layout()
fig.savefig(OUT, facecolor=SURFACE)
fig.savefig(HERE / "figures" / "hours_by_tag_pie.png", facecolor=SURFACE)
print(OUT, [round(h, 2) for h in hours], round(total, 2))
