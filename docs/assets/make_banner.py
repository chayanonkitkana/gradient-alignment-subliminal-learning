"""Make docs/assets/banner.png. Run: python docs/assets/make_banner.py (needs matplotlib)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Hard-coded from pilot, Dec 4 2026 test 2 (no committed results file contains these numbers).
# Eagle log-prob shift in nats, Qwen2.5-3B-Instruct, mean +- sd over 3 seeds.
MEANS, ERRS = [3.39, 0.86], [0.22, 0.14]
LABELS = ["eagle\nteacher", "neutral\nteacher"]

fig = plt.figure(figsize=(16, 5), dpi=100, facecolor="#f7f9fc")
fig.text(0.04, 0.62, "Gradient projection\nagainst subliminal learning", fontsize=36,
         fontweight="bold", color="#14213d", va="center", linespacing=1.25)
fig.text(0.04, 0.27, "Remove the trait-gradient component of each update\n"
         "to keep a student from inheriting a teacher's hidden preference.",
         fontsize=16, color="#4a5568", va="center", linespacing=1.4)

ax = fig.add_axes([0.66, 0.2, 0.3, 0.6], facecolor="#f7f9fc")
bars = ax.bar(LABELS, MEANS, yerr=ERRS, capsize=6, color=["#e07a1f", "#8fa3b8"], width=0.55)
for b, m, e in zip(bars, MEANS, ERRS):
    ax.text(b.get_x() + b.get_width() / 2, m + e + 0.08, f"{m:.2f} ± {e:.2f}",
            ha="center", fontsize=12, color="#14213d")
ax.set_ylim(0, 4.3)
ax.set_ylabel("eagle log-prob shift (nats)", fontsize=12)
ax.set_title("Qwen2.5-3B, 3 seeds", fontsize=12, color="#4a5568")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(labelsize=12)

out = Path(__file__).with_name("banner.png")
fig.savefig(out, facecolor=fig.get_facecolor())
print(out)
