import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", font="Liberation Serif")

DATA = [
    ("Reagraph",    400,  460_840,      0),
    ("Deck.gl",     307,  419_891,     39),
    ("Cosmos GL",   760,   45_036,      0),
    ("GraphWaGu",    80,   43_273,      0),
    ("cuGraph",  337.69,   904.27, 372.61),
]
TOOLS = [d[0] for d in DATA]
PRE   = np.array([d[1] for d in DATA], dtype=float)
LAY   = np.array([d[2] for d in DATA], dtype=float)
OTH   = np.array([d[3] for d in DATA], dtype=float)
TOTAL = PRE + LAY + OTH

fig, ax = plt.subplots(figsize=(8.6, 3.9))
y = np.arange(len(TOOLS))

ax.barh(y, PRE, color="#C9DAEC", height=0.62, label="Preprocessing")
ax.barh(y, LAY, left=PRE, color="#2E75B6", height=0.62, label="Layout")
ax.barh(y, OTH, left=PRE + LAY, color="#1F4E79", height=0.62, label="Render prep")

for i, t in enumerate(TOTAL):
    ax.text(t * 1.13, i, f"{t/1000:,.1f}s", va="center", fontsize=10.5)

ax.set_xscale("log")
ax.set_xlim(200, 3_000_000)
ax.set_xticks([1_000, 10_000, 100_000, 1_000_000])
ax.set_xticklabels(["1s", "10s", "100s", "1000s"])
ax.set_yticks(y); ax.set_yticklabels(TOOLS)
ax.set_xlabel("End-to-end runtime", fontsize=11)
ax.invert_yaxis()
ax.tick_params(labelsize=11, length=0)
ax.grid(axis="y", visible=False)
ax.legend(fontsize=9.5, frameon=False, loc="lower right")
sns.despine(left=True, bottom=True)

plt.tight_layout()
plt.savefig("baseline_comparison.png", dpi=200, bbox_inches="tight",
            facecolor="white")
print("wrote baseline_comparison.png")
for t, tot in zip(TOOLS, TOTAL):
    print(f"  {t:<11}{tot:>10,.0f} ms   {tot/1614.57:5.0f}x")
