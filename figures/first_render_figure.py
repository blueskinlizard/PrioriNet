import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", font="Liberation Serif")

DATA = [
    ("Dataset 1",   1258,  1778,  1643,  1561),
    ("ACTIVSg70k",  1251,  1835,  1796,  1578),
    ("Texas",       1337,  1927,  1794,  1652),
    ("Dataset 2",   5276,  3839,  2962,  2445),
    ("Dataset 3",  49888, 21120, 14586, 10700),
]
LABEL = {"Dataset 1": "Dataset 1\n43k", "ACTIVSg70k": "ACTIVSg70k\n62k",
         "Texas": "Texas\n80k", "Dataset 2": "Dataset 2\n345k",
         "Dataset 3": "Dataset 3\n2.5M"}
ORDER = [d[0] for d in DATA]
BASELINE = {d[0]: d[1] for d in DATA}

df = pd.DataFrame([
    dict(dataset=LABEL[ds], cfg=f"{ph} phases", ms=ms)
    for ds, _base, *vals in DATA
    for ph, ms in zip((2, 3, 5), vals)
])

fig, ax = plt.subplots(figsize=(9.5, 4.2))
sns.barplot(df, x="dataset", y="ms", hue="cfg", ax=ax,
            palette=["#BDD3E8", "#7BA7D4", "#1F4E79"], errorbar=None,
            estimator="mean", width=0.7)

for i, ds in enumerate(ORDER):
    b = BASELINE[ds]
    ax.plot([i - 0.42, i + 0.42], [b, b], color="#C55A11", lw=2.2, zorder=5,
            label="ForceAtlas2" if i == 0 else None)

ax.set_yscale("log")
ax.set_ylim(700, 90000)
ax.set_yticks([1000, 2000, 5000, 10000, 20000, 50000])
ax.set_yticklabels(["1s", "2s", "5s", "10s", "20s", "50s"])
ax.minorticks_off()
ax.set_xlabel(""); ax.set_ylabel("First render", fontsize=11)
ax.legend(fontsize=10, frameon=False, loc="upper left")
ax.tick_params(labelsize=10, length=0)
sns.despine(left=True, bottom=True)

plt.tight_layout()
plt.savefig("first_render.png", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote first_render.png")
