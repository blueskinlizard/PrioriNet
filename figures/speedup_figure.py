import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

df = pd.DataFrame([
    dict(dataset=LABEL[ds], cfg=f"{ph} phases", speedup=base / ms)
    for ds, base, *vals in DATA
    for ph, ms in zip((2, 3, 5), vals)
])

fig, ax = plt.subplots(figsize=(9.5, 4.2))
sns.barplot(df, x="dataset", y="speedup", hue="cfg", ax=ax,
            palette=["#BDD3E8", "#7BA7D4", "#1F4E79"], errorbar=None,
            estimator="mean", width=0.7)

ax.axhline(1.0, color="#C55A11", lw=1.8, ls="--", zorder=5)
ax.set_xlabel(""); ax.set_ylabel("Speedup ($\\times$)", fontsize=11)
ax.legend(fontsize=10, frameon=False, loc="upper left")
ax.tick_params(labelsize=10, length=0)
sns.despine(left=True, bottom=True)

plt.tight_layout()
plt.savefig("speedup.png", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote speedup.png")
