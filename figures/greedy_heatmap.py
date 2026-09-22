import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(font="Liberation Serif")

DS_LAB = ["ACTIVSg70k", "Powergrid", "Dataset 1", "Lattice", "Mesh"]
SCORES = {
    "Node occlusion":       [(0.0045, 1.0), (0.0060, 1.0), (0.0055, 1.0),
                             (0.0275, 1.0), (0.307368, 1.0)],
    "Edge crossing angle":  [(0.714457, 0.992402), (0.710976, 0.984102),
                             (0.715083, 0.975594), (0.713984, 0.960624),
                             (0.720549, 0.841414)],
    "Edge length unif.":    [(0.591745, 0.986718), (0.591853, 0.988436),
                             (0.591751, 0.999999), (0.539313, 0.876311),
                             (0.593821, 0.856044)],
    "Stress":               [(0.774024, 0.824481), (0.757941, 0.821753),
                             (0.775180, 0.864369), (0.844417, 0.868459),
                             (0.886296, 0.904420)],
    "Angular resolution":   [(0.244498, 0.597618), (0.213967, 0.535187),
                             (0.249281, 0.608125), (0.149074, 0.444377),
                             (0.209398, 0.505811)],
    "Neighborhood pres.":   [(0.098868, 0.771575), (0.218295, 0.218353),
                             (0.019072, 0.019072), (0.204463, 0.515867),
                             (0.250149, 0.344787)],
}

final = pd.DataFrame([[f for _i, f in row] for row in SCORES.values()],
                     index=list(SCORES), columns=DS_LAB)
gain = pd.DataFrame([[f - i for i, f in row] for row in SCORES.values()],
                    index=list(SCORES), columns=DS_LAB)

row_order = gain.mean(axis=1).sort_values(ascending=False).index
final = final.loc[row_order]
gain = gain.loc[row_order]

labels = final.copy().astype(object)
for i in range(final.shape[0]):
    for j in range(final.shape[1]):
        labels.iloc[i, j] = f"{final.iloc[i, j]:.2f}\n(+{gain.iloc[i, j]:.3f})"

fig, ax = plt.subplots(figsize=(7.4, 4.3))
sns.heatmap(gain, annot=labels, fmt="", cmap="rocket_r", vmin=0, vmax=1, ax=ax,
            annot_kws={"fontsize": 9.5},
            cbar_kws={"label": "gain over start"})
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("greedy_heatmap.png", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote greedy_heatmap.png")
