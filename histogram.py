import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

final_df = pd.read_csv("final_merged_dataset.csv")

# Professional style
sns.set_theme(style="whitegrid")

# Bigger fonts
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 18
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 11

# Better DPI
plt.rcParams["figure.dpi"] = 120

numeric_df = final_df.drop(columns=["Country"])

numeric_df.hist(
    figsize=(16,10),
    bins=25,
    edgecolor="black",
    linewidth=0.7
)

plt.suptitle(
    "Distribution of Indicators",
    fontsize=22,
    fontweight="bold"
)

plt.tight_layout()

plt.show()