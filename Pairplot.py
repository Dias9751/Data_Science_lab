import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

merged_df = pd.read_csv("final_merged_dataset.csv")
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

sns.pairplot(
    merged_df[[
        "8_1_1_NY_GDP_PCAP",
        "8_5_2_OECD",
        "9_5_1_GB_XPD_RSDV",
        "9_5_2_GB_POP_SCIERD"
    ]],
    corner=True,
    diag_kind="kde"
)

plt.suptitle(
    "Pairwise Relationships Between Indicators",
    y=1.02,
    fontsize=18,
    fontweight="bold"
)

plt.show()