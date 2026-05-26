import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

final_df = pd.read_csv("final_merged_dataset.csv")
print(final_df.info())
print(final_df.describe())
print(final_df.isnull().sum())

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

corr = final_df.drop(columns=["Country"]).corr()

plt.figure(figsize=(12,8))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    linewidths=0.5,
    fmt=".2f",
    square=True
)

plt.title(
    "Correlation Matrix of Indicators",
    fontsize=20,
    fontweight="bold"
)

plt.xticks(rotation=45)

plt.show()