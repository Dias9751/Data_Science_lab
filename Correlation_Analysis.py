from scipy.stats import pearsonr
from scipy.stats import spearmanr
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

merged_df = pd.read_csv("final_merged_dataset.csv")
# Pearson Correlation
corr, p_value = pearsonr(
    merged_df["9_5_1_GB_XPD_RSDV"],
    merged_df["8_1_1_NY_GDP_PCAP"]
)

print("Pearson correlation:", corr)
print("P-value:", p_value)

# Spearman Correlation
corr, p_value = spearmanr(
    merged_df["9_5_1_GB_XPD_RSDV"],
    merged_df["8_1_1_NY_GDP_PCAP"]
)

print("Spearman correlation:", corr)
print("P-value:", p_value)

# Full Correlation Matrix

corr_matrix = merged_df.drop(columns=["Country"]).corr()

print(corr_matrix)

# Heatmap of correlation
plt.figure(figsize=(12,8))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")

plt.show()