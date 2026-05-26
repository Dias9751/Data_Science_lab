import statsmodels.api as sm
import pandas as pd

merged_df = pd.read_csv("final_merged_dataset.csv")

X = merged_df["9_5_1_GB_XPD_RSDV"]

y = merged_df["8_1_1_NY_GDP_PCAP"]

X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

print(model.summary())