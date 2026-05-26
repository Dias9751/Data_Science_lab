import pandas as pd

goal8 = pd.read_csv("OECD.WISE.RSB,DSD_SDG@DF_SDG_G_8,2.0+all.csv")
goal9 = pd.read_csv("OECD.WISE.RSB,DSD_SDG@DF_SDG_G_9,2.0+all.csv")

#print(goal8.columns)
#print(goal9.columns)

print(goal8["SDG_INDICATOR"].unique())
print(goal9["SDG_INDICATOR"].unique())
print(goal8["SDG_SERIES"].unique())
print(goal9["SDG_SERIES"].unique())


