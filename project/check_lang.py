import pandas as pd
t = pd.read_parquet(r"data\processed\tweets.parquet")
print(t["lang"].value_counts(normalize=True).head(5).round(3))