import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Prefer Parquet if available for fast reads
parquet_path = Path('GSE171524_processed_data.parquet')
csv_path = Path('GSE171524_processed_data.csv')
if parquet_path.exists():
	df = pd.read_parquet(parquet_path)
else:
	df = pd.read_csv(str(csv_path), index_col=0, low_memory=False)

# --- Your step 4 code here ---

print("Mean per gene (first 5):")
print(df.mean(axis=1).head())

print("\nMean per sample (first 5):")
print(df.mean(axis=0).head())

print("\nOverall summary stats:")
print(df.stack().describe()[['mean', 'std', 'min', 'max']])

plt.figure(figsize=(6,4))
df.values.flatten()
plt.hist(df.values.flatten(), bins=60, color='skyblue', edgecolor='k')
plt.xlabel("Log normalized expression")
plt.ylabel("Frequency")
plt.title("Global expression value distribution")
plt.show()