import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from pathlib import Path

# Prefer Parquet for faster load
parquet_path = Path('GSE171524_processed_data.parquet')
csv_path = Path('GSE171524_processed_data.csv')
if parquet_path.exists():
	df = pd.read_parquet(parquet_path)
else:
	df = pd.read_csv(str(csv_path), index_col=0, low_memory=False)

# --- Optionally filter for variable genes to make PCA faster ---
gene_variances = df.var(axis=1)
top_genes = gene_variances.sort_values(ascending=False).head(500)
df_sub = df.loc[top_genes.index].transpose()  # samples × genes

print("Submatrix shape:", df_sub.shape)

# --- PCA ---
pca = PCA(n_components=2, random_state=42)
pc = pca.fit_transform(df_sub)

# --- Plot the first two PCs ---
plt.figure(figsize=(6,5))
plt.scatter(pc[:,0], pc[:,1], s=1, alpha=0.5, color="teal")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% var)")
plt.title("PCA of top 500 variable genes")
plt.tight_layout()
print("Explained variance ratios:", pca.explained_variance_ratio_)
plt.show()
