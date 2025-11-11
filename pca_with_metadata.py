import time
import logging
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, IncrementalPCA

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# --- Load data ---
start_total = time.time()
logger.info('Starting PCA script — reading files')

# Prefer fast Parquet reads for repeated runs. If a Parquet copy of the expression
# matrix exists, read it; otherwise read the CSV once and write a Parquet copy.
expr_parquet = Path("GSE171524_processed_data.parquet")
csv_path = Path("GSE171524_processed_data.csv")
if expr_parquet.exists():
    logger.info('Found parquet %s — reading expression from parquet', expr_parquet)
    expr = pd.read_parquet(expr_parquet)
else:
    logger.info('Parquet not found — reading CSV %s (this may be slow)', csv_path)
    expr = pd.read_csv(str(csv_path), index_col=0, low_memory=False)
    # Try to write a parquet copy to speed future runs; ignore failures but log them.
    try:
        expr.to_parquet(expr_parquet)
        logger.info('Wrote parquet copy to %s', expr_parquet)
    except Exception as e:
        logger.warning('Could not write parquet copy (%s): %s', expr_parquet, e)

meta = pd.read_csv("GSE171524_lung_metaData.txt", sep='\t', low_memory=False)

# Convert expression matrix to float32 to reduce memory and speed numeric ops.
try:
    expr = expr.astype('float32', copy=False)
except Exception:
    # Fallback: convert column-by-column, coercing non-numeric to NaN
    nonnum_cols = []
    for c in expr.columns:
        try:
            expr[c] = pd.to_numeric(expr[c], errors='raise').astype('float32', copy=False)
        except Exception:
            nonnum_cols.append(c)
    if nonnum_cols:
        logger.error('Found non-numeric expression columns: %s', nonnum_cols[:10])
        raise RuntimeError(f"Found non-numeric expression columns: {nonnum_cols[:10]}{'...' if len(nonnum_cols)>10 else ''}")

# --- Filter for top variable genes ---
gene_variances = expr.var(axis=1)
top_genes = gene_variances.sort_values(ascending=False).head(500)
# Subset to top genes and transpose to samples × genes
expr_sub = expr.loc[top_genes.index].transpose()

# --- Merge meta information ---
# Ensure NAME column matches expression row index (sample IDs).
# Use join with meta indexed by NAME to avoid moving sample IDs into the data columns
if 'NAME' not in meta.columns:
    raise RuntimeError("metadata file must contain a 'NAME' column to match sample IDs")
meta2 = meta.set_index('NAME')
expr_sub = expr_sub.join(meta2, how='left')
logger.info('Merged metadata — merged shape: %s', expr_sub.shape)

# --- PCA on expression only (exclude metadata columns) ---
# Select exactly the top genes we used earlier (preserves column order)
genes = list(top_genes.index)
missing = [g for g in genes if g not in expr_sub.columns]
if missing:
    raise RuntimeError(f"Expected gene columns missing after merge: {missing[:10]}{'...' if len(missing)>10 else ''}")

import numpy as np

# X: samples × genes (numeric)
X = expr_sub[genes].copy()
# Ensure numeric; coerce non-numeric to NaN and drop affected samples
X = X.apply(pd.to_numeric, errors='coerce')
n_nonnumeric = X.isna().sum().sum()
if n_nonnumeric:
    logger.warning('%d non-numeric entries coerced to NaN; dropping rows with NaN before PCA', n_nonnumeric)
    X = X.dropna()
    expr_sub = expr_sub.loc[X.index]

# Choose PCA implementation depending on sample size to avoid slow/large SVDs
n_samples = X.shape[0]
logger.info('PCA on %d samples x %d genes', n_samples, X.shape[1])

# If sample count is very large, compute PCA on a random subsample for quick visualization.
# This avoids extremely long SVDs while still giving a representative PCA plot.
MAX_SAMPLES_FOR_PCA = 10000
if n_samples > MAX_SAMPLES_FOR_PCA:
    logger.info('Large sample count (%d) — subsampling to %d for PCA (random seed 42)', n_samples, MAX_SAMPLES_FOR_PCA)
    rng = np.random.default_rng(42)
    sampled_idx = rng.choice(X.index, size=MAX_SAMPLES_FOR_PCA, replace=False)
    X_pca = X.loc[sampled_idx]
    expr_sub_pca = expr_sub.loc[sampled_idx].copy()
    n_samples_used = MAX_SAMPLES_FOR_PCA
else:
    X_pca = X
    expr_sub_pca = expr_sub
    n_samples_used = n_samples

if n_samples_used > 20000:
    # Use IncrementalPCA to process in batches when there are many samples
    logger.info('Using IncrementalPCA (streaming) with batch_size=2000')
    ipca = IncrementalPCA(n_components=2)
    batch_size = 2000
    # partial_fit in batches on the PCA input data
    for start in range(0, n_samples_used, batch_size):
        end = min(start + batch_size, n_samples_used)
        logger.debug('partial_fit batch %d:%d', start, end)
        ipca.partial_fit(X_pca.values[start:end])
    # transform in batches and collect
    pcs = []
    for start in range(0, n_samples_used, batch_size):
        end = min(start + batch_size, n_samples_used)
        pcs.append(ipca.transform(X_pca.values[start:end]))
    pc = np.vstack(pcs)
    pca = ipca
else:
    # For moderate sample counts, randomized SVD is faster
    pca = PCA(n_components=2, svd_solver='randomized', random_state=42)
    pc = pca.fit_transform(X_pca.values)
    logger.info('PCA fit complete — explained variance ratios: %s', pca.explained_variance_ratio_)

# --- Add PCA back into the dataframe (use the PCA-input dataframe which may be a subsample) ---
expr_sub_pca["PC1"] = pc[:, 0]
expr_sub_pca["PC2"] = pc[:, 1]
logger.info('Attached PC1/PC2 to dataframe')

# --- Choose a meaningful variable for coloring ---
color_by = "group"   # try also 'disease' or 'cell_type_main'
unique_vals = expr_sub_pca[color_by].unique()[:10]
logger.info('Coloring by: %s | Unique values (first 10): %s', color_by, unique_vals)

# --- Plot with metadata coloring ---
plt.figure(figsize=(8,6))
scatter = plt.scatter(expr_sub_pca["PC1"], expr_sub_pca["PC2"],
                      c=pd.factorize(expr_sub_pca[color_by])[0],
                      cmap="tab10", s=5, alpha=0.6)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% var)")
plt.title(f"PCA colored by {color_by} (PCA on {n_samples_used} samples)")
plt.legend(handles=scatter.legend_elements()[0], 
           labels=list(unique_vals),
           title=color_by, bbox_to_anchor=(1.05, 1),
           loc='upper left')
plt.tight_layout()
logger.info('Displaying PCA plot (plt.show())')
plt.show()