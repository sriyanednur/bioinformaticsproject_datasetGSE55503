import logging
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import umap.umap_ as umap   # pip install umap-learn

# Basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# --- Load expression and metadata (prefer parquet, fallback to CSV/TSV) ---
expr_path_parquet = Path('GSE171524_processed_data.parquet')
expr_path_csv = Path('GSE171524_processed_data.csv')
meta_path_parquet = Path('metadata.parquet')
meta_path_tsv = Path('GSE171524_lung_metaData.txt')

logger.info('Loading expression data')
if expr_path_parquet.exists():
    expr = pd.read_parquet(expr_path_parquet)
    logger.info('Read expression from %s', expr_path_parquet)
elif expr_path_csv.exists():
    expr = pd.read_csv(expr_path_csv, index_col=0)
    logger.info('Read expression from %s', expr_path_csv)
else:
    raise FileNotFoundError('No expression data found (looked for parquet or CSV)')

logger.info('Loading metadata')
if meta_path_parquet.exists():
    meta = pd.read_parquet(meta_path_parquet)
    logger.info('Read metadata from %s', meta_path_parquet)
elif meta_path_tsv.exists():
    meta = pd.read_csv(meta_path_tsv, sep='\t')
    logger.info('Read metadata from %s', meta_path_tsv)
else:
    logger.warning('No metadata parquet or TSV found. Continuing with empty metadata.')
    meta = pd.DataFrame(index=expr.index)

logger.info('Expression shape: %s', expr.shape)
logger.info('Metadata shape: %s', meta.shape)

# Ensure expression is samples x genes (rows = samples)
# Heuristic: if rows << cols, it's likely genes x samples; transpose in that case.
rows, cols = expr.shape
if rows < cols:
    logger.info('Transposing expression matrix so rows = samples, cols = genes')
    expr = expr.transpose()

# Now expr should be samples x genes
rows, cols = expr.shape
logger.info('Post-orientation expression shape (samples x genes): %s', expr.shape)

# --- Use top variable genes to reduce noise ---
gene_variances = expr.var(axis=0)  # variance across samples for each gene
num_genes = min(500, cols)
top_genes = gene_variances.nlargest(num_genes).index
expr_sub = expr[top_genes]

# Align metadata: try to index by sample ID column 'NAME' if present
if 'NAME' in meta.columns:
    meta2 = meta.set_index('NAME')
else:
    meta2 = meta.copy()

# Reindex metadata to match expr rows (samples). If names differ, preserve expr index.
meta_aligned = meta2.reindex(expr_sub.index)

# --- Optionally subsample large sample counts for UMAP visualization ---
n_samples = expr_sub.shape[0]
MAX_SAMPLES = 10000
if n_samples > MAX_SAMPLES:
    logger.info('Large sample count (%d) — subsampling to %d for UMAP', n_samples, MAX_SAMPLES)
    rng = np.random.default_rng(42)
    sampled_idx = rng.choice(expr_sub.index, size=MAX_SAMPLES, replace=False)
    expr_for_dr = expr_sub.loc[sampled_idx]
    meta_for_plot = meta_aligned.loc[sampled_idx]
else:
    expr_for_dr = expr_sub
    meta_for_plot = meta_aligned

# --- PCA first (for denoising) ---
n_components_pca = min(50, expr_for_dr.shape[1], expr_for_dr.shape[0]-1)
logger.info('Running PCA (n_components=%d) on data shape %s', n_components_pca, expr_for_dr.shape)
pca = PCA(n_components=n_components_pca, random_state=42)
X_pca = pca.fit_transform(expr_for_dr)

# --- UMAP embedding ---
logger.info('Running UMAP on PCA output shape %s', X_pca.shape)
reducer = umap.UMAP(
    n_neighbors=20,
    min_dist=0.1,
    n_components=2,
    metric='euclidean',
    random_state=42
)
X_umap = reducer.fit_transform(X_pca)

# --- Clustering with KMeans ---
logger.info('Running KMeans clustering on UMAP embedding')
kmeans = KMeans(n_clusters=6, random_state=42)
clusters = kmeans.fit_predict(X_umap)

# --- Attach results to metadata for the (possibly subsampled) samples ---
meta_out = meta_for_plot.copy()
meta_out['UMAP1'] = X_umap[:, 0]
meta_out['UMAP2'] = X_umap[:, 1]
meta_out['cluster'] = clusters

# Save UMAP + cluster results for downstream plotting/analysis
try:
    meta_out[['UMAP1', 'UMAP2', 'cluster']].to_parquet('umap_clusters.parquet')
    logger.info('Wrote umap_clusters.parquet with UMAP coordinates and cluster labels')
except Exception as e:
    logger.warning('Could not write umap_clusters.parquet: %s', e)

# --- Plot UMAP colored by cluster ---
plt.figure(figsize=(8,6))
plt.scatter(meta_out['UMAP1'], meta_out['UMAP2'],
            c=meta_out['cluster'], cmap='tab10', s=3, alpha=0.6)
plt.xlabel('UMAP1')
plt.ylabel('UMAP2')
plt.title(f'UMAP Clustering (top {num_genes} genes) — plotted samples: {meta_out.shape[0]}')
plt.tight_layout()
logger.info('Showing UMAP plot')
plt.show()