import pandas as pd
from pathlib import Path

# Prefer parquet if available
meta_parquet = Path('metadata.parquet')
meta_tsv = Path('GSE171524_lung_metaData.txt')
if meta_parquet.exists():
	meta = pd.read_parquet(meta_parquet)
else:
	meta = pd.read_csv(meta_tsv, sep='\t')  # GEO metadata files are tab-separated

print(meta.shape)
print(meta.columns)
print(meta.head(5))