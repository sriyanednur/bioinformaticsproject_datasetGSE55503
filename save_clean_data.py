import pandas as pd
from pathlib import Path

# If parquet files already exist, skip regenerating them. Otherwise read CSV/TSV and write parquet.
expr_parquet = Path('expression_data.parquet')
expr_parquet2 = Path('GSE171524_processed_data.parquet')
meta_parquet = Path('metadata.parquet')
csv_path = Path('GSE171524_processed_data.csv')
meta_tsv = Path('GSE171524_lung_metaData.txt')

if expr_parquet.exists() and meta_parquet.exists():
	print('Parquet files already exist; skipping conversion')
else:
	# Load source files
	expr = pd.read_csv(str(csv_path), index_col=0, low_memory=False)
	meta = pd.read_csv(str(meta_tsv), sep='\t', low_memory=False)

	# Align metadata to expression sample order
	if 'NAME' in meta.columns:
		meta = meta.set_index('NAME').reindex(expr.columns)
	else:
		meta = meta.reindex(expr.columns)
	print(expr.shape, meta.shape)

	# Save to Parquet format for fast future reloads (write both common names)
	expr.to_parquet(str(expr_parquet), compression='snappy')
	# also write the original project filename so other scripts find it
	expr.to_parquet(str(expr_parquet2), compression='snappy')
	meta.to_parquet(str(meta_parquet), compression='snappy')
	print(f'Saved: {expr_parquet}, {expr_parquet2} and {meta_parquet}')