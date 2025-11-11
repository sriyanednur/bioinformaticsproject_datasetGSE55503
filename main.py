import time
from pathlib import Path
import pandas as pd

# Prefer Parquet (fast) when available. Fall back to CSV.
csv_path = Path('GSE171524_processed_data.csv')
parquet_path = Path('GSE171524_processed_data.parquet')

# Quick preview (small, fast) to inspect columns
if parquet_path.exists():
    preview = pd.read_parquet(parquet_path, columns=None).head(5)
    print('preview shape (parquet):', preview.shape)
    start = time.time()
    df = pd.read_parquet(parquet_path)
else:
    preview = pd.read_csv(str(csv_path), nrows=5)
    print('preview shape (csv):', preview.shape)
    # Read the file using the first column as the index by position (safer than trusting the name)
    # Avoid passing a blanket `dtype` to read_csv because that can force non-numeric index columns
    # to be cast to floats and raise errors (see ValueError: could not convert string to float).
    start = time.time()
    df = pd.read_csv(str(csv_path), index_col=0, low_memory=False)

# Convert data columns to float32 after the read. This ensures the index column (gene names)
# is not included in the conversion and lets us detect which data columns, if any, are non-numeric.
try:
    df = df.astype('float32', copy=False)
except Exception:
    # If blanket astype fails, try to convert column-by-column and report the problematic ones.
    bad_cols = []
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors='raise').astype('float32', copy=False)
        except Exception:
            bad_cols.append(col)
    if bad_cols:
        print('Columns that could not be converted to float32 (first 20 shown):', bad_cols[:20])
        raise RuntimeError('Failed to convert some columns to numeric types; see list above.')

print('read seconds:', time.time() - start)
print(df.shape)       # (n_genes, n_samples)
print(df.index[:5])   # genes
print(df.columns[:5]) # sample/cell IDs

df.index.name = 'gene'

# Basic stats on a tiny slice to avoid heavy prints
print(df.iloc[:5, :5].round(3))

# Are there any all‑zero genes or samples?
all_zero_genes = (df == 0).all(axis=1).sum()
all_zero_samples = (df == 0).all(axis=0).sum()
print('All-zero genes:', all_zero_genes, 'All-zero samples:', all_zero_samples)