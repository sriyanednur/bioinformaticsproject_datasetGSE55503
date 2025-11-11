import pandas as pd
import matplotlib.pyplot as plt
import sys


def find_coord_cols(df):
    """Return a pair (xcol,ycol) for UMAP coordinates present in df.
    Tries common names and returns None if not found."""
    candidates = [
        ("UMAP1", "UMAP2"),
        ("umap1", "umap2"),
        ("umap_1", "umap_2"),
        ("UMAP_0", "UMAP_1"),
        ("X_umap1", "X_umap2"),
    ]
    for x, y in candidates:
        if x in df.columns and y in df.columns:
            return x, y
    return None


def best_color_column(df, preferred=None):
    """Return a column name to color by. Prefer `preferred` if present, else pick a categorical-like column."""
    if preferred and preferred in df.columns:
        return preferred
    # common fallbacks
    for alt in ("group", "disease", "cell_type_main", "cell_type_fine"):
        if alt in df.columns:
            return alt
    # pick first non-numeric column if any
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_categorical_dtype(df[c]):
            return c
    return None


# Load metadata with UMAP + clusters already added in the previous step
try:
    meta = pd.read_parquet("metadata.parquet")
except Exception as e:
    print("Failed to read metadata.parquet:", e, file=sys.stderr)
    raise

# Choose a category to color by (user-preference)
color_by = "cell_type_main"

# Find UMAP coordinate columns; if not present, try to load 'umap_clusters.parquet' and merge
coords = find_coord_cols(meta)
if coords is None:
    # try reading umap_clusters.parquet and merge
    try:
        umap_df = pd.read_parquet('umap_clusters.parquet')
        # If umap_df has index matching meta index, join on index, else try merging on NAME
        if umap_df.index.equals(meta.index):
            meta = meta.join(umap_df, how='left')
        elif 'NAME' in meta.columns and 'NAME' in umap_df.columns:
            meta = meta.merge(umap_df.reset_index(), on='NAME', how='left')
        else:
            # try aligning by index names (sample IDs)
            meta = meta.join(umap_df, how='left')
        coords = find_coord_cols(meta)
    except FileNotFoundError:
        coords = None
    except Exception:
        coords = None

if coords is None:
    raise RuntimeError("Could not find UMAP coordinate columns in metadata.parquet nor umap_clusters.parquet. Run the UMAP pipeline (umap_clustering.py) first.")
umap_x, umap_y = coords

# Choose color column (fallbacks handled)
color_col = best_color_column(meta, preferred=color_by)
if color_col is None:
    raise RuntimeError("No suitable categorical column found for coloring. Add a column like 'group' or 'cell_type_main' to metadata.parquet.")

# Drop rows without coordinates or color information
meta_plot = meta.dropna(subset=[umap_x, umap_y, color_col]).copy()

vals = pd.unique(meta_plot[color_col])
print(f"Plotting {len(meta_plot)} samples; coloring by '{color_col}' with {len(vals)} unique values (showing first 10): {vals[:10]}")

# Convert categories to integer codes for coloring, and keep mapping for legend
codes, uniques = pd.factorize(meta_plot[color_col])

# Plot
plt.figure(figsize=(9, 7))
scatter = plt.scatter(
    meta_plot[umap_x], meta_plot[umap_y],
    c=codes,
    cmap="tab20", s=5, alpha=0.6
)

plt.xlabel(umap_x)
plt.ylabel(umap_y)
plt.title(f"UMAP colored by {color_col}")

# Create legend entries from the unique categories actually present (limit to 50 to avoid overplotting legend)
legend_items = uniques[:50]
handles, labels = scatter.legend_elements()
labels = [str(l) for l in legend_items]
plt.legend(handles=handles[: len(legend_items)],
           labels=labels,
           title=color_col, bbox_to_anchor=(1.05, 1),
           loc='upper left')

plt.tight_layout()
plt.show()