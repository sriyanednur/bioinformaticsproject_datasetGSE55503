import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import false_discovery_control
import matplotlib.pyplot as plt

# --- Load data ---
expr = pd.read_parquet("expression_data.parquet")
meta = pd.read_parquet("metadata.parquet")

# --- Check if we need to transpose ---
# If samples are in columns (genes in rows), transpose
if expr.shape[0] < expr.shape[1]:  # More columns than rows = likely transposed
    print("Transposing expression matrix (samples were in columns)")
    expr = expr.T

print(f"Expression matrix shape: {expr.shape} (samples x genes)")
print(f"Metadata shape: {meta.shape}")

# --- Choose comparison ---
cell_type_filter = "Epithelial cells"
group_A = "COVID-19"
group_B = "Control"

# Filter metadata
meta_filtered = meta[meta["cell_type_main"] == cell_type_filter].copy()
samples_A = meta_filtered[meta_filtered["group"] == group_A].index
samples_B = meta_filtered[meta_filtered["group"] == group_B].index

print(f"\nComparing {group_A} (n={len(samples_A)}) vs {group_B} (n={len(samples_B)}) in {cell_type_filter}")

# --- Get expression for these samples (only those that exist in expr) ---
samples_A = samples_A.intersection(expr.index)
samples_B = samples_B.intersection(expr.index)

print(f"After matching with expression data: {len(samples_A)} vs {len(samples_B)}")

if len(samples_A) == 0 or len(samples_B) == 0:
    print("❌ Error: No matching samples found between metadata and expression data!")
    print("\nExpression index sample:", expr.index[0])
    print("Metadata index sample:", meta.index[0])
    exit()

expr_A = expr.loc[samples_A]
expr_B = expr.loc[samples_B]

# --- Compute statistics for each gene ---
results = []
for gene in expr.columns:
    vals_A = expr_A[gene].values
    vals_B = expr_B[gene].values
    
    mean_A = np.mean(vals_A)
    mean_B = np.mean(vals_B)
    log_fc = mean_A - mean_B
    
    t_stat, p_val = stats.ttest_ind(vals_A, vals_B, equal_var=False)
    
    results.append({
        "gene": gene,
        "mean_COVID": mean_A,
        "mean_Control": mean_B,
        "log_FC": log_fc,
        "p_value": p_val
    })

# --- Adjust p-values using FDR ---
df_results = pd.DataFrame(results)
df_results = df_results.sort_values("p_value")
df_results["p_adj_fdr"] = false_discovery_control(df_results["p_value"].values)

# --- Filter significant genes ---
sig_genes = df_results[(df_results["p_adj_fdr"] < 0.05) & (abs(df_results["log_FC"]) > 0.25)]
sig_genes = sig_genes.sort_values("log_FC", ascending=False)

print(f"\nFound {len(sig_genes)} significant genes (FDR < 0.05, |log_FC| > 0.25)")
print("\nTop 10 upregulated in COVID-19:")
print(sig_genes.head(10)[["gene", "log_FC", "p_adj_fdr"]])

print("\nTop 10 downregulated in COVID-19:")
print(sig_genes.tail(10)[["gene", "log_FC", "p_adj_fdr"]])

# --- Volcano plot ---
plt.figure(figsize=(8,6))
plt.scatter(df_results["log_FC"], -np.log10(df_results["p_value"]),
            s=10, alpha=0.4, color="gray")
plt.scatter(sig_genes["log_FC"], -np.log10(sig_genes["p_value"]),
            s=15, alpha=0.7, color="red", label="Significant (FDR<0.05)")
plt.axhline(-np.log10(0.05), color="blue", linestyle="--", linewidth=0.8, label="p=0.05")
plt.axvline(0.25, color="green", linestyle="--", linewidth=0.8)
plt.axvline(-0.25, color="green", linestyle="--", linewidth=0.8, label="|log_FC|=0.25")
plt.xlabel("Log Fold Change (COVID-19 vs Control)")
plt.ylabel("-log10(p-value)")
plt.title(f"Volcano Plot: Epithelial cells (FDR correction)")
plt.legend()
plt.tight_layout()
plt.show()

# --- Save results ---
df_results.to_csv("differential_expression_results_fdr.csv", index=False)
print("\n✅ Saved: differential_expression_results_fdr.csv")