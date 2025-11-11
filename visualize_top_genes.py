import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- Load data ---
expr = pd.read_parquet("expression_data.parquet").T  # Transpose
meta = pd.read_parquet("metadata.parquet")
results = pd.read_csv("differential_expression_results_fdr.csv")

# --- Get top genes ---
top_genes = results.nsmallest(10, "p_adj_fdr")["gene"].tolist()
print("Top 10 genes by significance:", top_genes)

# --- Filter for Epithelial cells ---
meta_epi = meta[meta["cell_type_main"] == "Epithelial cells"].copy()

# --- Sample 500 cells from each group for visualization ---
covid_samples = meta_epi[meta_epi["group"] == "COVID-19"].sample(n=min(500, len(meta_epi[meta_epi["group"] == "COVID-19"])), random_state=42).index
control_samples = meta_epi[meta_epi["group"] == "Control"].sample(n=min(500, len(meta_epi[meta_epi["group"] == "Control"])), random_state=42).index

all_samples = covid_samples.union(control_samples)
expr_subset = expr.loc[all_samples, top_genes]
meta_subset = meta.loc[all_samples]

# --- Create violin plots ---
fig, axes = plt.subplots(2, 5, figsize=(16, 8))
axes = axes.flatten()

for i, gene in enumerate(top_genes):
    ax = axes[i]
    
    data_plot = pd.DataFrame({
        "expression": expr_subset[gene],
        "group": meta_subset["group"]
    })
    
    sns.violinplot(data=data_plot, x="group", y="expression", ax=ax, palette={"COVID-19": "red", "Control": "blue"})
    ax.set_title(gene, fontsize=10, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Expression" if i % 5 == 0 else "")

plt.suptitle("Top 10 Differentially Expressed Genes in Epithelial Cells", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

print("\n✅ Violin plots generated!")