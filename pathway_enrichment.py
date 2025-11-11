import pandas as pd
import numpy as np
from scipy.stats import hypergeom
import matplotlib.pyplot as plt

# --- Load differential expression results ---
results = pd.read_csv("differential_expression_results_fdr.csv")

# --- Get significant genes ---
sig_genes = results[(results["p_adj_fdr"] < 0.05) & (abs(results["log_FC"]) > 0.25)]
gene_list = set(sig_genes["gene"].tolist())

print(f"Analyzing {len(gene_list)} significant genes")
print("Genes:", list(gene_list)[:10], "...")

# --- Define pathway gene sets (curated from literature) ---
# These are common pathways relevant to COVID-19 and mitochondrial function

pathways = {
    "Mitochondrial electron transport chain": [
        "MT-ND1", "MT-ND2", "MT-ND3", "MT-ND4", "MT-ND4L", "MT-ND5", "MT-ND6",
        "MT-CO1", "MT-CO2", "MT-CO3", "MT-CYB", "MT-ATP6", "MT-ATP8"
    ],
    "Oxidative phosphorylation": [
        "MT-ND1", "MT-ND2", "MT-ND3", "MT-ND4", "MT-ND5", "MT-ND6",
        "MT-CO1", "MT-CO2", "MT-CO3", "MT-CYB", "MT-ATP6", "MT-ATP8",
        "ATP5A1", "ATP5B", "NDUFA1", "NDUFB1", "COX4I1", "COX5A"
    ],
    "Innate immune response": [
        "SLPI", "WFDC2", "DMBT1", "LYZ", "LTF", "DEFB1", "S100A8", "S100A9",
        "CAMP", "LCN2", "PI3", "BPIFA1", "SCGB1A1"
    ],
    "Epithelial barrier function": [
        "PIGR", "MUC1", "MUC5AC", "MUC5B", "TJP1", "OCLN", "CLDN1", "CLDN4",
        "CDH1", "DSP", "PKP3", "KRT8", "KRT18", "KRT19"
    ],
    "Extracellular matrix organization": [
        "COL4A3", "COL4A4", "COL1A1", "COL1A2", "COL3A1", "FN1", "LAMA3",
        "LAMB3", "LAMC2", "MMP2", "MMP9", "TIMP1", "TIMP2"
    ],
    "Antioxidant response": [
        "CP", "SOD1", "SOD2", "CAT", "GPX1", "GPX4", "PRDX1", "PRDX5",
        "TXN", "TXNRD1", "GSR", "GCLC", "HMOX1"
    ],
    "Inflammatory response": [
        "IL6", "IL1B", "TNF", "CXCL8", "CCL2", "CCL3", "CCL4", "NFKB1",
        "NFKBIA", "RELA", "STAT3", "SOCS3"
    ],
    "Viral response": [
        "IFITM1", "IFITM2", "IFITM3", "ISG15", "ISG20", "MX1", "MX2",
        "OAS1", "OAS2", "OAS3", "RSAD2", "IFI6", "IFI27", "IFIT1", "IFIT2"
    ],
    "Apoptosis": [
        "BAX", "BCL2", "CASP3", "CASP8", "CASP9", "FAS", "FASLG", "BID",
        "BAD", "PUMA", "NOXA", "CYCS", "APAF1"
    ],
    "Cell adhesion": [
        "ICAM1", "VCAM1", "PECAM1", "CDH1", "CDH2", "ITGA1", "ITGA2",
        "ITGB1", "ITGB4", "EPCAM", "CD44"
    ]
}

# --- Perform hypergeometric test for each pathway ---
total_genes = len(results)  # Total genes tested
query_size = len(gene_list)  # Number of significant genes

enrichment_results = []

for pathway_name, pathway_genes in pathways.items():
    pathway_set = set(pathway_genes)
    pathway_size = len(pathway_set)
    
    # Find overlap
    overlap = gene_list.intersection(pathway_set)
    overlap_size = len(overlap)
    
    if overlap_size == 0:
        continue
    
    # Hypergeometric test
    # P(X >= overlap_size) where X ~ Hypergeom(total_genes, pathway_size, query_size)
    p_value = hypergeom.sf(overlap_size - 1, total_genes, pathway_size, query_size)
    
    enrichment_results.append({
        "Pathway": pathway_name,
        "Pathway_Size": pathway_size,
        "Overlap": overlap_size,
        "Overlapping_Genes": ", ".join(sorted(overlap)),
        "P_value": p_value,
        "Fold_Enrichment": (overlap_size / query_size) / (pathway_size / total_genes)
    })

# --- Create results dataframe ---
df_enrichment = pd.DataFrame(enrichment_results)

if len(df_enrichment) > 0:
    # Adjust p-values (Bonferroni)
    df_enrichment["P_adj"] = df_enrichment["P_value"] * len(pathways)
    df_enrichment["P_adj"] = df_enrichment["P_adj"].clip(upper=1.0)
    
    # Sort by p-value
    df_enrichment = df_enrichment.sort_values("P_value")
    
    print("\n" + "="*80)
    print("📊 PATHWAY ENRICHMENT RESULTS")
    print("="*80)
    print(df_enrichment[["Pathway", "Overlap", "Pathway_Size", "P_value", "P_adj", "Fold_Enrichment"]].to_string(index=False))
    
    # --- Visualize ---
    df_plot = df_enrichment[df_enrichment["P_adj"] < 0.1].head(10)  # Relaxed threshold
    
    if len(df_plot) > 0:
        plt.figure(figsize=(10, 6))
        plt.barh(df_plot["Pathway"], -np.log10(df_plot["P_value"]), color='steelblue')
        plt.xlabel('-log10(P-value)')
        plt.ylabel('Pathway')
        plt.title('Enriched Pathways in COVID-19 Epithelial Cells')
        plt.axvline(-np.log10(0.05), color='red', linestyle='--', linewidth=1, label='p=0.05')
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    # --- Save results ---
    df_enrichment.to_csv("pathway_enrichment_local.csv", index=False)
    print("\n✅ Saved: pathway_enrichment_local.csv")
    
else:
    print("\n⚠️ No pathway overlaps found")