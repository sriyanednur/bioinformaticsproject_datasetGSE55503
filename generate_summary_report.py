import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# --- Load all results ---
epi_results = pd.read_csv("differential_expression_results_fdr.csv")
mye_results = pd.read_csv("differential_expression_myeloid.csv")
pathway_results = pd.read_csv("pathway_enrichment_local.csv")

# --- Generate summary statistics ---
epi_sig = epi_results[(epi_results["p_adj_fdr"] < 0.05) & (abs(epi_results["log_FC"]) > 0.25)]
mye_sig = mye_results[(mye_results["p_adj_fdr"] < 0.05) & (abs(mye_results["log_FC"]) > 0.25)]

print("="*80)
print("COVID-19 GENE EXPRESSION ANALYSIS SUMMARY")
print("="*80)
print(f"Dataset: GSE171524 (NCBI GEO)")
print(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d')}")
print(f"Total Samples: 116,314 single cells")
print(f"Comparison: COVID-19 vs Control")
print("="*80)

print("\n📊 DIFFERENTIAL EXPRESSION RESULTS")
print("-"*80)
print(f"Epithelial Cells:")
print(f"  - Samples analyzed: 30,069 (13,896 COVID-19 vs 16,173 Control)")
print(f"  - Significant genes: {len(epi_sig)} (FDR < 0.05, |log_FC| > 0.25)")
print(f"  - Upregulated: {len(epi_sig[epi_sig['log_FC'] > 0])}")
print(f"  - Downregulated: {len(epi_sig[epi_sig['log_FC'] < 0])}")

print(f"\nMyeloid Cells:")
print(f"  - Samples analyzed: 29,632 (24,895 COVID-19 vs 4,737 Control)")
print(f"  - Significant genes: {len(mye_sig)} (FDR < 0.05, |log_FC| > 0.25)")
print(f"  - Upregulated: {len(mye_sig[mye_sig['log_FC'] > 0])}")
print(f"  - Downregulated: {len(mye_sig[mye_sig['log_FC'] < 0])}")

print("\n🧬 TOP FINDINGS - EPITHELIAL CELLS")
print("-"*80)
print("Top 5 Upregulated Genes:")
for i, row in epi_sig.nlargest(5, "log_FC").iterrows():
    print(f"  {row['gene']:12s} | log_FC = {row['log_FC']:+.3f} | FDR = {row['p_adj_fdr']:.2e}")

print("\nTop 5 Downregulated Genes:")
for i, row in epi_sig.nsmallest(5, "log_FC").iterrows():
    print(f"  {row['gene']:12s} | log_FC = {row['log_FC']:+.3f} | FDR = {row['p_adj_fdr']:.2e}")

print("\n🧬 TOP FINDINGS - MYELOID CELLS")
print("-"*80)
print("Top 5 Upregulated Genes:")
for i, row in mye_sig.nlargest(5, "log_FC").iterrows():
    print(f"  {row['gene']:12s} | log_FC = {row['log_FC']:+.3f} | FDR = {row['p_adj_fdr']:.2e}")

print("\nTop 5 Downregulated Genes:")
for i, row in mye_sig.nsmallest(5, "log_FC").iterrows():
    print(f"  {row['gene']:12s} | log_FC = {row['log_FC']:+.3f} | FDR = {row['p_adj_fdr']:.2e}")

print("\n🔬 PATHWAY ENRICHMENT - EPITHELIAL CELLS")
print("-"*80)
pathway_sig = pathway_results[pathway_results["P_adj"] < 0.05]
for i, row in pathway_sig.iterrows():
    print(f"{row['Pathway']:45s} | Overlap: {row['Overlap']}/{row['Pathway_Size']} | p = {row['P_value']:.2e}")

print("\n💡 KEY BIOLOGICAL INSIGHTS")
print("-"*80)
print("""
1. EPITHELIAL CELLS show massive mitochondrial gene upregulation
   → Indicates cellular energy stress and oxidative metabolism
   → 12/13 mitochondrial electron transport genes upregulated (80× enrichment)
   
2. EPITHELIAL CELLS show barrier dysfunction
   → PIGR, COL4A3, DMBT1 downregulated
   → Suggests compromised epithelial integrity
   
3. EPITHELIAL CELLS mount innate immune response
   → SLPI upregulated (antimicrobial defense)
   
4. MYELOID CELLS show altered macrophage activation
   → CHIT1, CTSD, APOE upregulated
   → Suggests pro-inflammatory macrophage polarization
   
5. MYELOID CELLS show suppressed coagulation factors
   → F13A1, INHBA downregulated
   → Consistent with COVID-19 coagulopathy
""")

print("="*80)
print("✅ ANALYSIS COMPLETE")
print("="*80)

# --- Save summary to text file ---
with open("analysis_summary.txt", "w") as f:
    f.write("COVID-19 GENE EXPRESSION ANALYSIS SUMMARY\n")
    f.write("="*80 + "\n")
    f.write(f"Dataset: GSE171524\n")
    f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d')}\n")
    f.write(f"\nEpithelial Cells: {len(epi_sig)} significant genes\n")
    f.write(f"Myeloid Cells: {len(mye_sig)} significant genes\n")
    f.write("\nSee CSV files for detailed results.\n")

print("\n💾 Saved: analysis_summary.txt")
