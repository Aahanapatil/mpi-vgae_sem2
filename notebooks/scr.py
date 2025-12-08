import pandas as pd

# --- Step 1: Download the PathBank metabolites file manually from ---
# https://pathbank.org/downloads
# Use: "PathBank All Metabolites" (TSV format)
# It has KEGG IDs mapped to PathBank pathways.

# --- Step 2: Load the file ---
pathbank_file = "C:/Users/This Pc/Downloads/pfdhfr_folate reactions.csv"  # <-- change path if needed
df = pd.read_csv(pathbank_file, sep="\t")

# Function to find common PathBank IDs for substrate + product KEGG IDs
def find_pathbank_pathways(substrate_kegg, product_kegg):
    sub_paths = set(df[df["KEGG ID"] == substrate_kegg]["PathBank ID"])
    prod_paths = set(df[df["KEGG ID"] == product_kegg]["PathBank ID"])
    common = sub_paths.intersection(prod_paths)
    return list(common)

# Example: Glucose (C00031) → Pyruvate (C00022)
substrate = "C00031"
product = "C00022"

common_pathways = find_pathbank_pathways(substrate, product)
print(f"Common PathBank Pathways for {substrate} → {product}:")
print(common_pathways)
