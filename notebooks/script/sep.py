import pandas as pd
import re

# Load the file (use latin1 to avoid encoding issues)
df = pd.read_csv("C:\\Users\\This Pc\\mpi-vgae\\pfdhfr_folate reactions.csv", encoding='latin1')

# Function to clean and split reactions
def split_reaction(eq):
    if pd.isna(eq):
        return [], []
    # Split into reactants and products
    parts = re.split(r"<=>|=>|=", eq)
    if len(parts) != 2:
        return [], []
    reactants, products = parts
    # Extract compound IDs like C00044
    reactants = re.findall(r"C\d{5}", reactants)
    products = re.findall(r"C\d{5}", products)
    return reactants, products

# Apply to the Equation column
df["Reactants"], df["Products"] = zip(*df["Equation"].map(split_reaction))

# Save the new version
df.to_csv("parsed_folate_reactions.csv", index=False)

print("✅ Reactions processed and saved as parsed_folate_reactions.csv")
print(df[["Equation", "Reactants", "Products"]].head())
