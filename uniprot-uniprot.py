import pandas as pd
import scipy.sparse as sp
import json

def build_uniprot_adjacency(csv_file):
    df = pd.read_csv(csv_file, encoding="latin1")

    df = df[df["uniprot_id"].notna()]

    uniprots = df["uniprot_id"].unique().tolist()
    idx_map = {u: i for i, u in enumerate(uniprots)}

    n = len(uniprots)
    adj = sp.lil_matrix((n, n))

    for col in ["Substrate", "Product"]:
        groups = df.groupby(col)
        for compound, group in groups:
            prots = group["uniprot_id"].dropna().unique().tolist()

            for i in range(len(prots)):
                for j in range(i + 1, len(prots)):
                    a = idx_map[prots[i]]
                    b = idx_map[prots[j]]
                    adj[a, b] = 1
                    adj[b, a] = 1

    return adj.tocsr(), uniprots, idx_map


if __name__ == "__main__":
    CSV_FILE = "pf_folate_enzyme_list.csv"

    adj, nodes, idx = build_uniprot_adjacency(CSV_FILE)

    # Save the adjacency matrix
    sp.save_npz("uniprot_adj.npz", adj)

    # Save node list
    with open("uniprot_nodes.txt", "w") as f:
        for n in nodes:
            f.write(n + "\n")

    # Save index map
    with open("uniprot_index.json", "w") as f:
        json.dump(idx, f, indent=4)

    print("✓ UniProt adjacency saved to uniprot_adj.npz")
