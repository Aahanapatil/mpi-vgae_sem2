import pandas as pd
import scipy.sparse as sp
import json

def build_cid_adjacency(csv_file):
    df = pd.read_csv(csv_file, encoding="latin1")

    df = df[df["Substrate"].notna() & df["Product"].notna()]

    cids = sorted(set(df["Substrate"].tolist() + df["Product"].tolist()))
    idx_map = {c: i for i, c in enumerate(cids)}

    n = len(cids)
    adj = sp.lil_matrix((n, n))

    for _, row in df.iterrows():
        s = row["Substrate"]
        p = row["Product"]

        if s in idx_map and p in idx_map:
            adj[idx_map[s], idx_map[p]] = 1
            adj[idx_map[p], idx_map[s]] = 1   # undirected

    return adj.tocsr(), cids, idx_map


if __name__ == "__main__":
    CSV_FILE = "pf_folate_enzyme_list.csv"

    adj, nodes, idx = build_cid_adjacency(CSV_FILE)

    # Save adjacency matrix
    sp.save_npz("cid_adj.npz", adj)

    # Save node list
    with open("cid_nodes.txt", "w") as f:
        for n in nodes:
            f.write(n + "\n")

    # Save index map
    with open("cid_index.json", "w") as f:
        json.dump(idx, f, indent=4)

    print("✓ CID adjacency saved to cid_adj.npz")
