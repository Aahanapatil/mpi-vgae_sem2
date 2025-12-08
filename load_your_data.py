#!/usr/bin/env python3
"""
Example script for loading and using YOUR specific data files with MPI-VGAE
Files needed:
  - pf_folate_enzyme_list.csv
  - cid_adj.npz (your adjacency matrix)
  - your_features.pkl (your feature vectors)
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import pickle
import sys

print("="*70)
print("Loading Your Folate Enzyme Network Data")
print("="*70)

# ============================================================================
# STEP 1: Load adjacency matrix from .npz file
# ============================================================================
print("\n[1/4] Loading adjacency matrix from .npz file...")

try:
    # Load the .npz file
    adj_file = sp.load_npz('cid_adj.npz')

    print(f"  ✓ Loaded successfully!")
    print(f"  - Shape: {adj_file.shape}")
    print(f"  - Type: {type(adj_file)}")
    print(f"  - Number of edges: {adj_file.nnz}")
    print(f"  - Density: {adj_file.nnz / (adj_file.shape[0] * adj_file.shape[1]):.4f}")

    adj = adj_file

except FileNotFoundError:
    print("  ✗ File 'cid_adj.npz' not found!")
    print("  Please provide the path to your adjacency matrix file.")
    sys.exit(1)
except Exception as e:
    print(f"  ✗ Error loading file: {e}")
    sys.exit(1)

# ============================================================================
# STEP 2: Load feature vectors from .pkl file
# ============================================================================
print("\n[2/4] Loading feature vectors from .pkl file...")

# You'll need to replace 'your_features.pkl' with your actual filename
FEATURE_FILE = 'your_features.pkl'  # <-- CHANGE THIS

try:
    with open(FEATURE_FILE, 'rb') as f:
        features_data = pickle.load(f)

    print(f"  ✓ Loaded successfully!")
    print(f"  - Type: {type(features_data)}")

    # Handle different possible formats
    if isinstance(features_data, np.ndarray):
        print(f"  - Format: NumPy array")
        print(f"  - Shape: {features_data.shape}")
        features = features_data

    elif isinstance(features_data, pd.DataFrame):
        print(f"  - Format: Pandas DataFrame")
        print(f"  - Columns: {features_data.columns.tolist()}")
        print(f"  - Rows: {len(features_data)}")

        # If it has a 'features' column like in the original pipeline
        if 'features' in features_data.columns:
            feature_list = []
            for fp in features_data['features'].tolist():
                feature_list.append([i for i in fp])
            features = np.asarray(feature_list)
            print(f"  - Extracted feature matrix shape: {features.shape}")
        else:
            print("  Warning: Expected 'features' column not found")
            features = features_data.values

    elif isinstance(features_data, dict):
        print(f"  - Format: Dictionary")
        print(f"  - Keys: {list(features_data.keys())[:5]}...")
        # Convert dict to array (you may need to adjust this)
        features = np.array(list(features_data.values()))
        print(f"  - Converted to array shape: {features.shape}")

    else:
        print(f"  - Unknown format: {type(features_data)}")
        print("  Please check your .pkl file structure")
        sys.exit(1)

except FileNotFoundError:
    print(f"  ✗ File '{FEATURE_FILE}' not found!")
    print("  Using identity matrix (one-hot encoding) as fallback...")
    features = np.eye(adj.shape[0])
    print(f"  - Created identity matrix of shape: {features.shape}")

except Exception as e:
    print(f"  ✗ Error loading file: {e}")
    print("  Using identity matrix as fallback...")
    features = np.eye(adj.shape[0])

# ============================================================================
# STEP 3: Verify data consistency
# ============================================================================
print("\n[3/4] Verifying data consistency...")

num_nodes_adj = adj.shape[0]
num_nodes_features = features.shape[0]

print(f"  - Adjacency matrix: {num_nodes_adj} nodes")
print(f"  - Feature matrix: {num_nodes_features} nodes")

if num_nodes_adj != num_nodes_features:
    print(f"  ✗ MISMATCH DETECTED!")
    print(f"    Adjacency has {num_nodes_adj} nodes but features has {num_nodes_features}")
    print(f"  This will cause errors in the VGAE pipeline!")

    # Attempt to fix by padding or truncating
    if num_nodes_features < num_nodes_adj:
        print(f"  Attempting to fix by padding features with zeros...")
        padding = np.zeros((num_nodes_adj - num_nodes_features, features.shape[1]))
        features = np.vstack([features, padding])
        print(f"  New feature shape: {features.shape}")
    else:
        print(f"  Attempting to fix by truncating features...")
        features = features[:num_nodes_adj, :]
        print(f"  New feature shape: {features.shape}")
else:
    print(f"  ✓ Data consistency check PASSED!")

# ============================================================================
# STEP 4: Load CSV for reference (optional)
# ============================================================================
print("\n[4/4] Loading CSV file for reference...")

try:
    df = pd.read_csv('pf_folate_enzyme_list.csv', encoding='latin1')
    df_clean = df.iloc[:, :11]

    print(f"  ✓ Loaded {len(df_clean)} reactions")
    print(f"  - Columns: {df_clean.columns.tolist()[:5]}...")

except FileNotFoundError:
    print("  ✗ CSV file not found (optional, continuing...)")
    df_clean = None
except Exception as e:
    print(f"  ✗ Error loading CSV: {e}")
    df_clean = None

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*70)
print("DATA LOADING COMPLETE - Summary")
print("="*70)
print(f"Adjacency Matrix:")
print(f"  Shape: {adj.shape}")
print(f"  Edges: {adj.nnz}")
print(f"  Sparse: {sp.issparse(adj)}")
print(f"\nFeature Matrix:")
print(f"  Shape: {features.shape}")
print(f"  Nodes: {features.shape[0]}")
print(f"  Features per node: {features.shape[1]}")
print(f"\nReady for VGAE pipeline: {'YES ✓' if num_nodes_adj == num_nodes_features else 'NO ✗'}")
print("="*70)

# ============================================================================
# NEXT STEPS: Continue with VGAE pipeline
# ============================================================================
print("\nNext steps:")
print("1. Run the VGAE preprocessing (see ADAPTATION_GUIDE.md)")
print("2. Train the model")
print("3. Extract embeddings")
print("\nExample code:")
print("""
from vgae.preprocessing import preprocess_graph, sparse_to_tuple, mask_test_edges_seed

# Convert features to sparse
features_sparse = sp.lil_matrix(features)
features_tuple = sparse_to_tuple(features_sparse)

# Prepare adjacency matrix
adj_orig = adj.copy()
adj_orig = adj_orig - sp.dia_matrix((adj_orig.diagonal()[np.newaxis, :], [0]), shape=adj_orig.shape)
adj_orig.eliminate_zeros()

# Split edges
adj_train, train_edges, train_edges_false, val_edges, val_edges_false, \
    test_edges, test_edges_false = mask_test_edges_seed(adj, test_frac=0.1, val_frac=0.1, seed=12345)

# Continue with model setup...
""")

# Optionally save processed data
save_processed = input("\nSave processed data? (y/n): ").strip().lower()
if save_processed == 'y':
    np.save('processed_adj.npy', adj.toarray())
    np.save('processed_features.npy', features)
    print("  ✓ Saved processed_adj.npy and processed_features.npy")
