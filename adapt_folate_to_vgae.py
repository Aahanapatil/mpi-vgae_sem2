
# ============================================================================
# MPI-VGAE Pipeline Adaptation for Folate Enzyme Network
# ============================================================================
# This script adapts the MPI-VGAE pipeline for your folate enzyme data
# Original pipeline: mpi_vgae_run.ipynb
# Your data: pf_folate_enzyme_list.csv
# ============================================================================

import pandas as pd
import numpy as np
import networkx as nx
import scipy.sparse as sp
import pickle

# ============================================================================
# STEP 1: Load and Prepare Your Data
# ============================================================================

# Load the folate enzyme CSV file
df = pd.read_csv('pf_folate_enzyme_list.csv', encoding='latin1')

# Clean the dataframe (remove empty unnamed columns)
df_clean = df.iloc[:, :11]

print(f"Loaded {len(df_clean)} reactions")

# ============================================================================
# STEP 2: Build the Network Graph
# ============================================================================

# Create a directed graph (reactions have direction: substrate -> product)
G = nx.DiGraph()

# Option A: Compound-only network (simpler)
for idx, row in df_clean.iterrows():
    substrate = row['Substrate']
    product = row['Product']
    enzyme = row['enzyme']
    ec_number = row['ec_number']

    # Add edge from substrate to product with metadata
    G.add_edge(substrate, product, 
               enzyme=enzyme,
               ec_number=ec_number,
               kegg_id=row['kegg_id'])

print(f"\nNetwork Statistics:")
print(f"  Nodes (compounds): {G.number_of_nodes()}")
print(f"  Edges (reactions): {G.number_of_edges()}")
print(f"  Connected components: {nx.number_weakly_connected_components(G)}")

# ============================================================================
# STEP 3: Create Node Feature Matrix
# ============================================================================

# Get ordered node list
node_list = sorted(list(G.nodes()))
n_nodes = len(node_list)

# OPTION 1: Use node embeddings from Node2Vec or other methods
# If you have pre-computed features in a .pkl file, load them:
# node_feats_df = pickle.load(open("your_features.pkl", "rb"))
# features = np.array([node_feats_df.loc[node, 'features'] for node in node_list])

# OPTION 2: Use simple structural features (degree, centrality, etc.)
features_dict = {}
for node in node_list:
    # Calculate basic network features
    in_degree = G.in_degree(node)
    out_degree = G.out_degree(node)

    # You can add more features:
    # - Betweenness centrality
    # - PageRank
    # - Clustering coefficient
    # - Chemical properties if available

    feature_vector = [in_degree, out_degree]
    features_dict[node] = feature_vector

# Convert to numpy array
features = np.array([features_dict[node] for node in node_list])
print(f"\nFeature matrix shape: {features.shape}")

# OPTION 3: Use one-hot encoding (identity matrix)
# features = np.eye(n_nodes)
# print(f"\nUsing one-hot encoding: {features.shape}")

# ============================================================================
# STEP 4: Create Adjacency Matrix
# ============================================================================

# Create adjacency matrix with the correct node ordering
adj = nx.adjacency_matrix(G, nodelist=node_list)
print(f"\nAdjacency matrix shape: {adj.shape}")
print(f"Number of edges: {adj.nnz}")

# ============================================================================
# STEP 5: Save Preprocessed Data (Optional)
# ============================================================================

# Save the graph
# with open('folate_network.pkl', 'wb') as f:
#     pickle.dump(G, f)

# Save adjacency matrix
# sp.save_npz('folate_adj.npz', adj)

# Save features
# feature_df = pd.DataFrame({
#     'node': node_list,
#     'features': [features_dict[node] for node in node_list]
# })
# with open('folate_features.pkl', 'wb') as f:
#     pickle.dump(feature_df, f)

print("\n" + "="*70)
print("Data preparation complete!")
print("="*70)
print("\nNext steps:")
print("1. If you have .npz adjacency matrix -> load with: adj = sp.load_npz('your_file.npz')")
print("2. If you have .pkl feature file -> load with: features = pickle.load(open('your_file.pkl', 'rb'))")
print("3. Continue with the VGAE training pipeline below...")

# ============================================================================
# STEP 6: VGAE Model Setup (from original notebook)
# ============================================================================

from __future__ import division
from __future__ import print_function
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
tf.set_random_seed(0)

# Import VGAE modules (make sure you have the vgae package)
from vgae.optimizer import OptimizerVAE
from vgae.model import GCNModelVAE
from vgae.preprocessing import preprocess_graph, construct_feed_dict, sparse_to_tuple, mask_test_edges_seed

# Convert features to sparse format
x = sp.lil_matrix(features)
features_tuple = sparse_to_tuple(x)
features_shape = features_tuple[2]

# Get graph attributes
num_nodes = adj.shape[0]
num_features = features_shape[1]
features_nonzero = features_tuple[1].shape[0]

# Store original adjacency matrix
adj_orig = adj
adj_orig = adj_orig - sp.dia_matrix((adj_orig.diagonal()[np.newaxis, :], [0]), shape=adj_orig.shape)
adj_orig.eliminate_zeros()

# Split into train/validation/test sets
np.random.seed(0)
adj_train, train_edges, train_edges_false, val_edges, val_edges_false, \
    test_edges, test_edges_false = mask_test_edges_seed(adj, test_frac=.1, val_frac=.1, seed=12345)

# Normalize adjacency matrix
adj_norm = preprocess_graph(adj_train)

# Add diagonal for labels
adj_label = adj_train + sp.eye(adj_train.shape[0])
adj_label = sparse_to_tuple(adj_label)

print("\nDataset split:")
print(f"  Total nodes: {adj.shape[0]}")
print(f"  Total edges: {int(adj.nnz/2)}")
print(f"  Training edges: {len(train_edges)}")
print(f"  Validation edges: {len(val_edges)}")
print(f"  Test edges: {len(test_edges)}")

# ============================================================================
# STEP 7: Define Hyperparameters
# ============================================================================

LEARNING_RATE = 0.005
EPOCHS = 1000
HIDDEN1_DIM = 32
HIDDEN2_DIM = 16
DROPOUT = 0.1

# ============================================================================
# STEP 8: Setup TensorFlow Model
# ============================================================================

# Define placeholders
placeholders = {
    'features': tf.sparse_placeholder(tf.float32),
    'adj': tf.sparse_placeholder(tf.float32),
    'adj_orig': tf.sparse_placeholder(tf.float32),
    'dropout': tf.placeholder_with_default(0., shape=())
}

# Calculate weights
pos_weight = float(adj.shape[0] * adj.shape[0] - adj.sum()) / adj.sum()
norm = adj.shape[0] * adj.shape[0] / float((adj.shape[0] * adj.shape[0] - adj.sum()) * 2)

# Create model
model = GCNModelVAE(placeholders, num_features, num_nodes, features_nonzero, HIDDEN1_DIM, HIDDEN2_DIM)

# Create optimizer
opt = OptimizerVAE(
    preds=model.reconstructions,
    labels=tf.reshape(tf.sparse_tensor_to_dense(placeholders['adj_orig'], validate_indices=False), [-1]),
    model=model,
    num_nodes=num_nodes,
    pos_weight=pos_weight,
    norm=norm,
    learning_rate=LEARNING_RATE
)

print("\nModel created successfully!")
print(f"  Input features: {num_features}")
print(f"  Hidden layer 1: {HIDDEN1_DIM}")
print(f"  Hidden layer 2 (embedding): {HIDDEN2_DIM}")

# ============================================================================
# STEP 9: Training (follows original notebook)
# ============================================================================
# Continue with training loop as shown in mpi_vgae_run.ipynb cells 30-33
# The rest of the training code remains the same...

