import torch
from torch.serialization import add_safe_globals
import torch_geometric

# 必须放在最前面！在 import OGB 和 torch_geometric 之前
add_safe_globals([torch_geometric.data.data.DataEdgeAttr])

import argparse
import sys
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt

import torch.nn.functional as F
from tqdm import tqdm
import torch_geometric.transforms as T
from torch_geometric.loader import NeighborLoader
from ogb.nodeproppred import PygNodePropPredDataset
from torch_scatter import scatter_mean
from sklearn.metrics import roc_auc_score

from sklearn.decomposition import PCA
import numpy as np

from models_gnn import GIN, GCN


# --- 数据加载与预处理 ---
print("Loading dataset...")
dataset = PygNodePropPredDataset(name='ogbn-products', root='./data', transform=T.ToUndirected())
data = dataset[0]
split_idx = dataset.get_idx_split()
train_idx = split_idx['train']
val_idx = split_idx['valid']
test_split = split_idx['test']

x_train = data.x[train_idx]
x_val = data.x[val_idx]
x_test = data.x[test_split]

print(data.x.shape)
print(x_train.shape)
print(x_val.shape)
print(x_test.shape)

print("Running PCA visualization...")

# --- Step 1. 转为 numpy ---
x_train_np = x_train.cpu().numpy()
x_val_np = x_val.cpu().numpy()
x_test_np = x_test.cpu().numpy()

# 拼接做一次 PCA（否则子集之间投影不一致）
X = np.concatenate([x_train_np, x_val_np, x_test_np], axis=0)

# --- Step 2. PCA 降到 2 维 ---
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# 按原顺序切回三个集合
n_train = x_train_np.shape[0]
n_val = x_val_np.shape[0]
n_test = x_test_np.shape[0]

X_train_pca = X_pca[:n_train]
X_val_pca = X_pca[n_train:n_train + n_val]
X_test_pca = X_pca[n_train + n_val:]

# --- Step 3. 绘图 ---
plt.figure(figsize=(16, 6))

plt.scatter(X_test_pca[:, 0], X_test_pca[:, 1], s=1, c='green', label='Test')
plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], s=1, c='red', label='Train')
plt.scatter(X_val_pca[:, 0], X_val_pca[:, 1], s=1, c='blue', label='Validation')


plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("PCA Visualization of Train / Validation / Test Features")
plt.legend()

plt.tight_layout()
plt.savefig("pca.png", dpi=300)
print("Saved figure to pca.png")