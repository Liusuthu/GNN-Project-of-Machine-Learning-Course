from ogb.nodeproppred import PygNodePropPredDataset
import torch_geometric.transforms as T
from torch_geometric.nn import Node2Vec
import torch
import matplotlib.pyplot as plt

device = 'cuda:1' if torch.cuda.is_available() else 'cpu'
subset = "products"

dataset = PygNodePropPredDataset(
    name=f'ogbn-{subset}',
    root='./data',
    transform=T.ToUndirected()
)

data = dataset[0]
node2vec = Node2Vec(
    data.edge_index,          # 就是你的图结构
    embedding_dim=128,
    walk_length=20,
    context_size=10,
    walks_per_node=10,
    num_negative_samples=1,
    p=1, q=1,
    sparse=True
).to(device)

loader = node2vec.loader(batch_size=128, shuffle=True)
optimizer = torch.optim.SparseAdam(node2vec.parameters(), lr=0.01)

loss_list = []

def train():
    node2vec.train()
    total_loss = 0
    for pos_rw, neg_rw in loader:
        optimizer.zero_grad()
        loss = node2vec.loss(
            pos_rw.to(device),
            neg_rw.to(device)
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss

for epoch in range(0, 50):
    loss = train()
    loss_list.append(loss)
    print(f'Epoch: {epoch}, Loss: {loss:.4f}')

emb = node2vec.embedding.weight.detach()
print(emb.shape)

torch.save(emb, f"./node2vec_emb/node2vec_emb_{subset}.pt")

plt.figure(figsize=(8, 5))
plt.plot(loss_list, marker='o')
plt.title(f"Node2Vec Training Loss ({subset})")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"node2vec_loss_{subset}.png", dpi=300)
plt.close()

print(f"Loss image saved to node2vec_loss_{subset}.png")
