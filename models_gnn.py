import torch
import torch.nn.functional as F
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.nn import GINConv, GATConv, GCNConv

class GIN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super().__init__()

        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        self.dropout = dropout

        # 输入层
        mlp_initial = Sequential(
            Linear(in_channels, hidden_channels),
            ReLU(),
            Linear(hidden_channels, hidden_channels),
            ReLU(),
        )
        self.convs.append(GINConv(mlp_initial, train_eps=False))
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))

        # 隐藏层
        for _ in range(num_layers - 2):
            mlp = Sequential(
                Linear(hidden_channels, hidden_channels),
                ReLU(),
                Linear(hidden_channels, hidden_channels),
                ReLU(),
            )
            self.convs.append(GINConv(mlp, train_eps=False))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        
        mlp_last = Sequential(
            Linear(hidden_channels, hidden_channels),
            ReLU(),
            Linear(hidden_channels, hidden_channels),
            ReLU(),
        )
        self.convs.append(GINConv(mlp_last, train_eps=False))


        # 输出层
        self.lin = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = self.bns[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training) # 使用model.train()控制
        
        x = self.lin(x)
        return F.log_softmax(x, dim=-1)


class GCN(torch.nn.Module):
    # 使用torch_geometric.nn中的GCNConv
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, subset):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        self.dropout = dropout
        self.num_layers = num_layers
        self.subset = subset

        if self.num_layers == 1:
            self.convs.append(GCNConv(in_channels, out_channels))
        
        else:
            self.convs.append(GCNConv(in_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))

            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden_channels, hidden_channels))
                self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
            self.convs.append(GCNConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        if self.num_layers == 1:
            conv = self.convs[0]
            x = conv(x, edge_index)
        else:
            for conv, bn in zip(self.convs[:-1], self.bns):
                x = conv(x, edge_index)
                x = bn(x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

            x = self.convs[-1](x, edge_index)

        return x # 这里的x是logits