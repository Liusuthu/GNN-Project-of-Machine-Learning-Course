import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, subset):
        super().__init__()
        self.subset = subset
        self.num_layers = num_layers
        self.dropout = dropout
        self.mlp = nn.ModuleList()
        self.bns = nn.ModuleList()

        if self.num_layers == 1:
            self.mlp.append(nn.Linear(in_channels,out_channels))

        else:
            self.mlp.append(nn.Linear(in_channels,hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

            for _ in range(num_layers-2):
                self.mlp.append(nn.Linear(hidden_channels,hidden_channels))
                self.bns.append(nn.BatchNorm1d(hidden_channels))

            self.mlp.append(nn.Linear(hidden_channels,out_channels))

    def forward(self, x):
        # print(f"x.shape: {x.shape}")
        if self.num_layers ==1:
            mlp = self.mlp[0]
            x = mlp(x)
        else:
            for mlp, bn in zip(self.mlp[:-1], self.bns):
                x = mlp(x)
                x = bn(x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.mlp[-1](x)
        return x

        