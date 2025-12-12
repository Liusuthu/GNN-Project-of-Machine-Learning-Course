## 环境配置

请参考`requirements.txt`文件进行配置。

## 文件说明

- `models_mlp.py`: 定义MLP网络结构
- `models_gnn.py`: 定义GNN网络结构，我的实现为GCN
- `train_mlp.py`: 训练基线方法MLP
- `train_gem.py`: 训练图嵌入方法
- `train_gnn.py`: 训练图神经网络GCN
- `train_llm.py`: 在arxiv数据集上探索LLM功能
- `train_node2vec.py`: 使用Node2vec方法训练得到图嵌入
- `get_llm_emb.py`: 使用LLM得到arxiv数据集中每个节点的文本嵌入
- `anomaly_analysis.py`: 对products的异常结果进行可视化分析

## 复现说明

核心训练脚本为`train_mlp.py`, `train_gem.py`, `train_gnn.py`, `train_llm.py`，请在训练前做好数据预处理（例如`train_node2vec.py`与`get_llm_emb.py`），并可通过parser传递超参数以及数据集信息。
