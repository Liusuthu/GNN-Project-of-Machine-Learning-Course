from zai import ZhipuAiClient
import torch_geometric.transforms as T
from torch_geometric.loader import NeighborLoader
from ogb.nodeproppred import PygNodePropPredDataset
import os
import pandas as pd
import re
import functools
import torch
from ogb.nodeproppred import NodePropPredDataset

import torch
import torch.nn.functional as F

from torch import Tensor
from transformers import AutoTokenizer, AutoModel

import nltk
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
from nltk.tokenize import sent_tokenize
    
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "3"
os.environ["DISABLE_FLASH_ATTN"] = "1"
os.environ["FLASH_ATTENTION_DISABLE"] = "1"

max_length = 8192

def get_gte_model(device="cuda:3"):
    # Only if we use local embed, we need to load the model
    model_path = "/nas/datasets/zxiao28/llm/gte-Qwen2-1.5B-instruct"
    print("Loading GTE Model...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    gte_model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(device)
    gte_model.eval()
    return tokenizer, gte_model


def last_token_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

@torch.no_grad()
def get_qwen_embedding(query_batch, tokenizer, model, max_length=max_length, device='cuda:3', normalize=False):
    with torch.no_grad(): 
        batch_dict = tokenizer(query_batch, max_length=max_length, padding=True, truncation=True, return_tensors='pt').to(device)
        outputs = model(**batch_dict)
        embeddings = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
        if normalize:
            embeddings = F.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu()


def get_qwen_embedding_paragraph(query_batch, tokenizer, model, max_length=max_length, device='cuda:3', normalize=True):
    "To better get the feature of long paragraph, we use the mean of all sentence embeddings to get the paragraph embedding."
    sentences = sent_tokenize(query_batch)
    if not sentences:
        sentences = [query_batch]

    with torch.no_grad():
        sentence_embeddings = get_qwen_embedding(sentences, tokenizer, model, max_length, device, normalize=False)
    if len(sentence_embeddings) > 0:
        paragraph_embedding = torch.mean(sentence_embeddings, dim=0, keepdim=True)
        if normalize:
            paragraph_embedding = F.normalize(paragraph_embedding, p=2, dim=1)
    else:
        print("Warning: Empty Embedding.")
        paragraph_embedding = torch.zeros((1, model.config.hidden_size), device=device)

    return paragraph_embedding



# zhipu获得emb的方法已弃用
# api_key = "XXXXXX"
# client = ZhipuAiClient(api_key=api_key)

# def get_emb(sentence):
#     response = client.embeddings.create(
#         model="embedding-3", #填写需要调用的模型编码
#         input=[
#             sentence,
#         ],
#         dimensions=512,
#     )
#     return response.data[0].embedding


tokenizer, model = get_gte_model()


def get_ogbn_arxiv_data():
    """
    下载并预处理 ogbn-arxiv 数据集。
    此函数使用 'ogb' 官方加载器获取图数据，并手动下载一个独立的文件来获取
    原始的标题和摘要文本，然后将它们映射在一起。
    """
    root_dir = './arxiv_data'
    dataset_dir = os.path.join(root_dir, 'ogbn_arxiv')
    
    # 使用 OGB 加载器加载主数据集
    print("Loading OGB dataset structure (graph, labels, splits)...")
    # OGB 需要 weights_only=False（或者不设置该参数，默认为False）
    # 新版 torch（如 2.3+）可能默认为 True，导致 OGB 加载失败
    original_torch_load = torch.load
    try:
        torch.load = functools.partial(original_torch_load, weights_only=False)
        dataset = NodePropPredDataset(name='ogbn-arxiv', root=root_dir)
    finally:
        torch.load = original_torch_load
    
    split_idx = dataset.get_idx_split()
    _, labels = dataset[0]
    labels = labels.reshape(-1)

    # 下载并加载原始文本数据 (标题 + 摘要)
    raw_text_url = 'https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz'
    raw_text_path = os.path.join(dataset_dir, 'raw', 'titleabs.tsv.gz')

    if not os.path.exists(raw_text_path):
        print(f"Raw text file not found at {raw_text_path}. Downloading...")
        os.makedirs(os.path.dirname(raw_text_path), exist_ok=True)
        try:
            import requests
            with requests.get(raw_text_url, stream=True) as r:
                r.raise_for_status()
                with open(raw_text_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
            print("Download complete.")
        except Exception as e:
            print(f"Download via requests failed: {e}. Please check connection/URL.")
            raise RuntimeError(f"Download failed for {raw_text_url}")
            
        if not os.path.exists(raw_text_path) or os.path.getsize(raw_text_path) < 1000:
            raise RuntimeError(f"Download failed for {raw_text_url}")

    print("Loading raw text data (titleabs.tsv.gz)...")
    titleabs_df = pd.read_csv(raw_text_path, sep='\t', header=None, names=['paper_id', 'title', 'abstract'], compression='gzip')
    
    # 将原始文本映射到节点索引
    nodeidx2paperid_path = os.path.join(dataset_dir, 'mapping', 'nodeidx2paperid.csv.gz')
    nodeidx2paperid_df = pd.read_csv(nodeidx2paperid_path, header=None, names=['paper_id'], compression='gzip')
    
    print("Mapping paper IDs to text (using fast zip method)...")
    titles = titleabs_df['title'].fillna('')
    abstracts = titleabs_df['abstract'].fillna('')
    paper_ids = titleabs_df['paper_id']
    
    # 构建从 paper_id 到文本的字典
    paperid2text = {
        pid: f"Title: {t}\n\nAbstract: {a}" 
        for pid, t, a in zip(paper_ids, titles, abstracts)
    }

    # 创建最终的论文文本列表
    num_nodes = labels.shape[0]
    paper_texts = [''] * num_nodes
    for node_idx in range(num_nodes):
        paper_id = nodeidx2paperid_df['paper_id'].iloc[node_idx]
        paper_texts[node_idx] = paperid2text.get(paper_id, "Title: \n\nAbstract: ")

    # 加载标签映射
    label_mapping_path = os.path.join(dataset_dir, 'mapping', 'labelidx2arxivcategeory.csv.gz')
    label_mapping_df = pd.read_csv(label_mapping_path, compression='gzip')
    label_mapping = dict(zip(label_mapping_df['label idx'], label_mapping_df['arxiv category']))
    
    return paper_texts, labels, split_idx, label_mapping

dataset = PygNodePropPredDataset(name='ogbn-arxiv', root='./data', transform=T.ToUndirected())
data = dataset[0]
split_idx = dataset.get_idx_split()
train_idx = split_idx['train']

paper_texts, labels, split_idx, label_mapping = get_ogbn_arxiv_data()



emb_list = []
BATCH_SIZE = 64
batch = []

for idx, text in enumerate(paper_texts):
    print(f"Processing No.{idx}...")
    batch.append(text)
    if len(batch) == BATCH_SIZE:
        result = get_qwen_embedding(batch, tokenizer, model).cpu() 
        emb_list.append(result)
        batch = []              
        torch.cuda.empty_cache()   

# 处理最后不足 batch_size 的部分
if batch:
    result = get_qwen_embedding(batch, tokenizer, model) 
    emb_list.append(result) 
    torch.cuda.empty_cache()

emb_all = torch.cat(emb_list, dim=0)
torch.save(emb_all, "./llm_emb/text_emb.pt")