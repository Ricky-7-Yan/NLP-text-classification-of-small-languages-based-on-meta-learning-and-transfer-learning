import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
from configs.config import Config
import random
import re
from collections import Counter


class SimpleTokenizer:
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        self.unk_token = "<UNK>"
        self.pad_token = "<PAD>"

    def build_vocab(self, texts):
        """从文本构建词汇表"""
        # 统计词频
        word_counts = Counter()
        for text in texts:
            words = self.tokenize(text)
            word_counts.update(words)

        # 选择最常见的词
        most_common = word_counts.most_common(self.vocab_size - 2)  # 保留位置给UNK和PAD

        # 构建词汇表
        self.word2idx = {self.pad_token: 0, self.unk_token: 1}
        self.idx2word = {0: self.pad_token, 1: self.unk_token}

        for idx, (word, count) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        self.vocab_size = len(self.word2idx)

    def tokenize(self, text):
        """简单的文本分词"""
        # 转换为小写并移除标点
        text = re.sub(r'[^\w\s]', '', text.lower())
        # 分割单词
        return text.split()

    def encode(self, text, max_length=128):
        """将文本编码为索引序列"""
        words = self.tokenize(text)
        indices = [self.word2idx.get(word, self.word2idx[self.unk_token]) for word in words]

        # 填充或截断
        if len(indices) < max_length:
            indices = indices + [self.word2idx[self.pad_token]] * (max_length - len(indices))
        else:
            indices = indices[:max_length]

        return indices


class TSVTextDataset(Dataset):
    def __init__(self, tsv_path, max_length=128):
        self.config = Config()
        self.max_length = max_length

        # 读取TSV文件
        self.df = pd.read_csv(tsv_path, sep='\t')

        # 初始化分词器并构建词汇表
        self.tokenizer = SimpleTokenizer(self.config.vocab_size)
        self.tokenizer.build_vocab(self.df['text'].tolist())

        # 确保标签在有效范围内
        self.df['label'] = self.df['label'].apply(lambda x: max(1, min(5, int(x))))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row['text'])
        label = int(row['label']) - 1  # 将1-5转换为0-4

        # 编码文本
        input_ids = torch.tensor(self.tokenizer.encode(text, self.max_length), dtype=torch.long)

        # 创建注意力掩码（非填充位置为1）
        attention_mask = (input_ids != self.tokenizer.word2idx[self.tokenizer.pad_token]).float()

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': torch.tensor(label, dtype=torch.long)
        }


class TaskGenerator:
    def __init__(self, data_path, split='train'):
        # 确保数据文件存在
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据文件不存在: {data_path}")

        self.full_dataset = TSVTextDataset(data_path)
        self.config = Config()

        # 创建训练/测试分割
        total_size = len(self.full_dataset)
        indices = list(range(total_size))
        random.shuffle(indices)

        # 使用80%的数据进行训练，20%进行测试
        split_idx = int(total_size * 0.8)
        if split == 'train':
            self.dataset = torch.utils.data.Subset(self.full_dataset, indices[:split_idx])
        else:
            self.dataset = torch.utils.data.Subset(self.full_dataset, indices[split_idx:])

        self.n_way = self.config.n_way
        self.k_shot = self.config.k_shot
        self.q_query = self.config.q_query

    def sample_task(self):
        """采样一个任务，确保每个类别都有足够的样本"""
        max_attempts = 100  # 最大尝试次数
        for attempt in range(max_attempts):
            # 获取所有可能的标签
            all_labels = list(range(self.config.num_classes))
            random.shuffle(all_labels)

            # 选择n_way个类别
            classes = all_labels[:self.n_way]

            support_set = {cls: [] for cls in classes}
            query_set = {cls: [] for cls in classes}

            valid_task = True

            # 为每个类别收集样本
            for cls in classes:
                # 找到属于该类别的所有样本
                cls_samples = []
                for i in range(len(self.dataset)):
                    item = self.dataset[i]
                    if item['labels'].item() == cls:
                        cls_samples.append(item)

                # 检查是否有足够的样本
                if len(cls_samples) < self.k_shot + self.q_query:
                    valid_task = False
                    break

                # 随机选择k_shot + q_query个样本
                selected_indices = random.sample(range(len(cls_samples)), self.k_shot + self.q_query)
                selected_samples = [cls_samples[i] for i in selected_indices]

                # 分割支持集和查询集
                support_set[cls] = selected_samples[:self.k_shot]
                query_set[cls] = selected_samples[self.k_shot:self.k_shot + self.q_query]

            if valid_task:
                return support_set, query_set, classes

        # 如果多次尝试都失败，抛出异常
        raise ValueError(
            f"无法采样有效的任务: 没有足够的样本支持 {self.n_way}-way {self.k_shot}-shot {self.q_query}-query 任务")


def create_dataloader_from_task(support_set, query_set, classes):
    """将任务数据转换为DataLoader"""
    support_data = []
    query_data = []

    for cls in classes:
        support_data.extend(support_set[cls])
        query_data.extend(query_set[cls])

    support_loader = DataLoader(support_data, batch_size=len(support_data), shuffle=True)
    query_loader = DataLoader(query_data, batch_size=len(query_data), shuffle=False)

    return support_loader, query_loader