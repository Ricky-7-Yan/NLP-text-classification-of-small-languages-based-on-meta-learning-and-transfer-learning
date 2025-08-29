import torch
import os


class Config:
    # 基础配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42

    # 数据配置 - 使用TSV文件
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source_data_path = os.path.join(base_dir, "data", "english_reviews.tsv")
    target_data_path = os.path.join(base_dir, "data", "nepali_reviews.tsv")

    # 模型配置
    vocab_size = 10000  # 词汇表大小
    embedding_dim = 100  # 词向量维度
    hidden_size = 128  # 隐藏层大小
    num_classes = 5  # 5星评分分类

    # 训练配置
    inner_lr = 0.01  # 内部循环学习率
    meta_lr = 0.001  # 元学习率
    num_inner_steps = 5  # 内部循环步数
    adaptation_steps = 3  # 适应步骤数

    # 任务配置
    n_way = 5  # 每个任务中的类别数
    k_shot = 5  # 每个类别的支持集样本数
    q_query = 5  # 每个类别的查询集样本数

    # 训练参数
    num_epochs = 100
    meta_batch_size = 4
    eval_interval = 10

    # 路径配置
    checkpoint_dir = os.path.join(base_dir, "checkpoints")
    result_dir = os.path.join(base_dir, "results")