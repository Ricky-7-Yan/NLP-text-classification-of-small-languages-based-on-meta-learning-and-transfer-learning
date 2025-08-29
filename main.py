import torch
import random
import numpy as np
import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.maml_model import MAMLModel
from utils.data_utils import TaskGenerator
from trainers.maml_trainer import MAMLTrainer
from configs.config import Config


def set_seed(seed):
    """设置随机种子以确保结果可重现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def main():
    # 设置随机种子
    config = Config()
    set_seed(config.seed)

    print(f"使用设备: {config.device}")

    # 确保数据文件存在
    if not os.path.exists(config.source_data_path) or not os.path.exists(config.target_data_path):
        print("数据文件不存在，创建示例数据...")
        from data.download_datasets import create_sample_datasets
        create_sample_datasets()

    # 创建任务生成器
    print("加载数据集...")
    try:
        source_task_generator = TaskGenerator(config.source_data_path, 'train')
        target_task_generator = TaskGenerator(config.target_data_path, 'test')
        print(f"源数据集大小: {len(source_task_generator.dataset)}")
        print(f"目标数据集大小: {len(target_task_generator.dataset)}")
    except (FileNotFoundError, ValueError) as e:
        print(f"错误: {e}")
        return

    # 初始化模型
    print("初始化模型...")
    model = MAMLModel()

    # 创建训练器并开始训练
    print("初始化训练器...")
    trainer = MAMLTrainer(model, source_task_generator, target_task_generator)

    # 开始训练
    trainer.train()

    # 最终评估
    print("在目标领域进行最终评估...")
    final_accuracy = model.evaluate(target_task_generator, num_tasks=10)
    print(f"最终目标领域准确率: {final_accuracy:.4f}")


if __name__ == "__main__":
    # 确保目录存在
    config = Config()
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.result_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config.source_data_path), exist_ok=True)

    main()