import torch
import unittest
import os
from models.maml_model import MAMLModel
from utils.data_utils import TaskGenerator
from configs.config import Config


class TestMAML(unittest.TestCase):
    def setUp(self):
        self.config = Config()

        # 确保数据目录存在
        os.makedirs(os.path.dirname(self.config.source_data_path), exist_ok=True)

        # 如果数据文件不存在，创建它
        if not os.path.exists(self.config.source_data_path):
            from data.download_datasets import create_sample_datasets
            create_sample_datasets()

        # 确保数据文件存在
        if not os.path.exists(self.config.source_data_path):
            self.skipTest("数据文件不存在，跳过测试")
        else:
            try:
                self.source_task_generator = TaskGenerator(self.config.source_data_path, 'train')
            except ValueError as e:
                self.skipTest(f"无法创建任务生成器: {e}")

    def test_model_initialization(self):
        """测试模型初始化"""
        model = MAMLModel()
        self.assertIsNotNone(model.model)
        self.assertIsNotNone(model.meta_optimizer)

    def test_meta_training_step(self):
        """测试元训练步骤"""
        # 确保有数据
        if not hasattr(self, 'source_task_generator'):
            self.skipTest("数据不可用，跳过测试")

        model = MAMLModel()
        try:
            adapt_loss, query_loss, acc = model.meta_train_step(self.source_task_generator)
            self.assertIsInstance(adapt_loss, float)
            self.assertIsInstance(query_loss, float)
            self.assertIsInstance(acc, float)
            self.assertGreaterEqual(acc, 0)
            self.assertLessEqual(acc, 1)
        except Exception as e:
            self.fail(f"meta_train_step failed with error: {e}")


if __name__ == '__main__':
    unittest.main()