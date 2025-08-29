import torch
import os
from configs.config import Config


class MAMLTrainer:
    def __init__(self, model, source_task_generator, target_task_generator=None):
        self.config = Config()
        self.model = model
        self.source_task_generator = source_task_generator
        self.target_task_generator = target_task_generator

        # 创建检查点和结果目录
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.result_dir, exist_ok=True)

        # 训练记录
        self.train_losses = []
        self.val_accuracies = []
        self.test_accuracies = []

    def train(self):
        print("开始元训练...")

        for epoch in range(self.config.num_epochs):
            # 训练阶段
            self.model.model.train()
            epoch_adapt_loss = 0
            epoch_query_loss = 0
            epoch_acc = 0
            successful_steps = 0

            for step in range(self.config.meta_batch_size):
                try:
                    adapt_loss, query_loss, acc = self.model.meta_train_step(self.source_task_generator)
                    epoch_adapt_loss += adapt_loss
                    epoch_query_loss += query_loss
                    epoch_acc += acc
                    successful_steps += 1
                except ValueError as e:
                    print(f"步骤 {step + 1} 失败: {e}")
                    continue

            if successful_steps == 0:
                print(f"Epoch {epoch + 1}/{self.config.num_epochs} - 没有成功的训练步骤")
                continue

            epoch_adapt_loss /= successful_steps
            epoch_query_loss /= successful_steps
            epoch_acc /= successful_steps

            self.train_losses.append(epoch_query_loss)

            print(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            print(f"适应损失: {epoch_adapt_loss:.4f}, 查询损失: {epoch_query_loss:.4f}, 准确率: {epoch_acc:.4f}")

            # 验证阶段
            if (epoch + 1) % self.config.eval_interval == 0:
                if self.target_task_generator:
                    test_acc = self.model.evaluate(self.target_task_generator)
                    self.test_accuracies.append(test_acc)
                    print(f"目标领域测试准确率: {test_acc:.4f}")

                # 保存检查点
                checkpoint_path = os.path.join(
                    self.config.checkpoint_dir,
                    f"maml_checkpoint_epoch_{epoch + 1}.pt"
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.model.state_dict(),
                    'optimizer_state_dict': self.model.meta_optimizer.state_dict(),
                    'train_losses': self.train_losses,
                    'test_accuracies': self.test_accuracies
                }, checkpoint_path)

        # 保存最终模型
        final_model_path = os.path.join(self.config.checkpoint_dir, "maml_final_model.pt")
        torch.save(self.model.model.state_dict(), final_model_path)

        # 打印训练结果
        print("训练完成!")
        print(f"最终训练损失: {self.train_losses[-1]:.4f}")
        if self.test_accuracies:
            print(f"最终测试准确率: {self.test_accuracies[-1]:.4f}")