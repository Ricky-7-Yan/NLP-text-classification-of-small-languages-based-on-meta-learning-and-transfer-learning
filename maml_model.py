import torch
import torch.nn as nn
import torch.nn.functional as F
from models.transformer_wrapper import SimpleTextClassifier
from utils.data_utils import create_dataloader_from_task
from configs.config import Config


class MAMLModel:
    def __init__(self):
        self.config = Config()
        self.model = SimpleTextClassifier().to(self.config.device)
        self.meta_optimizer = torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.config.meta_lr
        )

    def meta_train_step(self, task_generator):
        """执行一个元训练步骤"""
        # 采样一个任务
        support_set, query_set, classes = task_generator.sample_task()
        support_loader, query_loader = create_dataloader_from_task(support_set, query_set, classes)

        # 保存原始参数
        original_params = {n: p.clone() for n, p in self.model.named_parameters() if p.requires_grad}

        # 在支持集上适应任务
        self.model.train()
        _, adapt_loss = self.model.adapt_to_task(
            support_loader, self.config.inner_lr, self.config.num_inner_steps
        )

        # 在查询集上计算损失
        query_loss = 0
        query_acc = 0
        total_samples = 0

        # 计算查询损失（保持计算图）
        query_loss_tensor = torch.tensor(0.0, requires_grad=True, device=self.config.device)

        for batch in query_loader:
            input_ids = batch['input_ids'].to(self.config.device)
            labels = batch['labels'].to(self.config.device)

            logits = self.model(input_ids)
            loss = F.cross_entropy(logits, labels)

            query_loss += loss.item()
            query_loss_tensor = query_loss_tensor + loss

            preds = torch.argmax(logits, dim=1)
            query_acc += (preds == labels).sum().item()
            total_samples += labels.size(0)

        query_loss /= len(query_loader)
        query_acc /= total_samples

        # 元梯度更新
        self.meta_optimizer.zero_grad()
        query_loss_tensor.backward()
        self.meta_optimizer.step()

        # 恢复原始参数（为下一个任务做准备）
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if n in original_params:
                    p.copy_(original_params[n])

        return adapt_loss, query_loss, query_acc

    def evaluate(self, task_generator, num_tasks=10):
        """在多个任务上评估模型性能"""
        self.model.eval()
        total_acc = 0
        successful_tasks = 0

        for _ in range(num_tasks):
            try:
                support_set, query_set, classes = task_generator.sample_task()
                support_loader, query_loader = create_dataloader_from_task(support_set, query_set, classes)

                # 保存原始参数
                original_params = {n: p.clone() for n, p in self.model.named_parameters() if p.requires_grad}

                # 在支持集上快速适应
                self.model.adapt_to_task(
                    support_loader, self.config.inner_lr, self.config.adaptation_steps
                )

                # 在查询集上评估
                task_acc = 0
                task_samples = 0

                for batch in query_loader:
                    input_ids = batch['input_ids'].to(self.config.device)
                    labels = batch['labels'].to(self.config.device)

                    with torch.no_grad():
                        logits = self.model(input_ids)
                        preds = torch.argmax(logits, dim=1)
                        task_acc += (preds == labels).sum().item()
                        task_samples += labels.size(0)

                total_acc += task_acc / task_samples
                successful_tasks += 1

                # 恢复原始参数
                with torch.no_grad():
                    for n, p in self.model.named_parameters():
                        if n in original_params:
                            p.copy_(original_params[n])

            except ValueError:
                # 跳过无法采样的任务
                continue

        if successful_tasks == 0:
            return 0.0

        return total_acc / successful_tasks