# 将matplotlib导入放在函数内部，避免循环导入问题

def plot_training_curves(train_losses, test_accuracies, save_path=None):
    """绘制训练损失和测试准确率曲线"""
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 绘制训练损失
        ax1.plot(train_losses, label='Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss Curve')
        ax1.legend()
        ax1.grid(True)

        # 绘制测试准确率
        if test_accuracies:
            ax2.plot(np.arange(len(test_accuracies)) * 10, test_accuracies, label='Test Accuracy', color='orange')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy')
            ax2.set_title('Test Accuracy Curve')
            ax2.legend()
            ax2.grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)

        plt.show()
    except ImportError:
        print("警告: matplotlib不可用，跳过绘图")


def plot_task_performance(before_adapt, after_adapt, save_path=None):
    """绘制任务适应前后的性能对比"""
    try:
        import matplotlib.pyplot as plt

        labels = ['Before Adaptation', 'After Adaptation']
        values = [before_adapt, after_adapt]

        plt.figure(figsize=(8, 6))
        bars = plt.bar(labels, values, color=['lightcoral', 'lightgreen'])
        plt.ylabel('Accuracy')
        plt.title('Performance Before and After Adaptation')
        plt.ylim(0, 1)

        # 在柱状图上添加数值标签
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{value:.3f}', ha='center', va='bottom')

        if save_path:
            plt.savefig(save_path)

        plt.show()
    except ImportError:
        print("警告: matplotlib不可用，跳过绘图")