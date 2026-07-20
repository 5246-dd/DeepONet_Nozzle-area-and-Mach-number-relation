"""
DeepONet 训练代码 - 喷管马赫数分布预测
任务: 学习算子 A(x) → Ma(x)

Branch Net: 编码面积分布 (维度: 100)
Trunk Net: 编码坐标点 (维度: 1)
Output: 马赫数分布 (维度: 100), 修改2
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import time
import sys

sys.path.insert(0, r'E:\test\nozzle Mach number')
from mach_number_dataset import NozzleMachDataset


class DeepONet(nn.Module):
    """
    DeepONet 模型
    """
    def __init__(
        self,
        branch_input_dim: int = 100,
        trunk_input_dim: int = 1,
        hidden_dim: int = 128,
        output_neurons: int = 128,
        num_layers: int = 4,
        activation: str = 'relu'
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.output_neurons = output_neurons

        act_fn = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'gelu': nn.GELU(),
            'silu': nn.SiLU()
        }[activation]

        # ============ Branch Network ============
        # 编码面积分布函数 A(x)
        branch_layers = []
        prev_dim = branch_input_dim

        for _ in range(num_layers):
            branch_layers.append(nn.Linear(prev_dim, hidden_dim))
            branch_layers.append(act_fn)
            prev_dim = hidden_dim

        branch_layers.append(nn.Linear(hidden_dim, output_neurons))
        self.branch_net = nn.Sequential(*branch_layers)

        # ============ Trunk Network ============
        # 编码坐标点 x
        trunk_layers = []
        prev_dim = trunk_input_dim

        for _ in range(num_layers):
            trunk_layers.append(nn.Linear(prev_dim, hidden_dim))
            trunk_layers.append(act_fn)
            prev_dim = hidden_dim

        trunk_layers.append(nn.Linear(hidden_dim, output_neurons))
        self.trunk_net = nn.Sequential(*trunk_layers)

        # ============ 偏置项 ============
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, branch_input, trunk_input):
        """
        Args:
            branch_input: [batch_size, branch_input_dim] - 面积分布 A(x)
            trunk_input: [num_points, trunk_input_dim] - 坐标点 x

        Returns:
            output: [batch_size, num_points] - 马赫数分布 Ma(x)
        """
        # Branch 输出: [batch_size, output_neurons]
        branch_out = self.branch_net(branch_input)

        # Trunk 输出: [num_points, output_neurons]
        trunk_out = self.trunk_net(trunk_input)

        # 点积运算 (DeepONet 核心)
        output = torch.einsum('bp,tp->bt', branch_out, trunk_out) + self.bias

        return output


def train_model(
    model: DeepONet,
    train_loader: DataLoader,
    test_loader: DataLoader,
    eval_points: torch.Tensor,
    num_epochs: int = 2000,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    scheduler_patience: int = 100,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
):
    """训练 DeepONet 模型"""

    model = model.to(device)
    eval_points = eval_points.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=scheduler_patience,
        verbose=True, min_lr=1e-6
    )

    train_losses = []
    test_losses = []
    best_test_loss = float('inf')
    best_model_state = None

    print(f"\n{'='*70}")
    print(f"Starting training on {device}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*70}")

    start_time = time.time()

    for epoch in range(num_epochs):
        # ===== 训练阶段 =====
        model.train()
        train_loss = 0.0

        for branch_input, targets in train_loader:
            branch_input = branch_input.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(branch_input, eval_points.unsqueeze(1))
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * branch_input.size(0)

        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        # ===== 测试阶段 =====
        model.eval()
        test_loss = 0.0

        with torch.no_grad():
            for branch_input, targets in test_loader:
                branch_input = branch_input.to(device)
                targets = targets.to(device)
                outputs = model(branch_input, eval_points.unsqueeze(1))
                test_loss += criterion(outputs, targets).item() * branch_input.size(0)

        test_loss /= len(test_loader.dataset)
        test_losses.append(test_loss)

        # 保存最佳模型
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_model_state = model.state_dict().copy()

        # 学习率调整
        scheduler.step(test_loss)

        # 打印进度
        if (epoch + 1) % 100 == 0 or epoch == 0:
            elapsed = time.time() - start_time
            print(f"Epoch [{epoch+1:4d}/{num_epochs:4d}] | "
                  f"Train Loss: {train_loss:.2e} | "
                  f"Test Loss: {test_loss:.2e} | "
                  f"Best: {best_test_loss:.2e} | "
                  f"Time: {elapsed:.1f}s")

    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"Training complete! Total time: {total_time:.1f}s")
    print(f"Final Train Loss: {train_losses[-1]:.2e}")
    print(f"Final Test Loss: {test_losses[-1]:.2e}")
    print(f"Best Test Loss: {best_test_loss:.2e}")
    print(f"{'='*70}")

    # 加载最佳模型
    model.load_state_dict(best_model_state)

    return train_losses, test_losses


def evaluate_and_visualize(
    model: DeepONet,
    test_dataset: NozzleMachDataset,
    train_losses: list,
    test_losses: list,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
):
    """评估模型并生成可视化结果"""

    save_dir = r"E:\test\nozzle Mach number"
    model.eval()
    model = model.to(device)

    x = test_dataset.x
    eval_points_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(device)

    # ============ 1. 损失曲线 ============
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    ax.plot(train_losses, label='Train Loss', linewidth=2, alpha=0.8)
    ax.plot(test_losses, label='Test Loss', linewidth=2, alpha=0.8)

    ax.set_xlabel('Epoch', fontsize=14)
    ax.set_ylabel('MSE Loss', fontsize=14)
    ax.set_title('Training and Test Loss Curves', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/results_01_loss_curves.png', dpi=150)
    print(f"Saved: results_01_loss_curves.png")

    # ============ 2. 预测样本对比 ============
    fig, axes = plt.subplots(3, 4, figsize=(20, 13))
    axes = axes.flatten()

    indices = np.random.choice(len(test_dataset), 12, replace=False)

    all_errors = []

    for plot_idx, sample_idx in enumerate(indices):
        ax = axes[plot_idx]

        A_true = test_dataset.area_profiles[sample_idx].numpy()
        Ma_true = test_dataset.mach_profiles[sample_idx].numpy()

        # 预测
        with torch.no_grad():
            branch_input = test_dataset.area_profiles[sample_idx].unsqueeze(0).to(device)
            Ma_pred = model(branch_input, eval_points_tensor).squeeze().cpu().numpy()

        # 误差
        error = np.abs(Ma_true - Ma_pred)
        all_errors.extend(error)
        max_error = np.max(error)
        mean_error = np.mean(error)

        ax2 = ax.twinx()
        ax.plot(x, Ma_true, 'b-', linewidth=3, label='Ground Truth')
        ax.plot(x, Ma_pred, 'r--', linewidth=3, label='DeepONet Prediction')
        ax2.plot(x, error, 'g:', linewidth=2, alpha=0.7, label='Absolute Error')

        ax.fill_between(x, Ma_true, Ma_pred, alpha=0.2, color='orange')

        ax.set_xlabel('x', fontsize=9)
        ax.set_ylabel('Mach Number', fontsize=9)
        ax.set_title(f'A_exit = {A_true[-1]:.2f}\nMax Err = {max_error:.2e}, Mean Err = {mean_error:.2e}',
                     fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc='best')

    plt.suptitle('DeepONet Predictions vs Ground Truth (12 Random Samples)',
                 fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/results_02_predictions.png', dpi=150)
    print(f"Saved: results_02_predictions.png")

    # ============ 3. 误差统计 ============
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 误差分布直方图
    axes[0].hist(all_errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(np.mean(all_errors), color='red', linestyle='--', linewidth=2,
                    label=f'Mean = {np.mean(all_errors):.2e}')
    axes[0].axvline(np.percentile(all_errors, 95), color='orange', linestyle='--', linewidth=2,
                    label=f'95th = {np.percentile(all_errors, 95):.2e}')
    axes[0].set_xlabel('Absolute Error', fontsize=13)
    axes[0].set_ylabel('Count', fontsize=13)
    axes[0].set_title('Prediction Error Distribution', fontsize=15, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xscale('log')

    # 误差 vs 位置
    error_by_position = []
    for i in range(len(x)):
        errors_at_pos = []
        for j in range(min(100, len(test_dataset))):
            A = test_dataset.area_profiles[j].unsqueeze(0).to(device)
            with torch.no_grad():
                Ma_pred = model(A, eval_points_tensor).squeeze().cpu().numpy()
            Ma_true = test_dataset.mach_profiles[j].numpy()
            errors_at_pos.append(np.abs(Ma_true[i] - Ma_pred[i]))
        error_by_position.append(np.mean(errors_at_pos))

    axes[1].plot(x, error_by_position, 'b-', linewidth=2)
    axes[1].fill_between(x, error_by_position, alpha=0.3)
    axes[1].set_xlabel('Position x', fontsize=13)
    axes[1].set_ylabel('Mean Absolute Error', fontsize=13)
    axes[1].set_title('Mean Error vs Streamwise Position', fontsize=15, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/results_03_error_analysis.png', dpi=150)
    print(f"Saved: results_03_error_analysis.png")

    # ============ 4. 面积-马赫关系对比 ============
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # 理论曲线
    A_theory = np.linspace(1.0, 6.0, 200)
    Ma_theory = [test_dataset.mach_from_area_ratio(a) for a in A_theory]
    ax.plot(A_theory, Ma_theory, 'k-', linewidth=3, label='Theoretical', alpha=0.7)

    # 预测点
    for i in range(30):
        A = test_dataset.area_profiles[i].numpy()
        Ma_true = test_dataset.mach_profiles[i].numpy()
        with torch.no_grad():
            branch_input = test_dataset.area_profiles[i].unsqueeze(0).to(device)
            Ma_pred = model(branch_input, eval_points_tensor).squeeze().cpu().numpy()

        ax.scatter(A, Ma_true, s=15, alpha=0.3, color='blue', label='Ground Truth' if i == 0 else "")
        ax.scatter(A, Ma_pred, s=15, alpha=0.3, color='red', label='Prediction' if i == 0 else "")

    ax.set_xlabel('Area Ratio A/A*', fontsize=14)
    ax.set_ylabel('Mach Number', fontsize=14)
    ax.set_title('Area-Mach Relation: Theory vs DeepONet Prediction', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/results_04_area_mach_comparison.png', dpi=150)
    print(f"Saved: results_04_area_mach_comparison.png")

    # ============ 5. 最差和最好样本 ============
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    # 计算所有样本的误差
    sample_errors = []
    for i in range(len(test_dataset)):
        A = test_dataset.area_profiles[i].unsqueeze(0).to(device)
        with torch.no_grad():
            Ma_pred = model(A, eval_points_tensor).squeeze().cpu().numpy()
        Ma_true = test_dataset.mach_profiles[i].numpy()
        sample_errors.append(np.mean(np.abs(Ma_true - Ma_pred)))

    sorted_indices = np.argsort(sample_errors)
    best_indices = sorted_indices[:4]
    worst_indices = sorted_indices[-4:]

    for plot_idx, sample_idx in enumerate(best_indices):
        ax = axes[0, plot_idx]
        A = test_dataset.area_profiles[sample_idx].numpy()
        Ma_true = test_dataset.mach_profiles[sample_idx].numpy()
        with torch.no_grad():
            branch_input = test_dataset.area_profiles[sample_idx].unsqueeze(0).to(device)
            Ma_pred = model(branch_input, eval_points_tensor).squeeze().cpu().numpy()

        ax.plot(x, Ma_true, 'b-', linewidth=3, label='Ground Truth')
        ax.plot(x, Ma_pred, 'r--', linewidth=3, label='Prediction')
        ax.set_xlabel('x', fontsize=10)
        ax.set_ylabel('Mach Number', fontsize=10)
        ax.set_title(f'Best #{plot_idx+1}: Mean Err = {sample_errors[sample_idx]:.2e}',
                     fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    for plot_idx, sample_idx in enumerate(worst_indices):
        ax = axes[1, plot_idx]
        A = test_dataset.area_profiles[sample_idx].numpy()
        Ma_true = test_dataset.mach_profiles[sample_idx].numpy()
        with torch.no_grad():
            branch_input = test_dataset.area_profiles[sample_idx].unsqueeze(0).to(device)
            Ma_pred = model(branch_input, eval_points_tensor).squeeze().cpu().numpy()

        ax.plot(x, Ma_true, 'b-', linewidth=3, label='Ground Truth')
        ax.plot(x, Ma_pred, 'r--', linewidth=3, label='Prediction')
        ax.set_xlabel('x', fontsize=10)
        ax.set_ylabel('Mach Number', fontsize=10)
        ax.set_title(f'Worst #{plot_idx+1}: Mean Err = {sample_errors[sample_idx]:.2e}',
                     fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.suptitle('Best and Worst Prediction Samples', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/results_05_best_worst.png', dpi=150)
    print(f"Saved: results_05_best_worst.png")

    plt.close('all')

    # 打印误差统计
    print(f"\n{'='*70}")
    print("ERROR STATISTICS")
    print(f"{'='*70}")
    print(f"Mean Absolute Error: {np.mean(all_errors):.2e}")
    print(f"Max Absolute Error: {np.max(all_errors):.2e}")
    print(f"95th Percentile: {np.percentile(all_errors, 95):.2e}")
    print(f"RMSE: {np.sqrt(np.mean(np.array(all_errors)**2)):.2e}")
    print(f"{'='*70}")


def main():
    """主函数"""

    save_dir = r"E:\test\nozzle Mach number"

    # ============ 配置超参数 ============
    config = {
        # 数据
        'num_train_samples': 1500,
        'num_test_samples': 300,
        'num_sensors': 100,
        'num_eval_points': 100,

        # 模型
        'hidden_dim': 128,
        'output_neurons': 128,
        'num_layers': 4,
        'activation': 'relu',

        # 训练
        'batch_size': 64,
        'num_epochs': 2000,
        'lr': 1e-3,
        'weight_decay': 1e-5,
        'scheduler_patience': 150
    }

    print("\n" + "="*70)
    print("DEEPONET TRAINING: NOZZLE MACH NUMBER PREDICTION")
    print("="*70)

    print("\nConfiguration:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    # ============ 生成数据集 ============
    print("\nGenerating datasets...")
    train_dataset = NozzleMachDataset(
        num_samples=config['num_train_samples'],
        num_sensors=config['num_sensors'],
        num_eval_points=config['num_eval_points'],
        seed=42
    )

    test_dataset = NozzleMachDataset(
        num_samples=config['num_test_samples'],
        num_sensors=config['num_sensors'],
        num_eval_points=config['num_eval_points'],
        seed=12345
    )

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)

    print(f"Train set: {len(train_dataset)} samples")
    print(f"Test set: {len(test_dataset)} samples")

    # ============ 创建模型 ============
    model = DeepONet(
        branch_input_dim=config['num_sensors'],
        trunk_input_dim=1,
        hidden_dim=config['hidden_dim'],
        output_neurons=config['output_neurons'],
        num_layers=config['num_layers'],
        activation=config['activation']
    )

    print(f"\nModel Architecture:")
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # ============ 训练 ============
    train_losses, test_losses = train_model(
        model, train_loader, test_loader,
        torch.tensor(train_dataset.x, dtype=torch.float32),
        num_epochs=config['num_epochs'],
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        scheduler_patience=config['scheduler_patience']
    )

    # ============ 保存模型 ============
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'train_losses': train_losses,
        'test_losses': test_losses
    }, f'{save_dir}/deeponet_mach_model.pth')
    print(f"\nModel saved to: {save_dir}/deeponet_mach_model.pth")

    # ============ 评估和可视化 ============
    evaluate_and_visualize(model, test_dataset, train_losses, test_losses)

    print("\n" + "="*70)
    print("ALL TASKS COMPLETED SUCCESSFULLY!")
    print("="*70)


if __name__ == "__main__":
    main()
