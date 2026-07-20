"""
喷管马赫数分布数据集生成器
基于面积比公式: A/A* = (1/Ma) * [2/(γ+1) * (1 + (γ-1)/2 * Ma^2)]^((γ+1)/(2(γ-1)))

DeepONet 任务:
- Branch 输入: 面积分布函数 A(x) 的离散采样
- Trunk 输入: 坐标点 x
- Output: 马赫数分布 Ma(x)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


class NozzleMachDataset(Dataset):
    """
    喷管马赫数分布数据集
    """

    def __init__(
        self,
        num_samples: int = 1000,
        num_sensors: int = 100,  # Branch 输入维度 (A(x) 的采样点数)
        num_eval_points: int = 100,  # Trunk 点数 / 输出点数
        gamma: float = 1.4,
        L: float = 1.0,
        A_throat: float = 1.0,
        A_exit_min: float = 1.5,
        A_exit_max: float = 6.0,
        seed: int = 42
    ):
        self.num_samples = num_samples
        self.num_sensors = num_sensors
        self.num_eval_points = num_eval_points
        self.gamma = gamma
        self.L = L
        self.A_throat = A_throat
        self.A_exit_min = A_exit_min
        self.A_exit_max = A_exit_max

        np.random.seed(seed)

        # 坐标点 (扩张段: 从喉部到出口)
        self.x = np.linspace(0, L, num_eval_points)

        print(f"Generating {num_samples} nozzle Mach number distributions...")
        self.area_profiles, self.mach_profiles = self._generate_data()

        print(f"Dataset generated successfully!")

    def area_ratio_from_mach(self, M):
        """面积比公式 A/A*"""
        gamma = self.gamma
        term = (2 / (gamma + 1)) * (1 + (gamma - 1) / 2 * M**2)
        exponent = (gamma + 1) / (2 * (gamma - 1))
        return (1 / M) * (term ** exponent)

    def mach_from_area_ratio(self, A_ratio, supersonic=True, max_iter=100, tol=1e-10):
        """
        从面积比反解马赫数
        使用牛顿迭代法
        """
        if abs(A_ratio - 1.0) < 1e-10:
            return 1.0

        # 初始猜测
        if supersonic:
            # 超声速解的经验公式作为初始猜测
            M = 1.0 + 0.8 * (A_ratio - 1)**0.7
        else:
            # 亚声速解的经验公式作为初始猜测
            M = 1.0 - 0.8 * (A_ratio - 1)**0.7

        # 牛顿迭代
        for _ in range(max_iter):
            f = self.area_ratio_from_mach(M) - A_ratio
            if abs(f) < tol:
                break

            # 数值导数
            dM = 1e-5
            df = (self.area_ratio_from_mach(M + dM) - self.area_ratio_from_mach(M - dM)) / (2 * dM)
            M = M - f / df

            # 边界保护
            if supersonic:
                M = max(1.001, min(M, 10.0))
            else:
                M = max(0.001, min(M, 0.999))

        return M

    def _generate_area_profile(self, A_exit):
        """
        生成随机的面积分布曲线
        使用不同的函数形式: 线性, 二次, 三次, 指数型等
        """
        x = self.x
        x_norm = x / self.L  # 归一化到 [0, 1]

        # 随机选择分布类型
        dist_type = np.random.choice(['linear', 'quadratic', 'cubic', 'power', 'exponential', 'sigmoid'])

        if dist_type == 'linear':
            # 线性分布
            A = self.A_throat + (A_exit - self.A_throat) * x_norm

        elif dist_type == 'quadratic':
            # 二次分布
            coeff = np.random.uniform(0.3, 1.7)
            A = self.A_throat + (A_exit - self.A_throat) * (coeff * x_norm**2 + (1 - coeff) * x_norm)

        elif dist_type == 'cubic':
            # 三次分布 - S型
            a = np.random.uniform(-0.5, 0.5)
            b = np.random.uniform(-0.5, 0.5)
            coeffs = np.array([a, b, 1 - a - b])
            A = self.A_throat + (A_exit - self.A_throat) * (
                coeffs[0] * x_norm**3 + coeffs[1] * x_norm**2 + coeffs[2] * x_norm
            )

        elif dist_type == 'power':
            # 幂函数
            power = np.random.uniform(0.5, 3.0)
            A = self.A_throat + (A_exit - self.A_throat) * x_norm**power

        elif dist_type == 'exponential':
            # 指数分布
            alpha = np.random.uniform(0.5, 3.0)
            A = self.A_throat + (A_exit - self.A_throat) * (np.exp(alpha * x_norm) - 1) / (np.exp(alpha) - 1)

        else:  # sigmoid
            # S型分布
            x0 = np.random.uniform(0.3, 0.7)
            k = np.random.uniform(5, 15)
            A = self.A_throat + (A_exit - self.A_throat) * 1 / (1 + np.exp(-k * (x_norm - x0)))

        # 确保单调性
        A = np.maximum.accumulate(A)

        return A

    def _compute_mach_profile(self, A_profile):
        """根据面积分布计算马赫数分布"""
        Ma = np.zeros_like(A_profile)

        for i in range(len(A_profile)):
            A_ratio = A_profile[i] / self.A_throat
            if A_ratio >= 1.0:
                Ma[i] = self.mach_from_area_ratio(A_ratio, supersonic=True)
            else:
                Ma[i] = self.mach_from_area_ratio(A_ratio, supersonic=False)

        return Ma

    def _generate_data(self):
        """生成整个数据集"""
        area_profiles = []
        mach_profiles = []

        for i in range(self.num_samples):
            # 随机出口面积比
            A_exit = np.random.uniform(self.A_exit_min, self.A_exit_max)

            # 生成面积分布
            A = self._generate_area_profile(A_exit)

            # 计算马赫数分布
            Ma = self._compute_mach_profile(A)

            area_profiles.append(A)
            mach_profiles.append(Ma)

            if (i + 1) % 200 == 0:
                print(f"  Generated {i + 1}/{self.num_samples} samples")

        return (
            torch.tensor(np.array(area_profiles), dtype=torch.float32),
            torch.tensor(np.array(mach_profiles), dtype=torch.float32)
        )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.area_profiles[idx], self.mach_profiles[idx]


def validate_and_visualize():
    """验证数据集并生成可视化"""

    save_dir = r"E:\test\nozzle Mach number"

    # 生成小数据集用于验证
    dataset = NozzleMachDataset(num_samples=200)

    # ============ 1. 验证面积比公式 ==============
    print("\n" + "="*60)
    print("VALIDATING AREA-MACH RELATION")
    print("="*60)

    test_Ma = [1.5, 2.0, 2.5, 3.0, 4.0]
    print("\nVerification of area ratio formula:")
    for Ma in test_Ma:
        A_ratio = dataset.area_ratio_from_mach(Ma)
        Ma_recon = dataset.mach_from_area_ratio(A_ratio, supersonic=True)
        error = abs(Ma - Ma_recon) / Ma * 100
        print(f"  Ma = {Ma:.1f}: A/A* = {A_ratio:.4f}, recon = {Ma_recon:.4f}, error = {error:.2e}%")

    # ============ 2. 样本可视化 ==============
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    indices = np.random.choice(len(dataset), 8, replace=False)
    for idx, ax in zip(indices, axes.flatten()):
        A = dataset.area_profiles[idx].numpy()
        Ma = dataset.mach_profiles[idx].numpy()
        x = dataset.x

        ax2 = ax.twinx()
        line1 = ax.plot(x, A, 'b-', linewidth=2, label='Area A(x)')
        line2 = ax2.plot(x, Ma, 'r-', linewidth=2, label='Mach Ma(x)')

        ax.set_xlabel('x (position)', fontsize=10)
        ax.set_ylabel('Area A/A*', fontsize=10, color='b')
        ax2.set_ylabel('Mach Number', fontsize=10, color='r')
        ax.set_title(f'Sample {idx}: $A_{{exit}}/A^* = {A[-1]:.2f}$', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)

        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, fontsize=9)

    plt.suptitle('Nozzle Area and Mach Number Distributions', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/dataset_samples.png', dpi=150)
    print(f"\nSaved: {save_dir}/dataset_samples.png")

    # ============ 3. 面积-马赫关系曲线 ==============
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # 理论曲线
    A_ratios = np.linspace(1.0, 6.0, 100)
    Ma_theory = [dataset.mach_from_area_ratio(A, supersonic=True) for A in A_ratios]
    ax.plot(A_ratios, Ma_theory, 'k-', linewidth=3, label='Theoretical Curve', alpha=0.7)

    # 样本点
    for i in range(50):
        A = dataset.area_profiles[i].numpy()
        Ma = dataset.mach_profiles[i].numpy()
        ax.plot(A, Ma, '.', markersize=2, alpha=0.3, color='blue')

    ax.set_xlabel('Area Ratio A/A*', fontsize=12)
    ax.set_ylabel('Mach Number', fontsize=12)
    ax.set_title('Area Ratio vs Mach Number (Theory + Sample Points)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/area_mach_relation.png', dpi=150)
    print(f"Saved: {save_dir}/area_mach_relation.png")

    # ============ 4. 不同形状对比 ==============
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 选择不同出口面积的样本
    A_exits = [1.5, 2.5, 3.5, 4.5, 5.5]
    colors = ['red', 'orange', 'green', 'blue', 'purple']

    for A_target, color in zip(A_exits, colors):
        # 找最接近的样本
        diffs = [abs(dataset.area_profiles[i, -1].item() - A_target) for i in range(len(dataset))]
        idx = np.argmin(diffs)

        A = dataset.area_profiles[idx].numpy()
        Ma = dataset.mach_profiles[idx].numpy()

        axes[0].plot(dataset.x, A, color=color, linewidth=2, label=f'A_exit = {A[-1]:.2f}')
        axes[1].plot(dataset.x, Ma, color=color, linewidth=2, label=f'A_exit = {A[-1]:.2f}')

    axes[0].set_xlabel('x (position)', fontsize=12)
    axes[0].set_ylabel('Area A/A*', fontsize=12)
    axes[0].set_title('Area Distributions', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('x (position)', fontsize=12)
    axes[1].set_ylabel('Mach Number', fontsize=12)
    axes[1].set_title('Mach Number Distributions', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/different_profiles.png', dpi=150)
    print(f"Saved: {save_dir}/different_profiles.png")

    # ============ 5. 数值误差分析 ==============
    all_errors = []
    for i in range(len(dataset)):
        A = dataset.area_profiles[i].numpy()
        Ma = dataset.mach_profiles[i].numpy()

        errors = []
        for j in range(len(A)):
            A_ratio_theory = dataset.area_ratio_from_mach(Ma[j])
            errors.append(abs(A[j] - A_ratio_theory) / A[j] * 100)
        all_errors.extend(errors)

    mean_error = np.mean(all_errors)
    max_error = np.max(all_errors)

    print(f"\nNumerical Error Analysis:")
    print(f"  Mean relative error: {mean_error:.2e}%")
    print(f"  Max relative error: {max_error:.2e}%")

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.hist(all_errors, bins=50, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Relative Error (%)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'Distribution of Numerical Errors\nMean = {mean_error:.2e}%, Max = {max_error:.2e}%', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/error_distribution.png', dpi=150)
    print(f"Saved: {save_dir}/error_distribution.png")

    plt.close('all')
    print("\n" + "="*60)
    print("DATASET VALIDATION COMPLETE!")
    print("="*60)

    return dataset


if __name__ == "__main__":
    validate_and_visualize()
