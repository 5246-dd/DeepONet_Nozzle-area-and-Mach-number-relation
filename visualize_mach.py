"""
喷管马赫数分布可视化
生成高质量的直观图像
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, r'E:\test\nozzle Mach number')
from mach_number_dataset import NozzleMachDataset


def create_visualizations():
    save_dir = r"E:\test\nozzle Mach number"

    print("Loading dataset...")
    dataset = NozzleMachDataset(num_samples=500, seed=123)

    # ==============================================
    # 图1: 面积分布形状画廊
    # ==============================================
    print("\nGenerating shape gallery...")
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    axes = axes.flatten()

    shape_names = ['Linear', 'Quadratic', 'Cubic/S-shaped', 'Power', 'Exponential', 'Sigmoid']
    colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628']

    # 挑选不同形状的样本
    selected_samples = []
    for i in range(12):
        A_exit = dataset.area_profiles[i, -1].item()
        selected_samples.append((i, A_exit))

    for idx, (sample_idx, A_exit) in enumerate(selected_samples):
        ax = axes[idx]
        A = dataset.area_profiles[sample_idx].numpy()
        Ma = dataset.mach_profiles[sample_idx].numpy()
        x = dataset.x

        ax2 = ax.twinx()
        line1 = ax.plot(x, A, 'b-', linewidth=3, label='Area A(x)', alpha=0.8)
        line2 = ax2.plot(x, Ma, 'r-', linewidth=3, label='Mach Ma(x)', alpha=0.8)

        ax.fill_between(x, 1.0, A, alpha=0.2, color='blue')
        ax2.fill_between(x, 1.0, Ma, alpha=0.1, color='red')

        ax.set_xlabel('Streamwise Position x', fontsize=10)
        ax.set_ylabel('Area Ratio A/A*', fontsize=10, color='b')
        ax2.set_ylabel('Mach Number', fontsize=10, color='r')
        ax.set_title(f'A_exit = {A_exit:.2f}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, fontsize=8, loc='upper left')

    plt.suptitle('Nozzle Area and Mach Number Distributions\n(Various Wall Shapes)', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/01_shape_gallery.png', dpi=150)
    print(f"Saved: 01_shape_gallery.png")

    # ==============================================
    # 图2: 相同出口面积，不同的分布形状
    # ==============================================
    print("Generating shape comparison...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # 找出口面积接近 3.0 的样本
    target_A_exit = 3.0
    candidates = []
    for i in range(len(dataset)):
        A_exit = dataset.area_profiles[i, -1].item()
        if abs(A_exit - target_A_exit) < 0.1:
            candidates.append(i)

    selected = candidates[:6]
    colors = ['red', 'orange', 'green', 'blue', 'purple', 'brown']

    for idx, color in zip(selected, colors):
        A = dataset.area_profiles[idx].numpy()
        Ma = dataset.mach_profiles[idx].numpy()
        x = dataset.x

        axes[0].plot(x, A, color=color, linewidth=2.5, label=f'A_exit = {A[-1]:.2f}')
        axes[1].plot(x, Ma, color=color, linewidth=2.5, label=f'A_exit = {A[-1]:.2f}')

    axes[0].set_xlabel('Streamwise Position x', fontsize=14)
    axes[0].set_ylabel('Area Ratio A/A*', fontsize=14)
    axes[0].set_title('Different Area Shapes (Similar Exit Area)', fontsize=16, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Streamwise Position x', fontsize=14)
    axes[1].set_ylabel('Mach Number', fontsize=14)
    axes[1].set_title('Corresponding Mach Number Distributions', fontsize=16, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/02_shape_comparison.png', dpi=150)
    print(f"Saved: 02_shape_comparison.png")

    # ==============================================
    # 图3: 马赫数等高线 - 喷管形状可视化
    # ==============================================
    print("Generating nozzle contour visualization...")
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    axes = axes.flatten()

    for plot_idx, sample_idx in enumerate(selected[:6]):
        ax = axes[plot_idx]
        A = dataset.area_profiles[sample_idx].numpy()
        Ma = dataset.mach_profiles[sample_idx].numpy()
        x = dataset.x

        # 绘制喷管轮廓
        y_upper = A / 2
        y_lower = -A / 2

        # 填充喷管区域
        ax.fill_between(x, y_lower, y_upper, alpha=0.3, color='lightgray')
        ax.plot(x, y_upper, 'k-', linewidth=2)
        ax.plot(x, y_lower, 'k-', linewidth=2)

        # 用颜色表示马赫数
        for i in range(len(x) - 1):
            ax.fill_between([x[i], x[i+1]], [y_lower[i], y_lower[i+1]], [y_upper[i], y_upper[i+1]],
                           color=plt.cm.jet((Ma[i] - 1) / 2.5), alpha=0.7)

        ax.set_xlabel('Streamwise Position x', fontsize=11)
        ax.set_ylabel('Nozzle Radius (normalized)', fontsize=11)
        ax.set_title(f'Ma Distribution (A_exit = {A[-1]:.2f})', fontsize=13, fontweight='bold')
        ax.set_ylim(-3.5, 3.5)
        ax.grid(True, alpha=0.2)

    # 颜色条
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=1, vmax=3.5))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation='horizontal', fraction=0.05, pad=0.08)
    cbar.set_label('Mach Number', fontsize=14)

    plt.suptitle('Nozzle Contours with Mach Number Coloring', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/03_nozzle_contours.png', dpi=150)
    print(f"Saved: 03_nozzle_contours.png")

    # ==============================================
    # 图4: 面积-马赫关系散点图
    # ==============================================
    print("Generating scatter plot...")
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # 所有样本点
    for i in range(100):
        A = dataset.area_profiles[i].numpy()
        Ma = dataset.mach_profiles[i].numpy()
        ax.scatter(A, Ma, s=10, alpha=0.3, color='blue')

    # 理论曲线
    A_theory = np.linspace(1.0, 6.0, 200)
    Ma_theory = [dataset.mach_from_area_ratio(a) for a in A_theory]
    ax.plot(A_theory, Ma_theory, 'r-', linewidth=3, label='Theoretical Curve', alpha=0.8)

    ax.set_xlabel('Area Ratio A/A*', fontsize=14)
    ax.set_ylabel('Mach Number', fontsize=14)
    ax.set_title('Area Ratio vs Mach Number\n(All Sample Points Overlaid)', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/04_area_mach_scatter.png', dpi=150)
    print(f"Saved: 04_area_mach_scatter.png")

    # ==============================================
    # 图5: 马赫数导数分析
    # ==============================================
    print("Generating derivative analysis...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for sample_idx in selected[:6]:
        A = dataset.area_profiles[sample_idx].numpy()
        Ma = dataset.mach_profiles[sample_idx].numpy()
        x = dataset.x

        dA_dx = np.gradient(A, x)
        dMa_dx = np.gradient(Ma, x)

        axes[0].plot(Ma, dA_dx, 'o-', markersize=3, linewidth=2, label=f'A_exit = {A[-1]:.2f}')
        axes[1].plot(Ma, dMa_dx, 'o-', markersize=3, linewidth=2, label=f'A_exit = {A[-1]:.2f}')

    axes[0].set_xlabel('Mach Number', fontsize=14)
    axes[0].set_ylabel('dA/dx', fontsize=14)
    axes[0].set_title('Area Gradient vs Mach Number', fontsize=16, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Mach Number', fontsize=14)
    axes[1].set_ylabel('dMa/dx', fontsize=14)
    axes[1].set_title('Mach Number Gradient vs Mach Number', fontsize=16, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/05_gradient_analysis.png', dpi=150)
    print(f"Saved: 05_gradient_analysis.png")

    # ==============================================
    # 图6: 面积分布形状分类展示
    # ==============================================
    print("Generating shape type comparison...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    shape_names = ['Linear', 'Quadratic', 'Cubic', 'Power', 'Exponential', 'Sigmoid']

    # 为每种形状类型找样本（通过特征识别）
    shape_samples = {name: None for name in shape_names}

    for i in range(len(dataset)):
        A = dataset.area_profiles[i].numpy()
        x = dataset.x
        x_norm = x / dataset.L

        # 简单的形状分类
        # 计算二阶导数
        d2 = np.gradient(np.gradient(A, x), x)

        if shape_samples['Linear'] is None and np.std(d2) < 0.1:
            shape_samples['Linear'] = i
        elif shape_samples['Quadratic'] is None and abs(np.mean(d2) - 2) < 1:
            shape_samples['Quadratic'] = i
        elif shape_samples['Power'] is None:
            shape_samples['Power'] = i
        elif shape_samples['Exponential'] is None:
            shape_samples['Exponential'] = i
        elif shape_samples['Sigmoid'] is None:
            shape_samples['Sigmoid'] = i
        elif shape_samples['Cubic'] is None:
            shape_samples['Cubic'] = i

    for ax, shape_name in zip(axes.flatten(), shape_names):
        idx = shape_samples[shape_name]
        if idx is None:
            idx = np.random.randint(len(dataset))

        A = dataset.area_profiles[idx].numpy()
        Ma = dataset.mach_profiles[idx].numpy()
        x = dataset.x

        ax2 = ax.twinx()
        ax.plot(x, A, 'b-', linewidth=3, label='Area')
        ax2.plot(x, Ma, 'r-', linewidth=3, label='Mach')

        ax.set_xlabel('x', fontsize=11)
        ax.set_ylabel('A/A*', fontsize=11, color='b')
        ax2.set_ylabel('Ma', fontsize=11, color='r')
        ax.set_title(f'{shape_name} Profile\nA_exit = {A[-1]:.2f}, Ma_exit = {Ma[-1]:.2f}',
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left')
        ax2.legend(loc='lower right')

    plt.suptitle('Different Types of Nozzle Wall Shapes', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/06_shape_types.png', dpi=150)
    print(f"Saved: 06_shape_types.png")

    plt.close('all')
    print("\n" + "="*60)
    print("ALL VISUALIZATIONS GENERATED!")
    print("="*60)
    print(f"Location: {save_dir}")


if __name__ == "__main__":
    create_visualizations()
