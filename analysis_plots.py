# analysis_plots.py
# 這個腳本負責繪製實驗結果圖表
import matplotlib.pyplot as plt
import numpy as np
import os

# 設定圖片輸出目錄
OUTPUT_DIR = 'plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def plot_performance_vs_size():
    """
    [圖表 1] 效能與大小對決 (Performance vs. Size)
    證明：雖然分數稍低，但體積極小
    """
    models = ['YOLOv8-N', 'FLDet (Baseline)', 'FLDet (Combo)']
    map50 = [30.7, 24.3, 24.5]       # mAP50 (%)
    params = [3.01, 1.17, 1.17]      # Params (M)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    x = np.arange(len(models))
    width = 0.4

    # 左軸：mAP50
    bars = ax1.bar(x, map50, width, label='mAP50 (%)', color='#BDC3C7', alpha=0.7)
    bars[2].set_color('#E74C3C')  # Combo (紅色代表我們的模型)
    bars[0].set_color('#7F8C8D')  # YOLOv8 (深灰色)

    ax1.set_ylabel('mAP50 Accuracy (%)', fontsize=12, fontweight='bold', color='#7F8C8D')
    ax1.set_ylim(0, 35)
    
    # 標示數值
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{height}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # 右軸：參數量
    ax2 = ax1.twinx()
    ax2.plot(x, params, color='#2980B9', marker='o', linewidth=3, markersize=10, label='Model Size (Params)')
    ax2.set_ylabel('Parameters (Millions)', fontsize=12, fontweight='bold', color='#2980B9')
    ax2.set_ylim(0, 4)

    # 標示參數數值
    for i, v in enumerate(params):
        ax2.text(i, v + 0.2, f'{v}M', ha='center', va='bottom', fontsize=11, fontweight='bold', color='#2980B9')

    plt.title('Trade-off: Accuracy vs. Model Size', fontsize=16, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(OUTPUT_DIR, 'chart1_performance_vs_size.png')
    plt.savefig(save_path, dpi=300)
    print(f"✅ 圖表 1 已儲存: {save_path}")

def plot_efficiency_king():
    """
    [圖表 2] 效率之王 (Model Efficiency)
    公式：mAP50 / Parameters
    """
    models = ['YOLOv8-N', 'FLDet (Baseline)', 'FLDet (Combo)']
    map50 = [30.7, 24.3, 24.5]
    params = [3.01, 1.17, 1.17]
    efficiency = [m / p for m, p in zip(map50, params)]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, efficiency, width=0.5)

    # 配色
    bars[0].set_color('#95a5a6') # YOLOv8
    bars[1].set_color('#2ecc71') # Baseline
    bars[2].set_color('#27ae60') # Combo (Winner)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{height:.1f}', ha='center', va='bottom', fontsize=14, fontweight='bold')

    plt.title('Model Efficiency (mAP per Million Params)', fontsize=16, fontweight='bold')
    plt.ylabel('Efficiency Score (Higher is Better)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.ylim(0, 25)
    
    save_path = os.path.join(OUTPUT_DIR, 'chart2_efficiency_king.png')
    plt.savefig(save_path, dpi=300)
    print(f"✅ 圖表 2 已儲存: {save_path}")

def plot_radar_comparison():
    """
    [圖表 3] 類別雷達圖
    """
    labels = ['Car', 'Bus', 'Truck', 'People', 'Bicycle', 'Motor', 'Pedestrian', 'Tricycle']
    baseline_scores = [65.9, 42.2, 21.5, 13.8, 6.7, 20.6, 23.7, 9.36]
    combo_scores =    [66.0, 43.2, 21.9, 14.0, 7.0, 21.2, 23.5, 8.49]

    # 雷達圖設定
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1] # 閉合

    baseline_scores += baseline_scores[:1]
    combo_scores += combo_scores[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    # 畫圖
    ax.plot(angles, baseline_scores, color='#3498db', linewidth=2, label='Baseline')
    ax.fill(angles, baseline_scores, color='#3498db', alpha=0.1)

    ax.plot(angles, combo_scores, color='#e74c3c', linewidth=2, label='Combo (Ours)')
    ax.fill(angles, combo_scores, color='#e74c3c', alpha=0.1)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=12, fontweight='bold')

    plt.title('Class-wise Improvement Analysis', fontsize=16, fontweight='bold', y=1.08)
    plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))

    save_path = os.path.join(OUTPUT_DIR, 'chart3_radar_comparison.png')
    plt.savefig(save_path, dpi=300)
    print(f"✅ 圖表 3 已儲存: {save_path}")

if __name__ == "__main__":
    plot_performance_vs_size()
    plot_efficiency_king()
    plot_radar_comparison()