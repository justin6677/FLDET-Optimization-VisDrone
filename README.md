FLDet Optimization for Drone Imagery: Loss Function Engineering & Efficiency Analysis

基於 FLDet 的無人機物件偵測優化：Loss Function 改良與輕量化效率分析

📖 專案概述 (Overview)

本專案基於 FLDet (A Lightweight Anchor-free Object Detection for Drone Imagery) 進行復現與優化。針對無人機視角中小物件難以偵測的問題，我們重新設計了 Loss Function，結合 Focal Loss 與 NWD (Normalized Wasserstein Distance)，並與最新的 YOLOv8-N 進行了詳細的效能對比。

核心貢獻

FLDet 復現：解決 NumPy 版本衝突與 PyTorch 權限問題，成功復現原作者架構。

Loss Function 優化 (Combo Strategy)：

分類分支：引入 Focal Loss 解決正負樣本不平衡。

回歸分支：引入 NWD Loss 優化對微小物件（Tiny Objects）的定位能力。

效率分析：證明 FLDet 在參數效率 (mAP per Million Params) 上優於 YOLOv8-N，更適合嵌入式無人機環境。

📊 實驗結果 (Experimental Results)

我們進行了五組實驗，並與 YOLOv8-N 進行基準測試。

Experiment      Method           Loss Function    mAP50 (%)   Params (M)  Efficiency Score

Baseline        FLDet Original   BCE + CIoU        24.3        1.17         20.7

Exp D (Ours)    FLDet Combo      Focal + NWD       24.5        1.17         20.9 (Best)

Benchmark       YOLOv8-Nano      BCE + CIoU + DFL  30.7        3.01         10.2

結論：雖然 YOLOv8-N 的絕對準確率較高，但 FLDet 的參數量僅為其 1/3。我們的 Combo 版本在保持極致輕量化的同時，提升了 Baseline 的準確率，使其成為效率之王 (Efficiency King)。

🛠️ 安裝與環境設置 (Installation)

由於 FLDet 依賴特定的舊版環境，我們提供了一鍵安裝腳本來處理版本衝突與源碼修補。

# 1. Clone 本專案 (請將 '你的帳號' 替換為實際使用者名稱)
git clone [https://github.com/你的帳號/FLDET-Optimization-VisDrone.git](https://github.com/你的帳號/FLDET-Optimization-VisDrone.git)
cd FLDET-Optimization-VisDrone

# 2. 執行自動化環境建置 (包含降級 NumPy, Patching Source Code)
# ⚠️ 注意：此腳本會移除當前環境的 numpy/scipy 並安裝指定版本
python setup_fldet_env.py


🚀 訓練模型 (Training)

使用 train_manager.py 來執行不同階段的實驗：

# 執行 Baseline 訓練 (原始 FLDet)
python train_manager.py --mode baseline

# 執行最終優化版 (Combo: Focal + NWD)
python train_manager.py --mode combo

# 執行 WIoU 實驗版本
python train_manager.py --mode wiou


📈 結果視覺化 (Visualization)

生成論文級別的對比圖表（效率分析、雷達圖）：

python analysis_plots.py


📂 檔案結構說明

setup_fldet_env.py: 自動化環境建置與源碼注入腳本 (Monkey Patching)。

train_manager.py: 訓練流程控制器，負責切換 Loss 實作與執行 YOLO 指令。

analysis_plots.py: 實驗數據視覺化工具，生成比較圖表。

README.md: 專案說明文件。

Reference

Original FLDet: https://github.com/wsy-yjys/FLDet

VisDrone Dataset: http://aiskyeye.com/