import argparse
import os
import yaml
import shutil

# [第一道鎖] 設定環境變數，強制關閉 WandB
os.environ['WANDB_MODE'] = 'disabled'

# 定義專案路徑
BASE_DIR = os.getcwd()
FLDET_DIR = os.path.join(BASE_DIR, 'FLDet')
TASKS_FILE = os.path.join(FLDET_DIR, 'ultralytics/nn/tasks.py')

def switch_loss_implementation(mode):
    """
    根據實驗模式，修改 tasks.py 以指向正確的 Loss 實作檔案
    (這就像是切換鐵軌的轉轍器)
    """
    print(f"🔌 正在切換 Loss 實作模式: {mode} ...")
    
    if not os.path.exists(TASKS_FILE):
        raise FileNotFoundError(f"找不到 tasks.py: {TASKS_FILE}")

    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()

    # 重置 import (先清乾淨)
    content = content.replace("from ultralytics.utils.loss_combo", "from ultralytics.utils.loss")
    content = content.replace("from ultralytics.utils.loss_wiou", "from ultralytics.utils.loss")
    
    target_import = "from ultralytics.utils.loss" # Default (Baseline)

    if mode == 'combo':
        # 指向我們在 setup_env 中生成的 loss_combo.py
        target_import = "from ultralytics.utils.loss_combo"
        new_line = f"{target_import} import v8DetectionLoss"
        # 替換邏輯：把原本的 import 換成我們的
        content = content.replace("from ultralytics.utils.loss import v8DetectionLoss", new_line)
        
    elif mode == 'baseline':
        # 保持原樣，不做額外替換
        pass

    # 寫回檔案
    with open(TASKS_FILE, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ 已切換至 {mode} 模式。")

def prepare_dataset():
    """確保 VisDrone 設定檔存在並下載測試圖片"""
    yaml_file = os.path.join(FLDET_DIR, 'ultralytics/cfg/datasets/VisDrone_test.yaml')
    if not os.path.exists(yaml_file):
        print("⚠️ 警告：找不到 VisDrone_test.yaml，請確認 FLDet 是否完整。")
        return

    # 修正 YAML 路徑 (假設資料集在 datasets/VisDrone)
    with open(yaml_file, 'r') as f:
        data = yaml.safe_load(f)
    
    # 指向當前目錄下的 datasets
    data['path'] = os.path.join(BASE_DIR, 'datasets/VisDrone')
    if 'test' in data:
        data['test'] = 'VisDrone2019-DET-test-dev/images'
        
    with open(yaml_file, 'w') as f:
        yaml.dump(data, f)
        
    # 下載測試用圖片 (Bus)
    assets_dir = os.path.join(FLDET_DIR, 'ultralytics/assets')
    os.makedirs(assets_dir, exist_ok=True)
    if not os.path.exists(os.path.join(assets_dir, 'bus.jpg')):
        os.system(f"wget -q -O {assets_dir}/bus.jpg https://ultralytics.com/images/bus.jpg")

def run_training(mode, epochs=30, device='0'):
    """執行 YOLO 訓練指令"""
    print(f"🚀 開始執行訓練: {mode} (Epochs: {epochs}, Device: {device})")
    
    # [第二道鎖] 使用 YOLO CLI 更新設定，永久關閉 wandb
    print("🔒 正在強制關閉 wandb logging...")
    os.system("yolo settings wandb=False > /dev/null 2>&1")
    
    # 確保在 FLDet 目錄下執行
    os.chdir(FLDET_DIR)
    
    cmd = (
        f"yolo detect train "
        f"data=ultralytics/cfg/datasets/VisDrone_test.yaml "
        f"model=ultralytics/cfg/models/FLDet/FLDet-N.yaml "
        f"imgsz=640 "
        f"device={device} "
        f"optimizer=SGD "
        f"batch=8 "
        f"lr0=0.02 "
        f"name=run_{mode} "
        f"epochs={epochs} "
        f"save_json=True "
        f"decay_aug=True"
    )
    
    os.system(cmd)

if __name__ == "__main__":
    # 設定命令列參數
    parser = argparse.ArgumentParser(description="FLDet 實驗訓練控制器")
    parser.add_argument('--mode', type=str, choices=['baseline', 'combo', 'wiou'], required=True, help='選擇實驗模式')
    parser.add_argument('--epochs', type=int, default=30, help='訓練輪數')
    parser.add_argument('--device', type=str, default='0', help='運算裝置 (例如: 0 代表 GPU, cpu 代表 CPU)')
    
    args = parser.parse_args()

    # [新增功能] 自動偵測 GPU
    # 如果使用者預設使用 GPU (device='0') 但環境只有 CPU，則自動切換
    if args.device == '0':
        try:
            import torch
            if not torch.cuda.is_available():
                print("⚠️ 警告：檢測不到 GPU，自動切換至 CPU 模式 (device='cpu') 以避免報錯...")
                args.device = 'cpu'
        except ImportError:
            pass # 如果連 torch 都沒裝，後續指令會自然報錯，這裡不做處理
    
    prepare_dataset()
    switch_loss_implementation(args.mode)
    run_training(args.mode, args.epochs, args.device)