import os
import sys
import subprocess
import shutil

class EnvironmentManager:
    """
    FLDet 環境自動化建置工具 (Python 3.12+ 最終修復版)
    負責處理：套件降級、Git Clone、檔案權限修復、Loss Function 代碼注入
    """
    
    def __init__(self, work_dir='.'):
        # 設定工作目錄與 FLDet 路徑
        self.work_dir = os.path.abspath(work_dir)
        self.fldet_dir = os.path.join(self.work_dir, 'FLDet')
        self.ultralytics_dir = os.path.join(self.fldet_dir, 'ultralytics')

    def run_command(self, command):
        """執行 Shell 指令並檢查錯誤"""
        print(f"⚙️ 執行: {command}")
        try:
            subprocess.check_call(command, shell=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ 指令執行失敗: {e}")
            sys.exit(1)

    def fix_dependencies(self):
        """[Step 1] 修復依賴 (針對 Python 3.12 進行放寬)"""
        print("\n🔧 [1/5] 正在配置 Python 依賴環境...")
        
        # 修正重點：
        # 1. 每個套件單獨加上雙引號，避免 Shell 誤判 > < 符號
        # 2. numpy 必須 < 2.0.0 (YOLOv8 核心限制)
        # 3. 其他套件改為 >= 以增加相容性
        pkgs = '"numpy<2.0.0" "matplotlib>=3.7.1" "scipy>=1.10.1" "pandas>=2.0.3"'
        
        # 這裡不需要再外層加引號，直接傳入即可
        self.run_command(f"pip install --force-reinstall --no-cache-dir {pkgs}")
        print("✅ 基礎依賴安裝完成。")

    def clone_and_install_fldet(self):
        """[Step 2] 下載 FLDet 並以編輯模式安裝"""
        print("\n📦 [2/5] 下載並安裝 FLDet...")
        if not os.path.exists(self.fldet_dir):
            self.run_command("git clone https://github.com/wsy-yjys/FLDet.git")
        
        # 進入 FLDet 目錄安裝，使用 --no-deps 防止它自動升級 NumPy
        os.chdir(self.fldet_dir)
        self.run_command("pip install --no-deps -e .")
        # 關閉 wandb 登入提示
        os.environ["WANDB_MODE"] = "disabled"
        os.chdir(self.work_dir)
        print("✅ FLDet 安裝完成。")

    def apply_security_patches(self):
        """[Step 3] 修復 PyTorch 權限 (weights_only=False) 與 RayTune 錯誤"""
        print("\n🛡️ [3/5] 應用安全性與相容性補丁...")
        
        # 1. 修正 tasks.py 和 torch_utils.py 的 load 權限
        files_to_patch = [
            os.path.join(self.ultralytics_dir, 'nn/tasks.py'),
            os.path.join(self.ultralytics_dir, 'utils/torch_utils.py')
        ]
        
        for file_path in files_to_patch:
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # 替換舊版 load 語法，加入 weights_only=False
                new_content = content.replace(
                    "map_location=torch.device('cpu'))", 
                    "map_location=torch.device('cpu'), weights_only=False)"
                ).replace(
                    "map_location='cpu')",
                    "map_location='cpu', weights_only=False)"
                )
                
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(new_content)
                print(f"  └─ 已修復: {os.path.basename(file_path)}")

        # 2. 封印 RayTune (避免 Kaggle/Colab 環境報錯)
        ray_file = os.path.join(self.ultralytics_dir, 'utils/callbacks/raytune.py')
        os.makedirs(os.path.dirname(ray_file), exist_ok=True)
        # 寫入一個空的 callback 函式
        with open(ray_file, 'w', encoding='utf-8') as f:
            f.write("def on_fit_epoch_end(trainer):\n    pass\ncallbacks = {'on_fit_epoch_end': on_fit_epoch_end}")
        print("  └─ 已封印 RayTune。")

    def inject_custom_losses(self):
        """[Step 4] 注入自定義 Loss (Combo: Focal + NWD)"""
        print("\n💉 [4/5] 注入自定義 Loss Function (Combo 版本)...")
        
        src_loss_path = os.path.join(self.ultralytics_dir, 'utils/loss.py')
        dst_loss_path = os.path.join(self.ultralytics_dir, 'utils/loss_combo.py')
        
        if not os.path.exists(src_loss_path):
            print(f"❌ 找不到原始 Loss 檔案: {src_loss_path}")
            return

        with open(src_loss_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # --- NWD (Normalized Wasserstein Distance) 實作 ---
        nwd_code = """
import torch
import torch.nn as nn
import torch.nn.functional as F

def wasserstein_loss(pred_ltrb, target_ltrb, eps=1e-7, constant=12.5):
    ''' NWD Loss: 針對小物件優化的距離度量 '''
    p_w = pred_ltrb[:, 2] + pred_ltrb[:, 0]
    p_h = pred_ltrb[:, 3] + pred_ltrb[:, 1]
    p_cx = (pred_ltrb[:, 2] - pred_ltrb[:, 0]) / 2
    p_cy = (pred_ltrb[:, 3] - pred_ltrb[:, 1]) / 2

    t_w = target_ltrb[:, 2] + target_ltrb[:, 0]
    t_h = target_ltrb[:, 3] + target_ltrb[:, 1]
    t_cx = (target_ltrb[:, 2] - target_ltrb[:, 0]) / 2
    t_cy = (target_ltrb[:, 3] - target_ltrb[:, 1]) / 2

    w2 = torch.pow(p_cx - t_cx, 2) + torch.pow(p_cy - t_cy, 2) + \\
         torch.pow((p_w - t_w) / 2, 2) + torch.pow((p_h - t_h) / 2, 2)

    nwd = torch.exp(-torch.sqrt(w2 + eps) / constant)
    return 1.0 - nwd

class BboxLoss_Combo(nn.Module):
    ''' 融合了 Focal Loss 與 NWD 的 BboxLoss '''
    def __init__(self, reg_max, use_dfl=False):
        super().__init__()
        self.reg_max = reg_max
        self.use_dfl = use_dfl
        self.nwd_ratio = 0.5  # NWD 與 IoU 的混合權重

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_iou = 1.0 - iou
        
        # 計算 NWD Loss
        loss_nwd = wasserstein_loss(bbox2dist(anchor_points[fg_mask], pred_bboxes[fg_mask], self.reg_max), 
                                    bbox2dist(anchor_points[fg_mask], target_bboxes[fg_mask], self.reg_max))
        
        # 混合 Loss
        loss_box = (1 - self.nwd_ratio) * loss_iou + self.nwd_ratio * loss_nwd
        loss_box = (loss_box * weight).sum() / target_scores_sum

        if self.use_dfl:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.reg_max)
            loss_dfl = self._df_loss(pred_dist[fg_mask].view(-1, self.reg_max + 1), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_box, loss_dfl
"""
        # 1. 插入 NWD 函數到 import 區塊後
        split_point = "import torch.nn.functional as F"
        if split_point in content:
            parts = content.split(split_point)
            content = parts[0] + split_point + "\n" + nwd_code + "\n" + parts[1]
        
        # 2. 替換 Focal Loss
        content = content.replace(
            "self.bce = nn.BCEWithLogitsLoss(reduction='none')", 
            "self.bce = FocalLoss()"
        )
        
        # 3. 停用舊的 BboxLoss (改名)
        content = content.replace("class BboxLoss(nn.Module):", "class BboxLoss_Old(nn.Module):")
        content = content.replace("class BboxLoss_Combo(nn.Module):", "class BboxLoss(nn.Module):")

        with open(dst_loss_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ loss_combo.py 生成完畢 (Focal + NWD)。")

    def run(self):
        self.fix_dependencies()
        self.clone_and_install_fldet()
        self.apply_security_patches()
        self.inject_custom_losses()
        print("\n🚀 環境準備就緒！可以使用 train_manager.py 開始訓練。")

if __name__ == "__main__":
    env = EnvironmentManager()
    env.run()