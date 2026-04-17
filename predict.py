import sys
import os
import shutil
from pathlib import Path
import torch

# ====================== 路径配置 ======================
WEIGHTS = "E:/yolov5text/yolov/runs/train/exp18/weights/best.pt"
SOURCE_FOLDER = "C:/Users/xc/Desktop/jpgnow"
CONF_THRES = 0.25
TRAIN_IMAGES = "C:/Users/xc/Desktop/predictimagesave"
TRAIN_LABELS = "C:/Users/xc/Desktop/predictlabelsave"
# ======================================================

sys.path.insert(0, str(Path(__file__).parent))

from utils.general import non_max_suppression, scale_coords
from models.experimental import attempt_load
from utils.datasets import LoadImages

SAVE_ROOT = "runs/detect/onekey_large_files"
LABEL_DIR = os.path.join(SAVE_ROOT, "labels")

def run_inference():
    print("\n🚀 开始推理大文件图片...")
    os.makedirs(LABEL_DIR, exist_ok=True)

    # 加载模型
    model = attempt_load(WEIGHTS, map_location='cpu')
    model.eval()

    img_paths = list(Path(SOURCE_FOLDER).rglob("*.[jp][pn]g"))
    print(f"✅ 找到 {len(img_paths)} 张图片")

    for path in img_paths:
        dataset = LoadImages(str(path))
        for img_path, img, im0, vid_cap in dataset:
            # ✅ 修复：老版YOLO必须转tensor
            img = torch.from_numpy(img).float() / 255.0
            if len(img.shape) == 3:
                img = img.unsqueeze(0)

            pred = model(img)[0]
            pred = non_max_suppression(pred, CONF_THRES, 0.45)

            label_path = os.path.join(LABEL_DIR, Path(img_path).stem + ".txt")
            with open(label_path, "w", encoding="utf-8") as f:
                for i, det in enumerate(pred):
                    if len(det):
                        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
                        h, w = im0.shape[:2]
                        for *xyxy, conf, cls in det:
                            x1, y1, x2, y2 = xyxy
                            x = (x1 + x2) / 2 / w
                            y = (y1 + y2) / 2 / h
                            bw = (x2 - x1) / w
                            bh = (y2 - y1) / h
                            f.write(f"{int(cls)} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n")

    print("✅ 推理完成！")

def clean_empty_labels():
    print("\n🧹 清理空标签...")
    del_count = 0
    for f in os.listdir(LABEL_DIR):
        p = os.path.join(LABEL_DIR, f)
        if not f.endswith(".txt"):
            continue
        if os.path.getsize(p) == 0:
            os.remove(p)
            del_count += 1
    print(f"✅ 已删除 {del_count} 个空标签")

def merge_to_train():
    print("\n🔗 合并到训练集...")
    os.makedirs(TRAIN_IMAGES, exist_ok=True)
    os.makedirs(TRAIN_LABELS, exist_ok=True)
    label_files = [f for f in os.listdir(LABEL_DIR) if f.endswith(".txt")]
    success = 0

    for label in label_files:
        shutil.copy(os.path.join(LABEL_DIR, label), TRAIN_LABELS)
        name = label[:-4]
        img_jpg = os.path.join(SOURCE_FOLDER, name + ".jpg")
        img_png = os.path.join(SOURCE_FOLDER, name + ".png")
        if os.path.exists(img_jpg):
            shutil.copy(img_jpg, TRAIN_IMAGES)
            success += 1
        elif os.path.exists(img_png):
            shutil.copy(img_png, TRAIN_IMAGES)
            success += 1

    print(f"\n🎉 全部完成！处理了 {success} 张图片")

if __name__ == "__main__":
    run_inference()
    clean_empty_labels()
    merge_to_train()