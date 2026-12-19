# Splits a Roboflow export (train/ only) into an 80/20 train/val set for YOLO.
# Drafted with AI assistance. The split used for training was done by hand;
# this script has since been fixed (label filenames were built incorrectly).
import os
import random
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# 1. THE ROOT (Using your confirmed folder name)
root_dir = str(BASE_DIR / "datasets" / "Pistols.v1-resize-416x416.yolo26")

# 2. THE SOURCES (Where your data is hiding right now)
sources = [
    {
        "img": os.path.join(root_dir, "train", "images"),
        "lbl": os.path.join(root_dir, "train", "labels")
    }
]

# 3. THE TARGET (Where the 80/20 mix will be created)
output_root = str(BASE_DIR / "datasets" / "Final_Prototype")

# --- START THE ACTION ---

# A. Create the new folder structure
for s in ['train', 'val']:
    os.makedirs(os.path.join(output_root, s, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_root, s, "labels"), exist_ok=True)

# B. Collect all files from your sources
all_pairs = []
for source in sources:
    if os.path.exists(source["img"]):
        images = [f for f in os.listdir(source["img"]) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        print(f"✅ Found {len(images)} images in {os.path.basename(source['img'])}")

        for img_name in images:
            img_path = os.path.join(source["img"], img_name)
            file_label_name = os.path.splitext(img_name)[0]
            label_name = f"{file_label_name}.txt"
            lbl_path = os.path.join(source["lbl"], label_name)
            all_pairs.append((img_path, lbl_path))
    else:
        print(f"❌ Skipping: Could not find folder {source['img']}")

# C. Shuffle and Split 80/20
random.seed(42)
random.shuffle(all_pairs)
train_limit = int(len(all_pairs) * 0.8)


# D. COPY THE FILES (The part that makes changes)
def copy_to_destination(data_list, folder_name):
    print(f"Copying {len(data_list)} files to {folder_name}...")
    for img_src, lbl_src in data_list:
        # Copy image
        shutil.copy(img_src, os.path.join(output_root, folder_name, "images", os.path.basename(img_src)))
        # Copy label or create empty
        if os.path.exists(lbl_src):
            shutil.copy(lbl_src, os.path.join(output_root, folder_name, "labels", os.path.basename(lbl_src)))
        else:
            with open(os.path.join(output_root, folder_name, "labels", os.path.basename(lbl_src)), 'w') as f:
                pass


copy_to_destination(all_pairs[:train_limit], "train")
copy_to_destination(all_pairs[train_limit:], "val")

print(f"\n🚀 ALL DONE! Check this folder: {output_root}")
