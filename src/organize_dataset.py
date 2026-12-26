import os
import shutil
import random
from pathlib import Path

##Set Paths and Parameters##

# Path to the folder containing the 82 class folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets"
data_dir = DATASET_ROOT / "handwritten_math_symbols" / "extracted_images"

# Paths for the new training and validation directories
train_dir = DATASET_ROOT / "train"
val_dir = DATASET_ROOT / "validation"

# Split ratio
split_ratio = 0.8  # 80% for training, 20% for validation

##Create Training and Validation Folders##
# Create the train and validation directories if they don't exist
for dir_path in [train_dir, val_dir]:
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

##Get Class Names##
classes = []
for d in os.listdir(data_dir):
    if os.path.isdir(os.path.join(data_dir, d)):
        classes.append(d)

print(classes)
print(len(classes))

##Iterate Over Each Class and Split the Data##
for cls in classes:
    cls_dir = os.path.join(data_dir, cls)
    images = os.listdir(cls_dir)
    random.shuffle(images)  # Shuffle the images to ensure randomness

    # Calculate the split index
    split_index = int(len(images) * split_ratio)
    train_images = images[:split_index]
    val_images = images[split_index:]

    # Create class directories in train and validation folders
    train_cls_dir = os.path.join(train_dir, cls)
    val_cls_dir = os.path.join(val_dir, cls)
    os.makedirs(train_cls_dir, exist_ok=True)
    os.makedirs(val_cls_dir, exist_ok=True)

    # Copy training images
    for img in train_images:
        src = os.path.join(cls_dir, img)
        dst = os.path.join(train_cls_dir, img)
        shutil.copyfile(src, dst)

    # Copy validation images
    for img in val_images:
        src = os.path.join(cls_dir, img)
        dst = os.path.join(val_cls_dir, img)
        shutil.copyfile(src, dst)

    print(f"Class '{cls}' organized: {len(train_images)} training images, {len(val_images)} validation images.")









