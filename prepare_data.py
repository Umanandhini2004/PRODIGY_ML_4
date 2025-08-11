import os
import shutil
import random

# paths
RAW_DATA = "leapGestRecog"  # folder containing 00, 01, 02...
OUTPUT_DIR = "data"

gestures = [
    "01_palm", "02_l", "03_fist", "04_fist_moved", "05_thumb",
    "06_index", "07_ok", "08_palm_moved", "09_c", "10_down"
]

# Create train/val/test folders
splits = ["train", "val", "test"]
for split in splits:
    for gesture in gestures:
        os.makedirs(os.path.join(OUTPUT_DIR, split, gesture), exist_ok=True)

# Collect all images per gesture
for gesture in gestures:
    all_images = []
    for person_folder in os.listdir(RAW_DATA):
        person_path = os.path.join(RAW_DATA, person_folder)
        gesture_path = os.path.join(person_path, gesture)
        if os.path.exists(gesture_path):
            for img in os.listdir(gesture_path):
                all_images.append(os.path.join(gesture_path, img))

    # Shuffle and split
    random.shuffle(all_images)
    train_end = int(0.7 * len(all_images))
    val_end = int(0.85 * len(all_images))

    train_imgs = all_images[:train_end]
    val_imgs = all_images[train_end:val_end]
    test_imgs = all_images[val_end:]

    # Move files
    for img in train_imgs:
        shutil.copy(img, os.path.join(OUTPUT_DIR, "train", gesture))
    for img in val_imgs:
        shutil.copy(img, os.path.join(OUTPUT_DIR, "val", gesture))
    for img in test_imgs:
        shutil.copy(img, os.path.join(OUTPUT_DIR, "test", gesture))

print("Data prepared in 'data/' folder.")
