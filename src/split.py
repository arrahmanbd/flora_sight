import os
import random
import shutil

TRAIN_DIR = "src/data/train"
VAL_DIR = "src/data/val"

# percentage range for splitting
SPLIT_MIN = 0.20
SPLIT_MAX = 0.30

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def split_data():
    # Ensure val directory exists
    ensure_dir(VAL_DIR)

    # Loop through each flower class (folder)
    for class_name in os.listdir(TRAIN_DIR):
        class_train_path = os.path.join(TRAIN_DIR, class_name)

        # Skip non-directory items
        if not os.path.isdir(class_train_path):
            continue

        # Create same folder in val/
        class_val_path = os.path.join(VAL_DIR, class_name)
        ensure_dir(class_val_path)

        # List all images in the class folder
        images = [
            f for f in os.listdir(class_train_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        if len(images) == 0:
            print(f"⚠️ Skipping {class_name}: no images found.")
            continue

        # Choose random 20–30% number
        split_ratio = random.uniform(SPLIT_MIN, SPLIT_MAX)
        num_to_copy = max(1, int(len(images) * split_ratio))

        # Randomly select images
        images_to_copy = random.sample(images, num_to_copy)

        print(f"📁 Class: {class_name}")
        print(f"   Total: {len(images)}")
        print(f"   Copying {num_to_copy} images → val/{class_name}")

        # Copy images
        for img in images_to_copy:
            src_path = os.path.join(class_train_path, img)
            dst_path = os.path.join(class_val_path, img)
            shutil.copy2(src_path, dst_path)

    print("\n🎉 Splitting complete! Validation set created.")

if __name__ == "__main__":
    split_data()
