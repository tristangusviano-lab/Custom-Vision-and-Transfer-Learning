import hashlib
import shutil
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "dataset_split"

CLASSES = ["mouse", "phone", "bottle"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

TRAIN_RATIO = 0.8
VALIDATION_RATIO = 0.1
TEST_RATIO = 0.1


# ==========================================
# DUPLICATE DETECTION
# ==========================================

def get_image_hash(image_path):
    with open(image_path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def remove_exact_duplicates(images, class_name):
    unique_images = []
    hashes = {}

    for image_path in images:
        image_hash = get_image_hash(image_path)

        if image_hash in hashes:
            print(
                f"Duplicate detected in {class_name}: "
                f"{image_path.name} matches "
                f"{hashes[image_hash].name}"
            )
        else:
            hashes[image_hash] = image_path
            unique_images.append(image_path)

    removed = len(images) - len(unique_images)

    if removed > 0:
        print(f"Removed {removed} exact duplicate(s).")

    return unique_images


# ==========================================
# DATASET SPLITTING
# ==========================================

def split_images(images):
    # Keep capture order so adjacent frames are not interleaved across splits.
    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VALIDATION_RATIO)

    return {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }


# ==========================================
# MAIN
# ==========================================

def main():
    print("========== DATASET SPLITTING ==========")

    # Prevent accidental duplicate splitting
    if OUTPUT_DIR.exists():
        print("\nError: dataset_split already exists.")
        print("Remove the existing dataset_split folder")
        print("before running this script again.")
        return

    # Check source directory
    if not SOURCE_DIR.is_dir():
        print(f"\nError: Source folder not found: {SOURCE_DIR}")
        return

    # Validate all class folders before copying anything
    class_images = {}

    for class_name in CLASSES:
        class_folder = SOURCE_DIR / class_name

        if not class_folder.is_dir():
            print(f"\nError: Missing folder: {class_folder}")
            return

        images = sorted(
            (
                file for file in class_folder.iterdir()
                if file.is_file()
                and file.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda path: path.name.lower()
        )

        print(f"\n{class_name.upper()}")
        print(f"Original images: {len(images)}")

        # Remove exact duplicates
        images = remove_exact_duplicates(images, class_name)

        if len(images) < 10:
            print(
                f"Error: Not enough unique images "
                f"in {class_name}."
            )
            return

        class_images[class_name] = images

    # Split and copy images
    for class_name in CLASSES:
        images = class_images[class_name]

        splits = split_images(images)

        print(f"\n========== {class_name.upper()} ==========")

        for split_name, split_images_list in splits.items():
            destination = (
                OUTPUT_DIR / split_name / class_name
            )

            destination.mkdir(
                parents=True,
                exist_ok=True
            )

            for image_path in split_images_list:
                shutil.copy2(
                    image_path,
                    destination / image_path.name
                )

            print(
                f"{split_name.capitalize()}: "
                f"{len(split_images_list)} images"
            )

    # Final summary
    print("\n========== SPLITTING SUMMARY ==========")

    for split_name in ["train", "validation", "test"]:
        total = sum(
            len(list(
                (OUTPUT_DIR / split_name / class_name).iterdir()
            ))
            for class_name in CLASSES
        )

        print(f"{split_name.capitalize()}: {total} images")

    print("\nDataset splitting completed successfully!")


if __name__ == "__main__":
    main()
