"""
Dataset validation script.
Checks data integrity, image quality, and annotations.
"""

import argparse
import pandas as pd
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import pydicom


def parse_args():
    parser = argparse.ArgumentParser(description='Validate dataset')
    parser.add_argument('--annotations', type=str, default='data/annotations/labels.csv',
                       help='Path to annotations file')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Path to data directory')
    return parser.parse_args()


def check_file_existence(df, data_dir):
    """Check if all files in annotations exist."""
    print("\n[1/5] Checking file existence...")

    missing_files = []
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        file_path = Path(data_dir) / row['image_path']
        if not file_path.exists():
            missing_files.append(row['image_path'])

    if missing_files:
        print(f"❌ Found {len(missing_files)} missing files:")
        for f in missing_files[:10]:  # Show first 10
            print(f"   - {f}")
        if len(missing_files) > 10:
            print(f"   ... and {len(missing_files) - 10} more")
        return False
    else:
        print(f"✅ All {len(df)} files exist")
        return True


def check_image_readability(df, data_dir):
    """Check if images can be read properly."""
    print("\n[2/5] Checking image readability...")

    unreadable = []
    image_info = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        file_path = Path(data_dir) / row['image_path']

        if not file_path.exists():
            continue

        try:
            if file_path.suffix.lower() in ['.dcm', '.dicom']:
                # DICOM
                ds = pydicom.dcmread(str(file_path))
                img = ds.pixel_array
            else:
                # PNG/JPG
                img = cv2.imread(str(file_path))
                if img is None:
                    raise ValueError("Failed to read image")

            image_info.append({
                'path': row['image_path'],
                'shape': img.shape,
                'dtype': img.dtype
            })

        except Exception as e:
            unreadable.append((row['image_path'], str(e)))

    if unreadable:
        print(f"❌ Found {len(unreadable)} unreadable images:")
        for path, error in unreadable[:5]:
            print(f"   - {path}: {error}")
        return False
    else:
        print(f"✅ All images readable")

        # Print image stats
        shapes = [info['shape'] for info in image_info]
        print(f"\nImage statistics:")
        print(f"  Total images: {len(image_info)}")

        if shapes:
            heights = [s[0] for s in shapes]
            widths = [s[1] for s in shapes]
            print(f"  Height range: {min(heights)} - {max(heights)}")
            print(f"  Width range: {min(widths)} - {max(widths)}")

        return True


def check_annotations_completeness(df):
    """Check if annotations are complete."""
    print("\n[3/5] Checking annotation completeness...")

    required_columns = ['image_id', 'image_path', 'infection_status']
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        print(f"❌ Missing required columns: {missing_columns}")
        return False

    # Check for missing values
    missing_values = df[required_columns].isnull().sum()

    if missing_values.sum() > 0:
        print(f"❌ Found missing values:")
        for col, count in missing_values.items():
            if count > 0:
                print(f"   - {col}: {count} missing")
        return False
    else:
        print(f"✅ All required annotations complete")
        return True


def check_class_distribution(df):
    """Check class distribution."""
    print("\n[4/5] Checking class distribution...")

    if 'infection_status' not in df.columns:
        print("❌ No infection_status column found")
        return False

    class_dist = df['infection_status'].value_counts()

    print(f"\nClass distribution:")
    for label, count in class_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  Class {label}: {count} samples ({percentage:.1f}%)")

    # Check for severe imbalance
    if len(class_dist) > 0:
        min_class = class_dist.min()
        max_class = class_dist.max()
        imbalance_ratio = max_class / min_class if min_class > 0 else float('inf')

        if imbalance_ratio > 10:
            print(f"\n⚠️  Severe class imbalance detected (ratio: {imbalance_ratio:.1f}:1)")
            print("   Consider using class weights or resampling techniques")
        elif imbalance_ratio > 5:
            print(f"\n⚠️  Moderate class imbalance detected (ratio: {imbalance_ratio:.1f}:1)")
        else:
            print(f"\n✅ Class distribution is reasonable (ratio: {imbalance_ratio:.1f}:1)")

    return True


def check_duplicates(df):
    """Check for duplicate entries."""
    print("\n[5/5] Checking for duplicates...")

    # Check duplicate image_ids
    duplicate_ids = df[df.duplicated(subset=['image_id'], keep=False)]
    if len(duplicate_ids) > 0:
        print(f"❌ Found {len(duplicate_ids)} duplicate image_ids:")
        print(duplicate_ids[['image_id', 'image_path']].head())
        return False

    # Check duplicate image_paths
    duplicate_paths = df[df.duplicated(subset=['image_path'], keep=False)]
    if len(duplicate_paths) > 0:
        print(f"⚠️  Found {len(duplicate_paths)} duplicate image_paths:")
        print(duplicate_paths[['image_id', 'image_path']].head())

    if len(duplicate_ids) == 0 and len(duplicate_paths) == 0:
        print("✅ No duplicates found")

    return True


def main():
    args = parse_args()

    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)

    # Load annotations
    annotations_file = Path(args.annotations)

    if not annotations_file.exists():
        print(f"❌ Annotations file not found: {annotations_file}")
        print("\nPlease create an annotations file. See DATASET_PREPARATION.md")
        return

    print(f"\nLoading annotations from: {annotations_file}")
    df = pd.read_csv(annotations_file)
    print(f"Total samples: {len(df)}")

    # Run validation checks
    results = []

    results.append(check_file_existence(df, args.data_dir))
    results.append(check_image_readability(df, args.data_dir))
    results.append(check_annotations_completeness(df))
    results.append(check_class_distribution(df))
    results.append(check_duplicates(df))

    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    passed = sum(results)
    total = len(results)

    print(f"\nPassed: {passed}/{total} checks")

    if all(results):
        print("\n✅ Dataset validation PASSED")
        print("Your dataset is ready for training!")
    else:
        print("\n❌ Dataset validation FAILED")
        print("Please fix the issues above before training")

    # Additional recommendations
    print("\n" + "=" * 60)
    print("RECOMMENDATIONS")
    print("=" * 60)

    # Sample size recommendation
    if len(df) < 200:
        print("\n⚠️  Dataset is small (< 200 samples)")
        print("   Consider collecting more data for better performance")
    elif len(df) < 500:
        print("\n⚠️  Dataset is moderate (< 500 samples)")
        print("   Use data augmentation and cross-validation")
    else:
        print("\n✅ Dataset size is good (>= 500 samples)")

    # Post-operative day distribution
    if 'post_op_day' in df.columns:
        print(f"\nPost-operative day statistics:")
        print(f"  Range: {df['post_op_day'].min()} - {df['post_op_day'].max()} days")
        print(f"  Mean: {df['post_op_day'].mean():.1f} days")
        print(f"  Median: {df['post_op_day'].median():.1f} days")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
