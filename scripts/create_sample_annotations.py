"""
Create sample annotations file for testing.
This helps users understand the required format.
"""

import pandas as pd
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Create sample annotations file')
    parser.add_argument('--output', type=str, default='data/annotations/sample_labels.csv',
                       help='Output path for sample annotations')
    parser.add_argument('--num_samples', type=int, default=20,
                       help='Number of sample entries to create')
    return parser.parse_args()


def create_sample_annotations(num_samples=20):
    """Create sample annotations DataFrame."""
    import numpy as np

    np.random.seed(42)

    data = []

    for i in range(num_samples):
        # Generate sample data
        image_id = f"IMG_{i+1:03d}"
        patient_id = f"P{(i // 3) + 1:03d}"  # Multiple images per patient
        post_op_day = np.random.choice([1, 3, 7, 14, 30])

        # Simulate realistic infection rate (~20%)
        infection_status = 1 if np.random.random() < 0.2 else 0

        # Image path (example formats)
        formats = ['png', 'jpg', 'dcm']
        image_format = np.random.choice(formats)
        image_path = f"xrays/{patient_id}_day{post_op_day}.{image_format}"

        # Vertebrae level
        vertebrae_level = np.random.choice(['C4-C5', 'C5-C6', 'C6-C7'])

        # Risk factors (optional)
        diabetes = 1 if np.random.random() < 0.3 else 0
        smoking = 1 if np.random.random() < 0.25 else 0
        obesity = 1 if np.random.random() < 0.35 else 0

        data.append({
            'image_id': image_id,
            'image_path': image_path,
            'infection_status': infection_status,
            'post_op_day': post_op_day,
            'patient_id': patient_id,
            'vertebrae_level': vertebrae_level,
            'diabetes': diabetes,
            'smoking': smoking,
            'obesity': obesity
        })

    df = pd.DataFrame(data)

    return df


def main():
    args = parse_args()

    print("Creating sample annotations file...")
    print(f"Number of samples: {args.num_samples}")

    # Create sample data
    df = create_sample_annotations(args.num_samples)

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save to CSV
    df.to_csv(output_path, index=False)

    print(f"\nSample annotations saved to: {output_path}")

    # Display summary
    print("\n" + "=" * 60)
    print("SAMPLE DATA SUMMARY")
    print("=" * 60)

    print(f"\nTotal samples: {len(df)}")
    print(f"\nClass distribution:")
    print(df['infection_status'].value_counts())

    print(f"\nPost-operative day distribution:")
    print(df['post_op_day'].value_counts().sort_index())

    print(f"\nVertebrae level distribution:")
    print(df['vertebrae_level'].value_counts())

    print(f"\n\nFirst 5 rows:")
    print(df.head())

    print("\n" + "=" * 60)
    print("USAGE INSTRUCTIONS")
    print("=" * 60)

    print("""
1. This is a SAMPLE annotations file for reference.

2. Replace with your actual data:
   - Update image_path to match your actual file locations
   - Update infection_status based on clinical diagnosis
   - Update post_op_day with actual post-operative timing
   - Update patient_id with de-identified IDs

3. Required columns:
   - image_id: Unique identifier for each image
   - image_path: Relative path from data/raw/
   - infection_status: 0 (no infection) or 1 (infection)
   - post_op_day: Days post-operation
   - patient_id: De-identified patient ID

4. Optional columns (for enhanced analysis):
   - vertebrae_level: ACDF fusion level
   - diabetes: 0/1 (risk factor)
   - smoking: 0/1 (risk factor)
   - obesity: 0/1 (risk factor)

5. Validation:
   Run: python scripts/validate_dataset.py --annotations {output_path}

6. Training:
   Run: python train.py --config configs/config.yaml
    """.format(output_path=output_path))


if __name__ == "__main__":
    main()
