"""
Build metadata NPZ from metadata.csv.

Creates the same text_dataset.npz format expected by the training scripts,
containing file_ids, ratings, and fold assignments.
"""

import os
import numpy as np
import pandas as pd


def build_metadata(data_dir="Data"):
    metadata_path = os.path.join(data_dir, 'metadata.csv')
    output_path = os.path.join(data_dir, 'Embeddings', 'text_dataset.npz')

    if os.path.exists(output_path):
        print(f"Metadata already exists at {output_path}")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df = pd.read_csv(metadata_path)

    file_ids = df['File name'].values.astype(str)
    ratings = df['Rating'].values.astype(np.float32)
    folds = df['Fold'].values.astype(np.int32)

    np.savez_compressed(
        output_path,
        file_ids=file_ids,
        ratings=ratings,
        folds=folds,
    )

    print(f"Metadata saved to {output_path}")
    print(f"  {len(file_ids)} clips, folds: {sorted(set(folds.tolist()))}")
    print(f"  Ratings: min={ratings.min():.1f}, max={ratings.max():.1f}, mean={ratings.mean():.1f}")


if __name__ == "__main__":
    build_metadata()
