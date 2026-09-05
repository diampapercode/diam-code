"""Run only the cross-speaker attention ablation on existing checkpoints."""

import os
import sys
import numpy as np
import torch

from training.dataset import TurnDataset
from training.evaluate import cross_speaker_attention_ablation


def log(msg=''):
    print(msg, flush=True)


def main():
    data_dir = 'Data'
    results_dir = 'results'
    ckpt_dir = os.path.join(results_dir, 'checkpoints')
    device = torch.device('cpu')

    meta_path = os.path.join(data_dir, 'Embeddings', 'text_dataset.npz')
    meta = np.load(meta_path, allow_pickle=True)
    file_ids = meta['file_ids']
    ratings = meta['ratings'].astype(np.float32)
    folds = meta['folds'].astype(np.int32)
    log(f"Loaded {len(file_ids)} clips, {len(set(folds))} folds")

    turn_dir = os.path.join(data_dir, 'Embeddings', 'Turn_Generated_MELD_MSP')
    trans_dir = os.path.join(data_dir, 'Transcriptions', 'Turn_Level_Transcripts')
    ds = TurnDataset(file_ids, ratings.copy(), folds, turn_dir=turn_dir, trans_dir=trans_dir)
    log(f"Dataset cache: {len(ds.data_cache)} clips loaded")

    ds.y = ratings.copy()
    ds.set_standardizers(None, None, None, None)

    cross_speaker_attention_ablation(
        ds, file_ids, ratings, folds, ckpt_dir, device, log,
        n_reps=10, n_folds=5
    )

    log("\nDone.")


if __name__ == '__main__':
    main()
