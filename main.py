"""
Reproducible pipeline for ICASSP 2027: Zigzag DIAM.

Usage:
    python main.py                     # Full pipeline
    python main.py --skip-extraction   # Skip data download + feature extraction
    python main.py --quick-test        # 1 fold, 2 reps (smoke test)
    python main.py --device cuda:0     # Specify GPU
"""

import argparse
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch

from configs.hyperparams import ZIGZAG_HP, NSP_HP, DIALOGUE_RNN_HP, TRAINING
from data_config.download_dataset import download_dataset
from data_config.extract_features import extract_features
from data_config.build_metadata import build_metadata
from models.diam import DIAM
from models.zigzag_nsp import ZigzagWithNSP
from models.dialogue_rnn import DialogueRNN
from training.dataset import TurnDataset
from training.trainer import train_zigzag_vanilla, train_zigzag_nsp, predict
from training.evaluate import metrics, stat_tests, cross_speaker_attention_ablation


def parse_args():
    p = argparse.ArgumentParser(description='Zigzag DIAM - ICASSP 2027 Reproducible Pipeline')
    p.add_argument('--data-dir', default='Data', help='Root data directory')
    p.add_argument('--results-dir', default='results', help='Output directory')
    p.add_argument('--device', default=None, help='Device (auto-detected if omitted)')
    p.add_argument('--skip-extraction', action='store_true', help='Skip stages 0-2 (data download + feature extraction)')
    p.add_argument('--quick-test', action='store_true', help='Smoke test: 1 fold, 2 reps')
    p.add_argument('--seed', type=int, default=TRAINING['seed'], help='Random seed')
    return p.parse_args()


def log(msg=''):
    print(msg, flush=True)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    log(f"Device: {device}")

    n_folds = 1 if args.quick_test else TRAINING['n_folds']
    n_reps = 2 if args.quick_test else TRAINING['n_reps']
    log(f"Configuration: {n_folds} folds x {n_reps} reps")

    ckpt_dir = os.path.join(args.results_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Stage 1: Download dataset
    if not args.skip_extraction:
        log("\n" + "=" * 70)
        log("STAGE 1: Download Dataset")
        log("=" * 70)
        download_dataset(data_dir=args.data_dir)

    # Stage 2: Extract MELD+MSP features
    if not args.skip_extraction:
        log("\n" + "=" * 70)
        log("STAGE 2: Extract MELD+MSP Features")
        log("=" * 70)
        extract_features(data_dir=args.data_dir)

    # Stage 3: Build metadata NPZ
    log("\n" + "=" * 70)
    log("STAGE 3: Build Metadata")
    log("=" * 70)
    build_metadata(data_dir=args.data_dir)

    # Load metadata
    meta_path = os.path.join(args.data_dir, 'Embeddings', 'text_dataset.npz')
    meta = np.load(meta_path, allow_pickle=True)
    file_ids = meta['file_ids']
    ratings = meta['ratings'].astype(np.float32)
    folds = meta['folds'].astype(np.int32)
    log(f"Loaded {len(file_ids)} clips, {len(set(folds))} folds")

    # Build dataset
    turn_dir = os.path.join(args.data_dir, 'Embeddings', 'Turn_Generated_MELD_MSP')
    trans_dir = os.path.join(args.data_dir, 'Transcriptions', 'Turn_Level_Transcripts')
    ds = TurnDataset(file_ids, ratings.copy(), folds, turn_dir=turn_dir, trans_dir=trans_dir)
    log(f"Dataset cache: {len(ds.data_cache)} clips loaded")

    # Stage 4: Train & Evaluate
    log("\n" + "=" * 70)
    log("STAGE 4: Training & Evaluation")
    log("=" * 70)

    all_rows = []

    model_configs = [
        ('DialogueRNN', 'dialogue_rnn'),
        ('Zigzag-Vanilla', 'zigzag_vanilla'),
        ('Zigzag-NSP', 'zigzag_nsp'),
    ]

    for model_name, model_key in model_configs:
        log(f"\n{'-'*60}")
        log(f"  Model: {model_name}")
        log(f"{'-'*60}")

        for rep in range(n_reps):
            set_seed(args.seed + rep)

            for fold_id in range(1, n_folds + 1):
                t0 = time.time()

                tr_indices = np.where(folds != fold_id)[0]
                te_indices = np.where(folds == fold_id)[0]

                y_raw = ratings.copy()

                ymu = float(y_raw[tr_indices].mean())
                ystd = float(y_raw[tr_indices].std()) + 1e-8
                ds.y = y_raw.copy()
                ds.y[tr_indices] = (y_raw[tr_indices] - ymu) / ystd
                ds.y[te_indices] = (y_raw[te_indices] - ymu) / ystd

                audio_all, text_all = [], []
                for idx in tr_indices:
                    fid = file_ids[idx]
                    if fid in ds.data_cache:
                        audio_all.append(ds.data_cache[fid]['audio'])
                        text_all.append(ds.data_cache[fid]['text'])

                if audio_all:
                    audio_concat = np.concatenate(audio_all, axis=0)
                    text_concat = np.concatenate(text_all, axis=0)
                    ds.set_standardizers(
                        audio_concat.mean(axis=0, keepdims=True),
                        audio_concat.std(axis=0, keepdims=True),
                        text_concat.mean(axis=0, keepdims=True),
                        text_concat.std(axis=0, keepdims=True)
                    )

                if model_key == 'dialogue_rnn':
                    hp = DIALOGUE_RNN_HP
                    model = DialogueRNN(
                        audio_dim=hp['audio_dim'], text_dim=hp['text_dim'],
                        hidden_dim=hp['hidden_dim'],
                        use_alignment=hp['use_alignment'],
                        use_discretized_gaps=hp['use_discretized_gaps'],
                        listener_update=hp['listener_update']
                    )
                    model = train_zigzag_vanilla(model, ds, tr_indices, device,
                                                lr=hp['lr'], weight_decay=hp['weight_decay'],
                                                batch_size=hp['batch_size'],
                                                max_epochs=TRAINING['max_epochs'],
                                                patience=TRAINING['patience_dialogue_rnn'])
                    preds_z = predict(model, ds, te_indices, device,
                                     batch_size=hp['batch_size'], model_type='standard')

                elif model_key == 'zigzag_vanilla':
                    hp = ZIGZAG_HP
                    model = DIAM(
                        audio_dim=hp['audio_dim'], text_dim=hp['text_dim'],
                        hidden_dim=hp['hidden_dim'], ablation_mode='full',
                        use_alignment=hp['use_alignment'],
                        use_discretized_gaps=hp['use_discretized_gaps']
                    )
                    model = train_zigzag_vanilla(model, ds, tr_indices, device,
                                                lr=hp['lr'], weight_decay=hp['weight_decay'],
                                                batch_size=hp['batch_size'],
                                                max_epochs=TRAINING['max_epochs'],
                                                patience=TRAINING['patience_zigzag'])
                    preds_z = predict(model, ds, te_indices, device,
                                     batch_size=hp['batch_size'], model_type='standard')

                    ckpt_path = os.path.join(ckpt_dir, f'zigzag_vanilla_fold{fold_id}_rep{rep}.pt')
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'model_config': {
                            'audio_dim': hp['audio_dim'], 'text_dim': hp['text_dim'],
                            'hidden_dim': hp['hidden_dim'],
                            'use_alignment': hp['use_alignment'],
                            'use_discretized_gaps': hp['use_discretized_gaps'],
                            'batch_size': hp['batch_size'],
                        },
                        'fold': fold_id, 'rep': rep,
                    }, ckpt_path)

                elif model_key == 'zigzag_nsp':
                    hp = NSP_HP
                    model = ZigzagWithNSP(
                        audio_dim=hp['audio_dim'], text_dim=hp['text_dim'],
                        hidden_dim=hp['hidden_dim'],
                        use_alignment=hp['use_alignment'],
                        use_discretized_gaps=hp['use_discretized_gaps']
                    )
                    model = train_zigzag_nsp(model, ds, tr_indices, device,
                                            lr=hp['lr'], weight_decay=hp['weight_decay'],
                                            batch_size=hp['batch_size'], beta=hp['nsp_weight'],
                                            max_epochs=TRAINING['max_epochs'],
                                            patience=TRAINING['patience_zigzag'])
                    preds_z = predict(model, ds, te_indices, device,
                                     batch_size=hp['batch_size'], model_type='nsp')

                preds_raw = preds_z * ystd + ymu
                y_true = y_raw[te_indices]

                mae, rmse, rho = metrics(y_true, preds_raw)

                elapsed = time.time() - t0
                log(f"    Rep {rep+1:2d} Fold {fold_id}: MAE={mae:.2f}  RMSE={rmse:.2f}  "
                    f"rho={rho:.3f}  ({elapsed:.1f}s)")

                all_rows.append({
                    'model': model_name, 'rep': rep, 'fold': fold_id,
                    'MAE': mae, 'RMSE': rmse, 'RHO': rho,
                })

    # Save per-rep results
    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(os.path.join(args.results_dir, 'per_rep_results.csv'), index=False)

    # Stage 5: Cross-Speaker Attention Ablation
    log("\n" + "=" * 70)
    log("STAGE 5: Cross-Speaker Attention Ablation")
    log("=" * 70)

    zigzag_rows = results_df[results_df['model'] == 'Zigzag-Vanilla']
    if len(zigzag_rows) > 0:
        ds.y = ratings.copy()
        ds.set_standardizers(None, None, None, None)

        cross_speaker_attention_ablation(
            ds, file_ids, ratings, folds, ckpt_dir, device, log,
            n_reps=n_reps, n_folds=n_folds
        )

    # Stage 6: Aggregate Results
    log("\n" + "=" * 70)
    log("STAGE 6: Summary")
    log("=" * 70)

    per_rep = results_df.groupby(['model', 'rep']).agg(
        MAE=('MAE', 'mean'), RMSE=('RMSE', 'mean'), RHO=('RHO', 'mean')
    ).reset_index()

    summary = per_rep.groupby('model').agg(
        MAE_mean=('MAE', 'mean'), MAE_std=('MAE', 'std'),
        RMSE_mean=('RMSE', 'mean'), RMSE_std=('RMSE', 'std'),
        RHO_mean=('RHO', 'mean'), RHO_std=('RHO', 'std'),
    ).reset_index()

    log("\n  Model Results (mean +/- std over reps):")
    log(f"  {'Model':<20} {'MAE':>12} {'RMSE':>12} {'Spearman rho':>16}")
    log("  " + "-" * 62)
    for _, r in summary.iterrows():
        log(f"  {r['model']:<20} "
            f"{r['MAE_mean']:.2f} +/- {r['MAE_std']:.2f}  "
            f"{r['RMSE_mean']:.2f} +/- {r['RMSE_std']:.2f}  "
            f"{r['RHO_mean']:.3f} +/- {r['RHO_std']:.3f}")

    summary.to_csv(os.path.join(args.results_dir, 'summary_table.csv'), index=False)

    stat_df = stat_tests(per_rep, log)
    if len(stat_df) > 0:
        stat_df.to_csv(os.path.join(args.results_dir, 'statistical_tests.csv'), index=False)

    log(f"\nResults saved to {args.results_dir}/")
    log("Done.")


if __name__ == '__main__':
    main()
