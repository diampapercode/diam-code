"""Evaluation: metrics, statistical tests, cross-speaker attention ablation."""

import warnings
import numpy as np
import pandas as pd
import torch
from itertools import combinations
from scipy.stats import spearmanr, ttest_rel, ConstantInputWarning

from training.dataset import make_loader
from models.diam import DIAM


def metrics(y_true, y_pred):
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConstantInputWarning)
        rho, _ = spearmanr(y_true, y_pred)
    return mae, rmse, float(rho) if np.isfinite(rho) else float('nan')


def stat_tests(per_rep_df, log_fn):
    """Bonferroni-corrected paired t-tests across all model pairs."""
    models = per_rep_df['model'].unique().tolist()
    pairs = list(combinations(models, 2))
    n_comp = len(pairs)
    if n_comp == 0:
        return pd.DataFrame()

    rows = []
    log_fn(f"\n{'='*70}")
    log_fn("STATISTICAL ANALYSIS (two-tailed paired t-test + Bonferroni)")
    log_fn(f"  n_comparisons={n_comp}   alpha_bonferroni=0.05/{n_comp}={0.05/n_comp:.4f}")
    log_fn("-" * 70)

    for metric in ['MAE', 'RMSE', 'RHO']:
        log_fn(f"\n  Metric: {metric}")
        log_fn(f"  {'Pair':<30} {'t-stat':>8} {'p-raw':>10} {'p-bonf':>10} {'sig_0.05':>9}")
        for a, b in pairs:
            va = per_rep_df[per_rep_df['model'] == a][metric].dropna().values
            vb = per_rep_df[per_rep_df['model'] == b][metric].dropna().values
            n = min(len(va), len(vb))
            if n == 0:
                continue
            t, p = ttest_rel(va[:n], vb[:n])
            pb = min(p * n_comp, 1.0)
            rows.append(dict(metric=metric, a=a, b=b, t=t, p=p, p_bonf=pb, sig05=pb < 0.05))
            log_fn(f"  {a+' vs '+b:<30} {t:>8.3f} {p:>10.4f} {pb:>10.4f} "
                   f"{'YES' if pb<0.05 else 'no':>9}")
    return pd.DataFrame(rows)


def cross_speaker_attention_ablation(ds, file_ids, y_raw, folds, checkpoint_dir, device, log_fn,
                                     n_reps=10, n_folds=5):
    """Evaluate full vs no-cross-attention over all trained checkpoints."""
    import os

    log_fn("\n" + "=" * 70)
    log_fn("CROSS-SPEAKER ATTENTION ABLATION (inference-time, all checkpoints)")
    log_fn("=" * 70)

    all_results = []

    for fold_id in range(1, n_folds + 1):
        tr_indices = np.where(folds != fold_id)[0]
        te_indices = np.where(folds == fold_id)[0]

        y_tr_raw = y_raw[tr_indices]
        y_te_raw = y_raw[te_indices]
        ymu, ystd = float(y_tr_raw.mean()), float(y_tr_raw.std()) + 1e-8

        audio_all, text_all = [], []
        for tr_idx in tr_indices:
            fid = file_ids[tr_idx]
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

        ds.y[tr_indices] = (y_tr_raw - ymu) / ystd
        ds.y[te_indices] = (y_te_raw - ymu) / ystd

        fold_count = 0
        for rep in range(n_reps):
            ckpt_path = os.path.join(checkpoint_dir, f'zigzag_vanilla_fold{fold_id}_rep{rep}.pt')
            if not os.path.exists(ckpt_path):
                continue

            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            state_dict = ckpt['model_state_dict']
            config = ckpt['model_config']

            model_full = DIAM(
                audio_dim=config['audio_dim'], text_dim=config['text_dim'],
                hidden_dim=config['hidden_dim'], ablation_mode='full',
                use_alignment=config['use_alignment'],
                use_discretized_gaps=config['use_discretized_gaps']
            )
            model_full.load_state_dict(state_dict)
            model_full.to(device)
            model_full.eval()

            model_nocross = DIAM(
                audio_dim=config['audio_dim'], text_dim=config['text_dim'],
                hidden_dim=config['hidden_dim'], ablation_mode='dual-lstm-no-cross',
                use_alignment=config['use_alignment'],
                use_discretized_gaps=config['use_discretized_gaps']
            )
            model_nocross.load_state_dict(state_dict)
            model_nocross.to(device)
            model_nocross.eval()

            batch_size = config.get('batch_size', 32)
            vl = make_loader(ds, te_indices, shuffle=False, batch_size=batch_size)

            full_preds, nocross_preds = [], []
            with torch.no_grad():
                for audio, text, speakers, gaps, lengths, _ in vl:
                    audio, text = audio.to(device), text.to(device)
                    speakers, gaps = speakers.to(device), gaps.to(device)

                    full_preds.append(model_full(audio, text, speakers, lengths, gaps).cpu().numpy())
                    nocross_preds.append(model_nocross(audio, text, speakers, lengths, gaps).cpu().numpy())

            full_preds = np.concatenate(full_preds) * ystd + ymu
            nocross_preds = np.concatenate(nocross_preds) * ystd + ymu

            full_mae = np.mean(np.abs(full_preds - y_te_raw))
            nocross_mae = np.mean(np.abs(nocross_preds - y_te_raw))

            all_results.append(dict(
                fold=fold_id, rep=rep, full_mae=full_mae, nocross_mae=nocross_mae,
                delta=nocross_mae - full_mae, n=len(te_indices)
            ))
            fold_count += 1

        log_fn(f"  Fold {fold_id}: evaluated {fold_count} checkpoints")
        ds.y[tr_indices] = y_tr_raw
        ds.y[te_indices] = y_te_raw

    if all_results:
        df = pd.DataFrame(all_results)
        mean_full = df['full_mae'].mean()
        mean_nocross = df['nocross_mae'].mean()
        std_full = df['full_mae'].std()
        std_nocross = df['nocross_mae'].std()
        mean_delta = df['delta'].mean()
        std_delta = df['delta'].std()

        log_fn(f"\n  AGGREGATE ({len(df)} runs):")
        log_fn(f"    Full model MAE:        {mean_full:.2f} +/- {std_full:.2f}")
        log_fn(f"    No-Cross-Attn MAE:     {mean_nocross:.2f} +/- {std_nocross:.2f}")
        log_fn(f"    Delta:                 {mean_delta:+.2f} +/- {std_delta:.2f}")

        t, p = ttest_rel(df['nocross_mae'].values, df['full_mae'].values)
        log_fn(f"    Paired t-test: t={t:.2f}, p={p:.2e}")

        df.to_csv(os.path.join(os.path.dirname(checkpoint_dir) if checkpoint_dir != '.' else '.',
                               'ablation_per_run.csv'), index=False)
        return df
    else:
        log_fn("  No checkpoints found. Run training first.")
        return pd.DataFrame()
