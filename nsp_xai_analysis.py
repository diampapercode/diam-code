"""
NSP representational analysis: compare vanilla vs NSP hidden-state geometry.

Usage:
    python nsp_xai_analysis.py --skip-extraction --device cpu
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from configs.hyperparams import ZIGZAG_HP, NSP_HP, TRAINING
from data.build_metadata import build_metadata
from models.diam import DIAM
from models.zigzag_nsp import ZigzagWithNSP
from training.dataset import TurnDataset, make_loader
from training.trainer import train_zigzag_nsp


def parse_args():
    p = argparse.ArgumentParser(description='NSP xAI Analysis')
    p.add_argument('--data-dir', default='Data')
    p.add_argument('--results-dir', default='results')
    p.add_argument('--output-dir', default=None, help='Directory for outputs (JSON, figure). Defaults to results-dir/nsp_xai')
    p.add_argument('--device', default=None)
    p.add_argument('--skip-extraction', action='store_true')
    p.add_argument('--seed', type=int, default=TRAINING['seed'])
    return p.parse_args()


def log(msg=''):
    print(msg, flush=True)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_l2_states(model, ds, te_indices, device, model_type='vanilla'):
    """Extract L2 hidden states and speaker-change labels from a model."""
    model.eval()
    loader = make_loader(ds, te_indices, shuffle=False, batch_size=32)

    all_h = []
    all_nsp_labels = []
    all_lengths = []

    with torch.no_grad():
        for audio, text, speakers, gaps, lengths, _ in loader:
            audio = audio.to(device)
            text = text.to(device)
            speakers = speakers.to(device)
            gaps = gaps.to(device)

            if model_type == 'nsp':
                inter = model(audio, text, speakers, lengths, gaps, return_intermediates=True)
                seq_h_r = inter['L2_seq_h_r']
                seq_h_c = inter['L2_seq_h_c']
                nsp_labels = inter['nsp_labels']
            else:
                inter = model(audio, text, speakers, lengths, gaps, return_intermediates=True)
                seq_h_r = inter['seq_h_r']
                seq_h_c = inter['seq_h_c']
                sp_shifted = torch.cat([speakers[:, 1:], speakers[:, -1:]], dim=1)
                nsp_labels = (speakers != sp_shifted).float()

            B = audio.shape[0]
            for i in range(B):
                L = lengths[i].item()
                h_r = seq_h_r[i, :L, :].cpu().numpy()
                h_c = seq_h_c[i, :L, :].cpu().numpy()
                h_cat = np.concatenate([h_r, h_c], axis=-1)
                all_h.append(h_cat)
                all_nsp_labels.append(nsp_labels[i, :L].cpu().numpy())
                all_lengths.append(L)

    h_concat = np.concatenate(all_h, axis=0)
    labels_concat = np.concatenate(all_nsp_labels, axis=0)
    return h_concat, labels_concat, all_lengths


def main():
    args = parse_args()
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    log(f"Device: {device}")

    ckpt_dir = os.path.join(args.results_dir, 'checkpoints')
    xai_dir = args.output_dir if args.output_dir else os.path.join(args.results_dir, 'nsp_xai')
    os.makedirs(xai_dir, exist_ok=True)

    if not args.skip_extraction:
        build_metadata(data_dir=args.data_dir)

    meta_path = os.path.join(args.data_dir, 'Embeddings', 'text_dataset.npz')
    meta = np.load(meta_path, allow_pickle=True)
    file_ids = meta['file_ids']
    ratings = meta['ratings'].astype(np.float32)
    folds = meta['folds'].astype(np.int32)
    log(f"Loaded {len(file_ids)} clips, {len(set(folds))} folds")

    turn_dir = os.path.join(args.data_dir, 'Embeddings', 'Turn_Generated_MELD_MSP')
    trans_dir = os.path.join(args.data_dir, 'Transcriptions', 'Turn_Level_Transcripts')
    ds = TurnDataset(file_ids, ratings.copy(), folds, turn_dir=turn_dir, trans_dir=trans_dir)
    log(f"Dataset cache: {len(ds.data_cache)} clips loaded")

    n_folds = TRAINING['n_folds']
    hp = ZIGZAG_HP

    vanilla_h_all, vanilla_labels_all = [], []
    nsp_h_all, nsp_labels_all = [], []

    for fold_id in range(1, n_folds + 1):
        log(f"\n{'-'*50}")
        log(f"  Fold {fold_id}/{n_folds}")
        log(f"{'-'*50}")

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
                text_concat.std(axis=0, keepdims=True),
            )

        vanilla_ckpt = os.path.join(ckpt_dir, f'zigzag_vanilla_fold{fold_id}_rep0.pt')
        if not os.path.exists(vanilla_ckpt):
            log(f"  [WARN] Missing vanilla checkpoint: {vanilla_ckpt}, skipping fold")
            continue

        ckpt = torch.load(vanilla_ckpt, map_location='cpu', weights_only=False)
        cfg = ckpt.get('model_config', {})
        vanilla_model = DIAM(
            audio_dim=cfg.get('audio_dim', hp['audio_dim']),
            text_dim=cfg.get('text_dim', hp['text_dim']),
            hidden_dim=cfg.get('hidden_dim', hp['hidden_dim']),
            ablation_mode='full',
            use_alignment=cfg.get('use_alignment', hp['use_alignment']),
            use_discretized_gaps=cfg.get('use_discretized_gaps', hp['use_discretized_gaps']),
        )
        vanilla_model.load_state_dict(ckpt['model_state_dict'])
        vanilla_model.to(device)
        log(f"  Loaded vanilla checkpoint")

        # --- Train NSP model for this fold ---
        set_seed(args.seed)
        nsp_model = ZigzagWithNSP(
            audio_dim=hp['audio_dim'], text_dim=hp['text_dim'],
            hidden_dim=hp['hidden_dim'],
            use_alignment=hp['use_alignment'],
            use_discretized_gaps=hp['use_discretized_gaps'],
        )
        log(f"  Training NSP model...")
        nsp_model = train_zigzag_nsp(
            nsp_model, ds, tr_indices, device,
            lr=NSP_HP['lr'], weight_decay=NSP_HP['weight_decay'],
            batch_size=NSP_HP['batch_size'], beta=NSP_HP['nsp_weight'],
            max_epochs=TRAINING['max_epochs'],
            patience=TRAINING['patience_zigzag'],
        )

        log(f"  NSP training complete")

        # --- Extract L2 states ---
        log(f"  Extracting vanilla L2 states...")
        vh, vl_labels, _ = extract_l2_states(vanilla_model, ds, te_indices, device, 'vanilla')
        vanilla_h_all.append(vh)
        vanilla_labels_all.append(vl_labels)

        log(f"  Extracting NSP L2 states...")
        nh, nl_labels, _ = extract_l2_states(nsp_model, ds, te_indices, device, 'nsp')
        nsp_h_all.append(nh)
        nsp_labels_all.append(nl_labels)

        log(f"  Fold {fold_id}: vanilla {vh.shape[0]} turns, NSP {nh.shape[0]} turns")

    # --- Pool across folds ---
    vanilla_h = np.concatenate(vanilla_h_all, axis=0)
    vanilla_labels = np.concatenate(vanilla_labels_all, axis=0)
    nsp_h = np.concatenate(nsp_h_all, axis=0)
    nsp_labels = np.concatenate(nsp_labels_all, axis=0)
    log(f"\nTotal turns pooled: vanilla {vanilla_h.shape}, NSP {nsp_h.shape}")

    # === Analysis 1: PCA Variance Ratio ===
    log("\n" + "=" * 50)
    log("Analysis 1: PCA Variance Ratio")
    log("=" * 50)

    pca_v = PCA(n_components=min(10, vanilla_h.shape[1]))
    pca_v.fit(vanilla_h)
    pc1_vanilla = pca_v.explained_variance_ratio_[0] * 100

    pca_n = PCA(n_components=min(10, nsp_h.shape[1]))
    pca_n.fit(nsp_h)
    pc1_nsp = pca_n.explained_variance_ratio_[0] * 100

    log(f"  Vanilla PC1: {pc1_vanilla:.1f}%")
    log(f"  NSP    PC1: {pc1_nsp:.1f}%")
    log(f"  Delta:      {pc1_vanilla - pc1_nsp:+.1f}pp")

    # Top 5 components
    log(f"  Vanilla top-5: {[f'{x*100:.1f}%' for x in pca_v.explained_variance_ratio_[:5]]}")
    log(f"  NSP    top-5: {[f'{x*100:.1f}%' for x in pca_n.explained_variance_ratio_[:5]]}")

    # === Analysis 2: Linear Probing ===
    log("\n" + "=" * 50)
    log("Analysis 2: Linear Probing (Speaker-Change)")
    log("=" * 50)

    n_total = len(vanilla_labels)
    split = int(0.8 * n_total)
    perm = np.random.permutation(n_total)
    train_idx, test_idx = perm[:split], perm[split:]

    # Vanilla probe
    probe_v = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs')
    probe_v.fit(vanilla_h[train_idx], vanilla_labels[train_idx])
    acc_vanilla = accuracy_score(vanilla_labels[test_idx], probe_v.predict(vanilla_h[test_idx])) * 100

    # NSP probe
    probe_n = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs')
    probe_n.fit(nsp_h[train_idx], nsp_labels[train_idx])
    acc_nsp = accuracy_score(nsp_labels[test_idx], probe_n.predict(nsp_h[test_idx])) * 100

    # Control probe (shuffled labels)
    shuffled_labels = vanilla_labels.copy()
    np.random.shuffle(shuffled_labels)
    probe_ctrl = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs')
    probe_ctrl.fit(vanilla_h[train_idx], shuffled_labels[train_idx])
    acc_control = accuracy_score(shuffled_labels[test_idx], probe_ctrl.predict(vanilla_h[test_idx])) * 100

    # Chance baseline (majority class)
    majority_rate = max(vanilla_labels.mean(), 1 - vanilla_labels.mean()) * 100

    log(f"  Chance (majority): {majority_rate:.1f}%")
    log(f"  Control (shuffled): {acc_control:.1f}%")
    log(f"  Vanilla probe:     {acc_vanilla:.1f}%")
    log(f"  NSP probe:         {acc_nsp:.1f}%")
    log(f"  Delta:             {acc_nsp - acc_vanilla:+.1f}pp")
    log(f"  Selectivity (vanilla): {acc_vanilla - acc_control:.1f}pp")
    log(f"  Selectivity (NSP):     {acc_nsp - acc_control:.1f}pp")

    # === Save results ===
    results = {
        'pca': {
            'vanilla_pc1_pct': float(round(pc1_vanilla, 2)),
            'nsp_pc1_pct': float(round(pc1_nsp, 2)),
            'delta_pp': float(round(pc1_vanilla - pc1_nsp, 2)),
            'vanilla_top5': [float(round(x * 100, 2)) for x in pca_v.explained_variance_ratio_[:5]],
            'nsp_top5': [float(round(x * 100, 2)) for x in pca_n.explained_variance_ratio_[:5]],
        },
        'probing': {
            'chance_pct': float(round(majority_rate, 2)),
            'control_pct': float(round(acc_control, 2)),
            'vanilla_acc_pct': float(round(acc_vanilla, 2)),
            'nsp_acc_pct': float(round(acc_nsp, 2)),
            'delta_pp': float(round(acc_nsp - acc_vanilla, 2)),
            'selectivity_vanilla': float(round(acc_vanilla - acc_control, 2)),
            'selectivity_nsp': float(round(acc_nsp - acc_control, 2)),
        },
        'n_turns': int(n_total),
        'n_folds': int(n_folds),
    }

    log(f"\n--- JSON RESULTS ---")
    log(json.dumps(results, indent=2))
    log(f"--- END JSON ---")

    json_path = os.path.join(xai_dir, 'nsp_xai_results.json')
    try:
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        log(f"\nResults saved to {json_path}")
    except OSError as e:
        log(f"\n[WARN] Could not save JSON to disk: {e}")

    # === Generate Figure ===
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.8))

        # Panel (a): PCA PC1 variance
        bars1 = ax1.bar(['Vanilla', '+NSP'], [pc1_vanilla, pc1_nsp],
                        color=['#4C72B0', '#DD8452'], width=0.5, edgecolor='black', linewidth=0.5)
        ax1.set_ylabel('PC1 Variance (%)')
        ax1.set_title('(a) PCA of L2 States', fontsize=10)
        ax1.set_ylim(0, max(pc1_vanilla, pc1_nsp) * 1.25)
        for bar, val in zip(bars1, [pc1_vanilla, pc1_nsp]):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

        # Panel (b): Probing accuracy
        x_pos = [0, 1, 2]
        vals = [majority_rate, acc_vanilla, acc_nsp]
        colors = ['#999999', '#4C72B0', '#DD8452']
        labels = ['Chance', 'Vanilla', '+NSP']
        bars2 = ax2.bar(x_pos, vals, color=colors, width=0.5, edgecolor='black', linewidth=0.5)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(labels)
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('(b) Speaker-Change Probing', fontsize=10)
        ax2.set_ylim(0, 105)
        for bar, val in zip(bars2, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()

        fig_path = os.path.join(xai_dir, 'nsp_xai.pdf')
        try:
            plt.savefig(fig_path, bbox_inches='tight', dpi=300)
            log(f"Figure saved to {fig_path}")
        except OSError as e:
            log(f"[WARN] Could not save figure: {e}")
        plt.close()

    except ImportError:
        log("[WARN] matplotlib not available, skipping figure generation")

    log("\n" + "=" * 50)
    log("NSP xAI Analysis Complete")
    log("=" * 50)
    log(f"\nKey findings:")
    log(f"  PCA PC1: Vanilla={pc1_vanilla:.1f}% -> NSP={pc1_nsp:.1f}% (delta={pc1_vanilla-pc1_nsp:+.1f}pp)")
    log(f"  Probing: Vanilla={acc_vanilla:.1f}% -> NSP={acc_nsp:.1f}% (delta={acc_nsp-acc_vanilla:+.1f}pp)")


if __name__ == '__main__':
    main()
