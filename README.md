# Zigzag DIAM: Dyadic Interaction Attention Model for Disagreement Detection

Code for the ICASSP 2027 paper.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the full reproducible pipeline (download data, extract features, train, evaluate):

```bash
python main.py
```

### Options

| Flag | Description |
|---|---|
| `--skip-extraction` | Skip data download and feature extraction (stages 1-2). Use when `Data/` is already prepared. |
| `--quick-test` | Smoke test: 1 fold, 2 reps instead of 5 folds x 10 reps. |
| `--device cuda:0` | Specify GPU device. Auto-detected if omitted. |
| `--data-dir Data` | Root data directory (default: `Data`). |
| `--results-dir results` | Output directory (default: `results`). |

### Pipeline Stages

1. **Download** the Glasgow Disagreement Corpus
2. **Extract** turn-level features (wav2vec2-large-MSP 1024-d audio + RoBERTa-emotion 768-d text)
3. **Build** metadata NPZ (file IDs, ratings, fold assignments)
4. **Train and evaluate** three model variants (5-fold person-independent CV, 10 repetitions):
   - DialogueRNN (Majumder et al., AAAI 2019)
   - Zigzag DIAM (vanilla)
   - Zigzag DIAM + NSP (next-speaker prediction auxiliary task)
5. **Cross-speaker attention ablation** (inference-time, all 50 checkpoints)
6. **Aggregate** results with Bonferroni-corrected paired t-tests

### Ablation Only

To re-run only the cross-speaker attention ablation on existing checkpoints (no retraining):

```bash
python run_ablation_only.py
```

### NSP Representational Analysis

A separate script compares hidden-state geometry between vanilla and NSP models:

```bash
python nsp_xai_analysis.py --skip-extraction --device cpu
```

Produces PCA variance comparison and linear probing results.

## Output

Results are saved to `results/`:
- `per_rep_results.csv` - per-fold, per-rep metrics for all models
- `summary_table.csv` - aggregated mean +/- std
- `statistical_tests.csv` - pairwise statistical comparisons
- `ablation_per_run.csv` - per-checkpoint full vs ablated MAE
- `checkpoints/` - trained model weights

## Dataset

Glasgow Disagreement Corpus (684 clips, 60 dyads). Downloaded automatically in Stage 1.

## Models

- **DialogueRNN**: Speaker-aware recurrent model (Majumder et al., AAAI 2019) with global GRU, per-party GRUs, emotion GRU, and query-conditioned attention over global history. Adapted for conversation-level regression using the same cross-modal turn fusion and 4-head ensemble as Zigzag DIAM.
- **Zigzag DIAM**: Speaker-interleaved dual LSTMs with cross-modal turn fusion, co-speaker state injection, and cross-speaker trajectory attention. 4-head ensemble prediction.
- **Zigzag DIAM + NSP**: Adds next-speaker prediction auxiliary task (beta=0.2) to encode conversational floor dynamics.
