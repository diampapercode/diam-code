"""
MELD+MSP Turn-Level Feature Extraction

Extracts per-turn embeddings using emotion-specialized models:
  Audio: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim -> 1024-d
  Text:  bhadresh-savani/roberta-base-emotion -> 768-d [CLS] token

Output: one .npz per clip in Turn_Generated_MELD_MSP/ with keys:
  audio_feats (T, 1024), text_feats (T, 768), speaker_ids (T,)
"""

import os
import torch
import soundfile as sf
import librosa
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from transformers import Wav2Vec2Model, Wav2Vec2Processor


def load_and_resample(audio_path, target_sr=16000):
    speech_array, sampling_rate = sf.read(audio_path, dtype='float32')
    if speech_array.ndim > 1:
        speech_array = speech_array.mean(axis=1)
    if sampling_rate != target_sr:
        speech_array = librosa.resample(speech_array, orig_sr=sampling_rate, target_sr=target_sr)
    return speech_array


def extract_features(data_dir="Data", output_dir=None):
    metadata_path = os.path.join(data_dir, 'metadata.csv')
    audio_dir = os.path.join(data_dir, 'Audio')
    trans_dir = os.path.join(data_dir, 'Transcriptions', 'Turn_Level_Transcripts')
    if output_dir is None:
        output_dir = os.path.join(data_dir, 'Embeddings', 'Turn_Generated_MELD_MSP')

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading metadata from {metadata_path}...")
    df = pd.read_csv(metadata_path)
    print(f"Found {len(df)} files to process.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    text_model_name = "bhadresh-savani/roberta-base-emotion"
    print(f"Loading Text model ({text_model_name})...")
    tokenizer = AutoTokenizer.from_pretrained(text_model_name)
    text_model = AutoModel.from_pretrained(text_model_name)
    text_model.to(device)
    text_model.eval()

    audio_model_name = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
    print(f"Loading Audio model ({audio_model_name})...")
    audio_processor = Wav2Vec2Processor.from_pretrained(audio_model_name)
    audio_model = Wav2Vec2Model.from_pretrained(audio_model_name)
    audio_model.to(device)
    audio_model.eval()

    print("Starting emotion-specialized feature extraction...")

    skipped, errors = 0, 0

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        file_id = row['File name']
        audio_path = os.path.join(audio_dir, f"{file_id}.wav")
        trans_path = os.path.join(trans_dir, f"{file_id}.csv")
        output_path = os.path.join(output_dir, f"{file_id}.npz")

        if os.path.exists(output_path):
            skipped += 1
            continue

        if not os.path.exists(audio_path) or not os.path.exists(trans_path):
            errors += 1
            continue

        try:
            try:
                tdf = pd.read_csv(trans_path, encoding='utf-8')
            except UnicodeDecodeError:
                tdf = pd.read_csv(trans_path, encoding='windows-1252')

            if not all(c in tdf.columns for c in ['start', 'end', 'speaker', 'text']):
                errors += 1
                continue

            sr = 16000
            speech_array = load_and_resample(audio_path, target_sr=sr)

            audio_turn_feats = []
            text_turn_feats = []
            speaker_ids = []

            for _, turn in tdf.iterrows():
                spk = turn['speaker']
                spk_id = 0 if spk == 'C' else (1 if spk == 'R' else -1)
                if spk_id == -1:
                    continue

                start_idx = max(0, int(turn['start'] * sr))
                end_idx = min(len(speech_array), int(turn['end'] * sr))

                if end_idx - start_idx < 800:
                    turn_audio = np.zeros(800, dtype=np.float32)
                else:
                    turn_audio = speech_array[start_idx:end_idx]

                text_str = str(turn['text']) if pd.notna(turn['text']) else ""

                with torch.no_grad():
                    t_inputs = tokenizer(text_str, return_tensors="pt", truncation=True, max_length=512, padding=False)
                    t_inputs = {k: v.to(device) for k, v in t_inputs.items()}
                    t_outputs = text_model(**t_inputs)
                    t_cls = t_outputs.last_hidden_state[:, 0, :]
                    t_cls = t_cls.squeeze(0).cpu().numpy()

                    a_input = torch.tensor(turn_audio).unsqueeze(0).to(device)
                    a_outputs = audio_model(a_input, output_hidden_states=True)
                    a_last_hidden = a_outputs.hidden_states[-1]
                    a_mean = a_last_hidden.mean(dim=1).squeeze(0).cpu().numpy()

                audio_turn_feats.append(a_mean)
                text_turn_feats.append(t_cls)
                speaker_ids.append(spk_id)

            if len(speaker_ids) == 0:
                errors += 1
                continue

            np.savez_compressed(
                output_path,
                audio_feats=np.stack(audio_turn_feats),
                text_feats=np.stack(text_turn_feats),
                speaker_ids=np.array(speaker_ids)
            )

        except Exception as e:
            print(f"\nError processing {file_id}: {e}")
            errors += 1

    print(f"\nDone. Skipped (already extracted): {skipped} | Errors: {errors}")


if __name__ == "__main__":
    extract_features()
