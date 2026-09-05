"""Dataset and collation for turn-level disagreement prediction."""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


class TurnDataset(Dataset):
    def __init__(self, file_ids, y, folds, turn_dir='Data/Embeddings/Turn_Generated_MELD_MSP',
                 trans_dir='Data/Transcriptions/Turn_Level_Transcripts'):
        self.file_ids = file_ids
        self.y = y
        self.folds = folds
        self.data_cache = {}

        self.audio_mean = None
        self.audio_std = None
        self.text_mean = None
        self.text_std = None

        for fid in self.file_ids:
            path = os.path.join(turn_dir, f"{fid}.npz")
            if not os.path.exists(path):
                continue

            arr = np.load(path)

            csv_path = os.path.join(trans_dir, f"{fid}.csv")
            gaps = []
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path, encoding='utf-8')
                except UnicodeDecodeError:
                    df = pd.read_csv(csv_path, encoding='windows-1252')

                df = df[df['speaker'].isin(['R', 'C'])].reset_index(drop=True)
                for i, row in df.iterrows():
                    if i == 0:
                        gaps.append(0.0)
                    else:
                        gap = row['start'] - df.iloc[i - 1]['end']
                        gaps.append(gap)

            n_turns = arr['speaker_ids'].shape[0]
            gaps = np.array(gaps, dtype=np.float32)
            if len(gaps) < n_turns:
                gaps = np.pad(gaps, (0, n_turns - len(gaps)))
            else:
                gaps = gaps[:n_turns]

            gaps = np.clip(gaps, -5.0, 5.0)
            gaps = np.tanh(gaps / 10.0)

            self.data_cache[fid] = {
                'audio': arr['audio_feats'].astype(np.float32),
                'text': arr['text_feats'].astype(np.float32),
                'speakers': arr['speaker_ids'].astype(np.int64),
                'gaps': gaps.reshape(-1, 1)
            }

    def set_standardizers(self, audio_mean, audio_std, text_mean, text_std):
        self.audio_mean = audio_mean
        self.audio_std = audio_std
        self.text_mean = text_mean
        self.text_std = text_std

    def __len__(self):
        return len(self.file_ids)

    def __getitem__(self, idx):
        fid = self.file_ids[idx]
        target = self.y[idx]

        if fid not in self.data_cache:
            raise KeyError(
                f"no cached turn features for clip {fid!r}. "
                f"Re-run feature extraction or drop this clip from the metadata."
            )

        d = self.data_cache[fid]
        audio = d['audio']
        text = d['text']

        if self.audio_mean is not None:
            audio = (audio - self.audio_mean) / (self.audio_std + 1e-8)
        if self.text_mean is not None:
            text = (text - self.text_mean) / (self.text_std + 1e-8)

        return audio.astype(np.float32), text.astype(np.float32), d['speakers'], d['gaps'], target


def collate_fn(batch):
    audio_list = [torch.from_numpy(item[0]) for item in batch]
    text_list = [torch.from_numpy(item[1]) for item in batch]
    speaker_list = [torch.from_numpy(item[2]) for item in batch]
    gap_list = [torch.from_numpy(item[3]) for item in batch]
    y_list = [item[4] for item in batch]

    lengths = torch.tensor([len(a) for a in audio_list], dtype=torch.int64)

    audio_padded = pad_sequence(audio_list, batch_first=True, padding_value=0.0)
    text_padded = pad_sequence(text_list, batch_first=True, padding_value=0.0)
    speaker_padded = pad_sequence(speaker_list, batch_first=True, padding_value=-1)
    gap_padded = pad_sequence(gap_list, batch_first=True, padding_value=0.0)

    y_tensor = torch.tensor(y_list, dtype=torch.float32)

    return audio_padded, text_padded, speaker_padded, gap_padded, lengths, y_tensor


def make_loader(ds, indices, shuffle, batch_size):
    sub_ds = torch.utils.data.Subset(ds, indices)
    return DataLoader(sub_ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
