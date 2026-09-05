"""Zigzag DIAM with next-speaker prediction (NSP) auxiliary head."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.diam import CrossModalTurnFusion, SpeakerInterleavedLSTM, CrossSpeakerGlobalAttention


class ZigzagWithNSP(nn.Module):
    def __init__(self, audio_dim=1024, text_dim=768, hidden_dim=128,
                 use_alignment=False, use_discretized_gaps=True):
        super().__init__()

        self.fusion = CrossModalTurnFusion(audio_dim, text_dim, hidden_dim)
        self.use_discretized_gaps = use_discretized_gaps
        self.use_alignment = use_alignment

        if self.use_discretized_gaps:
            self.gap_emb = nn.Embedding(5, hidden_dim)
        else:
            self.gap_proj = nn.Linear(1, hidden_dim)

        if self.use_alignment:
            self.alignment_proj = nn.Linear(1, hidden_dim)

        self.interleaved_lstm = SpeakerInterleavedLSTM(hidden_dim, hidden_dim, ablation_mode='full')

        self.global_attn = CrossSpeakerGlobalAttention(hidden_dim)

        self.head_r = nn.Linear(hidden_dim, 1)
        self.head_c = nn.Linear(hidden_dim, 1)
        self.head_f1 = nn.Linear(hidden_dim, 1)
        self.head_f2 = nn.Linear(hidden_dim, 1)

        self.nsp_head = nn.Linear(hidden_dim * 2, 1)

    def forward(self, audio_feats, text_feats, speaker_ids, lengths, gap_feats, return_intermediates=False):
        if return_intermediates:
            v_t, w_a2t, w_t2a = self.fusion(audio_feats, text_feats, return_attn_weights=True)
        else:
            v_t = self.fusion(audio_feats, text_feats)
        B, T, D = v_t.shape
        device = v_t.device

        if self.use_alignment:
            if T > 1:
                sim = F.cosine_similarity(v_t[:, 1:, :], v_t[:, :-1, :], dim=-1).unsqueeze(-1)
                sim = torch.cat([torch.ones(B, 1, 1, device=device), sim], dim=1)
            else:
                sim = torch.ones(B, T, 1, device=device)
            v_t = v_t + self.alignment_proj(sim)

        if self.use_discretized_gaps:
            gap_vals = gap_feats.squeeze(-1)
            gap_idx = torch.zeros_like(gap_vals, dtype=torch.long)
            gap_idx = torch.where(gap_vals < -1.0, torch.zeros_like(gap_idx), gap_idx)
            gap_idx = torch.where((gap_vals >= -1.0) & (gap_vals < 0.0), torch.ones_like(gap_idx), gap_idx)
            gap_idx = torch.where((gap_vals >= 0.0) & (gap_vals < 0.5), torch.ones_like(gap_idx) * 2, gap_idx)
            gap_idx = torch.where((gap_vals >= 0.5) & (gap_vals < 2.0), torch.ones_like(gap_idx) * 3, gap_idx)
            gap_idx = torch.where(gap_vals >= 2.0, torch.ones_like(gap_idx) * 4, gap_idx)
            gap_idx = torch.clamp(gap_idx, 0, 4)
            g_t = self.gap_emb(gap_idx)
        else:
            g_t = self.gap_proj(gap_feats)
        v_t = v_t + g_t

        h_r, h_c, seq_h_r, seq_h_c = self.interleaved_lstm(v_t, speaker_ids, lengths)

        turn_repr = torch.cat([seq_h_r, seq_h_c], dim=-1)
        nsp_logits = self.nsp_head(turn_repr).squeeze(-1)

        sp_shifted = torch.cat([speaker_ids[:, 1:], speaker_ids[:, -1:]], dim=1)
        nsp_labels = (speaker_ids != sp_shifted).float()

        positions = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        mask = positions >= lengths.unsqueeze(1)
        # Last valid turn has no successor; exclude from NSP loss.
        nsp_mask = positions >= (lengths - 1).unsqueeze(1)
        if return_intermediates:
            h_r_star, h_c_star, w_r2c, w_c2r = self.global_attn(h_r, h_c, seq_h_r, seq_h_c, mask=mask, return_attn_weights=True)
        else:
            h_r_star, h_c_star = self.global_attn(h_r, h_c, seq_h_r, seq_h_c, mask=mask)

        p_r = self.head_r(h_r)
        p_c = self.head_c(h_c)
        f1 = (h_r + h_c) / 2.0
        p_f1 = self.head_f1(f1)
        f2 = (h_r_star + h_c_star) / 2.0
        p_f2 = self.head_f2(f2)

        p_hat = (p_r + p_c + p_f1 + p_f2) / 4.0

        if return_intermediates:
            return {
                'prediction': p_hat.squeeze(-1),
                'nsp_logits': nsp_logits,
                'nsp_labels': nsp_labels,
                'L1_fused': v_t,
                'L2_seq_h_r': seq_h_r,
                'L2_seq_h_c': seq_h_c,
                'L3_h_r_star': h_r_star,
                'L3_h_c_star': h_c_star,
                'L4_pooled': f1,
                'head_outputs': {
                    'p_r': p_r.squeeze(-1),
                    'p_c': p_c.squeeze(-1),
                    'p_f1': p_f1.squeeze(-1),
                    'p_f2': p_f2.squeeze(-1),
                },
                'attn_weights_r': w_r2c,
                'attn_weights_c': w_c2r,
                'w_a2t': w_a2t,
                'w_t2a': w_t2a,
                'mask': mask,
                'nsp_mask': nsp_mask,
                'speaker_ids': speaker_ids,
            }

        return p_hat.squeeze(-1), nsp_logits, nsp_labels, nsp_mask
