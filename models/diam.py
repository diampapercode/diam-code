import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalTurnFusion(nn.Module):
    """Fuses audio (1024-d) and text (768-d) into a single turn embedding."""

    def __init__(self, audio_dim=1024, text_dim=768, hidden_dim=128):
        super().__init__()
        self.proj_audio = nn.Linear(audio_dim, hidden_dim)
        self.proj_text = nn.Linear(text_dim, hidden_dim)
        self.attn_a2t = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.attn_t2a = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.fc_fuse = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, audio_feats, text_feats, return_attn_weights=False):
        a_proj = self.proj_audio(audio_feats)
        t_proj = self.proj_text(text_feats)
        B, T, D = a_proj.shape

        a_proj_bt = a_proj.view(B * T, 1, D)
        t_proj_bt = t_proj.view(B * T, 1, D)

        attn_a_out, w_a2t = self.attn_a2t(query=a_proj_bt, key=t_proj_bt, value=t_proj_bt)
        attn_t_out, w_t2a = self.attn_t2a(query=t_proj_bt, key=a_proj_bt, value=a_proj_bt)

        fused_bt = torch.cat([attn_a_out, attn_t_out], dim=-1)
        fused_bt = F.relu(self.fc_fuse(fused_bt))
        fused = fused_bt.view(B, T, D)

        if return_attn_weights:
            w_a2t_mean = w_a2t.view(B, T, -1).mean(dim=-1) if w_a2t is not None else None
            w_t2a_mean = w_t2a.view(B, T, -1).mean(dim=-1) if w_t2a is not None else None
            return fused, w_a2t_mean, w_t2a_mean

        return fused


class SpeakerInterleavedLSTM(nn.Module):
    """Two interleaved LSTM cells, one per speaker, with cross-context."""

    def __init__(self, input_dim=128, hidden_dim=128, ablation_mode='full'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ablation_mode = ablation_mode

        self.lstm_r = nn.LSTMCell(input_size=input_dim * 2, hidden_size=hidden_dim)
        self.lstm_c = nn.LSTMCell(input_size=input_dim * 2, hidden_size=hidden_dim)

        self.context_proj_r = nn.Linear(hidden_dim + input_dim, input_dim)
        self.context_proj_c = nn.Linear(hidden_dim + input_dim, input_dim)

    def forward(self, turn_embeddings, speaker_ids, lengths):
        B, T, D = turn_embeddings.shape
        device = turn_embeddings.device

        h_r = torch.zeros(B, self.hidden_dim, device=device)
        c_r = torch.zeros(B, self.hidden_dim, device=device)
        h_c = torch.zeros(B, self.hidden_dim, device=device)
        c_c = torch.zeros(B, self.hidden_dim, device=device)

        final_h_r = h_r.clone()
        final_h_c = h_c.clone()

        seq_h_r = []
        seq_h_c = []

        for t in range(T):
            v_t = turn_embeddings[:, t, :]
            spk = speaker_ids[:, t]

            mask_c = (spk == 0).float().unsqueeze(1)

            if self.ablation_mode == 'dual-lstm-no-cross':
                ctx_c = torch.zeros(B, D, device=device)
            else:
                ctx_c = self.context_proj_c(torch.cat([v_t, h_r], dim=-1))

            lstm_in_c = torch.cat([v_t, torch.tanh(ctx_c)], dim=-1)
            new_h_c, new_c_c = self.lstm_c(lstm_in_c, (h_c, c_c))

            h_c = mask_c * new_h_c + (1 - mask_c) * h_c
            c_c = mask_c * new_c_c + (1 - mask_c) * c_c

            mask_r = (spk == 1).float().unsqueeze(1)

            if self.ablation_mode == 'dual-lstm-no-cross':
                ctx_r = torch.zeros(B, D, device=device)
            else:
                ctx_r = self.context_proj_r(torch.cat([v_t, h_c], dim=-1))

            lstm_in_r = torch.cat([v_t, torch.tanh(ctx_r)], dim=-1)
            new_h_r, new_c_r = self.lstm_r(lstm_in_r, (h_r, c_r))

            h_r = mask_r * new_h_r + (1 - mask_r) * h_r
            c_r = mask_r * new_c_r + (1 - mask_r) * c_r

            is_final_step = (t == lengths - 1).float().unsqueeze(1)
            final_h_r = is_final_step * h_r + (1 - is_final_step) * final_h_r
            final_h_c = is_final_step * h_c + (1 - is_final_step) * final_h_c

            seq_h_r.append(h_r.unsqueeze(1))
            seq_h_c.append(h_c.unsqueeze(1))

        seq_h_r = torch.cat(seq_h_r, dim=1)
        seq_h_c = torch.cat(seq_h_c, dim=1)

        return final_h_r, final_h_c, seq_h_r, seq_h_c


class CrossSpeakerGlobalAttention(nn.Module):
    """Cross-attention between final states and co-speaker trajectories."""

    def __init__(self, hidden_dim=128):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)

    def forward(self, h_r, h_c, seq_h_r, seq_h_c, mask=None, return_attn_weights=False):
        h_r_q = h_r.unsqueeze(1)
        h_c_q = h_c.unsqueeze(1)

        h_r_star, w_r2c = self.attn(query=h_r_q, key=seq_h_c, value=seq_h_c, key_padding_mask=mask)
        h_c_star, w_c2r = self.attn(query=h_c_q, key=seq_h_r, value=seq_h_r, key_padding_mask=mask)

        if return_attn_weights:
            return h_r_star.squeeze(1), h_c_star.squeeze(1), w_r2c, w_c2r

        return h_r_star.squeeze(1), h_c_star.squeeze(1)


class DIAM(nn.Module):
    """
    Dyadic Interaction Attention Model.
    Cross-modal turn fusion, speaker-interleaved LSTMs, cross-speaker attention.
    """

    def __init__(self, audio_dim=1024, text_dim=768, hidden_dim=128, ablation_mode='full',
                 use_alignment=False, use_discretized_gaps=False):
        super().__init__()
        self.ablation_mode = ablation_mode
        self.use_alignment = use_alignment
        self.use_discretized_gaps = use_discretized_gaps

        self.fusion = CrossModalTurnFusion(audio_dim, text_dim, hidden_dim)

        if self.use_discretized_gaps:
            self.gap_emb = nn.Embedding(5, hidden_dim)
        else:
            self.gap_proj = nn.Linear(1, hidden_dim)

        if self.use_alignment:
            self.alignment_proj = nn.Linear(1, hidden_dim)

        self.interleaved_lstm = SpeakerInterleavedLSTM(
            hidden_dim, hidden_dim, ablation_mode=self.ablation_mode
        )
        self.global_attn = CrossSpeakerGlobalAttention(hidden_dim)

        self.head_r = nn.Linear(hidden_dim, 1)
        self.head_c = nn.Linear(hidden_dim, 1)
        self.head_f1 = nn.Linear(hidden_dim, 1)
        self.head_f2 = nn.Linear(hidden_dim, 1)

    def forward(self, audio_feats, text_feats, speaker_ids, lengths, gap_feats,
                return_intermediates=False):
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

        if self.ablation_mode == 'dual-lstm-no-cross':
            f1 = (h_r + h_c) / 2.0
            return self.head_f1(f1).squeeze(-1)

        mask = torch.arange(T, device=device).unsqueeze(0).expand(B, T) >= lengths.unsqueeze(1)

        if return_intermediates:
            h_r_star, h_c_star, w_r2c, w_c2r = self.global_attn(
                h_r, h_c, seq_h_r, seq_h_c, mask=mask, return_attn_weights=True
            )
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
                'v_t': v_t,
                'final_h_r': h_r,
                'final_h_c': h_c,
                'seq_h_r': seq_h_r,
                'seq_h_c': seq_h_c,
                'h_r_star': h_r_star,
                'h_c_star': h_c_star,
                'p_r': p_r.squeeze(-1),
                'p_c': p_c.squeeze(-1),
                'p_f1': p_f1.squeeze(-1),
                'p_f2': p_f2.squeeze(-1),
                'w_r2c': w_r2c,
                'w_c2r': w_c2r,
                'w_a2t': w_a2t,
                'w_t2a': w_t2a,
                'mask': mask,
            }

        return p_hat.squeeze(-1)
