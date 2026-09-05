"""DialogueRNN adapted for conversation-level disagreement regression.

Based on: Majumder et al., "DialogueRNN: An Attentive RNN for Emotion
Detection in Conversations," AAAI 2019. Implements all three recurrences
of the original (global GRU, party GRUs, emotion GRU) with query-conditioned
attention over global history. Adapted from utterance-level emotion
classification to conversation-level scalar regression with the same
cross-modal turn fusion used by Zigzag DIAM for a fair comparison.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.diam import CrossModalTurnFusion


class DialogueRNN(nn.Module):
    def __init__(self, audio_dim=1024, text_dim=768, hidden_dim=128,
                 use_alignment=False, use_discretized_gaps=False,
                 listener_update=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.listener_update = listener_update

        self.fusion = CrossModalTurnFusion(audio_dim, text_dim, hidden_dim)

        self.use_alignment = use_alignment
        self.use_discretized_gaps = use_discretized_gaps

        if self.use_discretized_gaps:
            self.gap_emb = nn.Embedding(5, hidden_dim)
        else:
            self.gap_proj = nn.Linear(1, hidden_dim)

        if self.use_alignment:
            self.alignment_proj = nn.Linear(1, hidden_dim)

        # Global GRU: consumes [u_t ; q_{s(t),t-1}] (utterance + speaker's previous party state)
        self.global_gru = nn.GRUCell(input_size=hidden_dim * 2, hidden_size=hidden_dim)

        # Party GRUs: consume [u_t ; c_t] (utterance + attention context), active speaker only
        self.party_gru_r = nn.GRUCell(input_size=hidden_dim * 2, hidden_size=hidden_dim)
        self.party_gru_c = nn.GRUCell(input_size=hidden_dim * 2, hidden_size=hidden_dim)

        # Emotion GRU: consumes the active speaker's updated party state
        self.emotion_gru = nn.GRUCell(input_size=hidden_dim, hidden_size=hidden_dim)

        # Bilinear attention over global history, conditioned on the current utterance
        self.attn_w = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Listener state update (optional, DialogueRNN-l variant)
        if self.listener_update:
            self.listener_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        # Regression heads (4-head ensemble, same as DIAM for fair comparison)
        self.head_r = nn.Linear(hidden_dim, 1)
        self.head_c = nn.Linear(hidden_dim, 1)
        self.head_mean = nn.Linear(hidden_dim, 1)
        self.head_emotion = nn.Linear(hidden_dim, 1)

    def _attend_global(self, history_stack, u_t):
        """Bilinear attention over global states, conditioned on current utterance."""
        q = self.attn_w(u_t).unsqueeze(2)             # (B, H, 1)
        scores = torch.bmm(history_stack, q).squeeze(2)  # (B, T_hist)
        weights = F.softmax(scores, dim=-1)
        return (weights.unsqueeze(-1) * history_stack).sum(dim=1)

    def forward(self, audio_feats, text_feats, speaker_ids, lengths, gap_feats):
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

        h_global = torch.zeros(B, self.hidden_dim, device=device)
        h_party_r = torch.zeros(B, self.hidden_dim, device=device)
        h_party_c = torch.zeros(B, self.hidden_dim, device=device)
        h_emotion = torch.zeros(B, self.hidden_dim, device=device)

        final_h_r = h_party_r.clone()
        final_h_c = h_party_c.clone()
        final_h_emotion = h_emotion.clone()

        global_history = []

        for t in range(T):
            u_t = v_t[:, t, :]
            spk = speaker_ids[:, t]

            mask_c = (spk == 0).float().unsqueeze(1)
            mask_r = (spk == 1).float().unsqueeze(1)
            valid = (spk >= 0).float().unsqueeze(1)

            # Global GRU: [u_t ; q_{s(t),t-1}] -- speaker's PREVIOUS party state
            q_prev = mask_r * h_party_r + mask_c * h_party_c
            new_h_global = self.global_gru(torch.cat([u_t, q_prev], dim=-1), h_global)
            h_global = valid * new_h_global + (1 - valid) * h_global
            global_history.append(h_global)

            # Attention over global history, conditioned on current utterance
            hist_stack = torch.stack(global_history, dim=1)
            attn_ctx = self._attend_global(hist_stack, u_t)

            # Party GRUs: [u_t ; c_t] -- utterance + ATTENTION CONTEXT
            party_input = torch.cat([u_t, attn_ctx], dim=-1)

            new_h_c = self.party_gru_c(party_input, h_party_c)
            h_party_c = mask_c * new_h_c + (1 - mask_c) * h_party_c

            new_h_r = self.party_gru_r(party_input, h_party_r)
            h_party_r = mask_r * new_h_r + (1 - mask_r) * h_party_r

            # Listener update variant
            if self.listener_update:
                speaker_state = mask_r * h_party_r + mask_c * h_party_c
                listener_input = torch.cat([speaker_state, h_global], dim=-1)
                listener_update_vec = torch.tanh(self.listener_proj(listener_input))
                h_party_c = (1 - mask_c) * (h_party_c + 0.1 * listener_update_vec) + mask_c * h_party_c
                h_party_r = (1 - mask_r) * (h_party_r + 0.1 * listener_update_vec) + mask_r * h_party_r

            # Emotion GRU: consumes the active speaker's updated party state
            q_active = mask_r * h_party_r + mask_c * h_party_c
            new_h_emotion = self.emotion_gru(q_active, h_emotion)
            h_emotion = valid * new_h_emotion + (1 - valid) * h_emotion

            is_final = (t == lengths - 1).float().unsqueeze(1)
            final_h_r = is_final * h_party_r + (1 - is_final) * final_h_r
            final_h_c = is_final * h_party_c + (1 - is_final) * final_h_c
            final_h_emotion = is_final * h_emotion + (1 - is_final) * final_h_emotion

        # 4-head regression ensemble (same structure as DIAM for fair comparison)
        p_r = self.head_r(final_h_r)
        p_c = self.head_c(final_h_c)
        p_mean = self.head_mean((final_h_r + final_h_c) / 2.0)
        p_emotion = self.head_emotion(final_h_emotion)

        p_hat = (p_r + p_c + p_mean + p_emotion) / 4.0
        return p_hat.squeeze(-1)
