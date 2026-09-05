"""Training and prediction functions for Zigzag DIAM variants."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.dataset import make_loader


def train_zigzag_vanilla(model, ds, tr_indices, device, lr=0.0014476, weight_decay=0.000679,
                         batch_size=32, max_epochs=100, patience=20):
    """Train vanilla Zigzag DIAM with SmoothL1 loss."""
    n_val = max(1, int(0.1 * len(tr_indices)))
    perm = np.random.permutation(tr_indices)
    vi, ti = perm[:n_val], perm[n_val:]

    tl = make_loader(ds, ti, shuffle=True, batch_size=batch_size)
    vl = make_loader(ds, vi, shuffle=False, batch_size=batch_size)

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.SmoothL1Loss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)
    best_val, best_sd, wait = float('inf'), None, 0

    for _ in range(max_epochs):
        model.train()
        for audio, text, speakers, gaps, lengths, yb in tl:
            opt.zero_grad()
            preds = model(audio.to(device), text.to(device), speakers.to(device), lengths, gaps.to(device))
            crit(preds, yb.to(device)).backward()
            opt.step()

        model.eval()
        vl_loss = 0.0
        with torch.no_grad():
            for audio, text, speakers, gaps, lengths, yb in vl:
                preds = model(audio.to(device), text.to(device), speakers.to(device), lengths, gaps.to(device))
                vl_loss += crit(preds, yb.to(device)).item() * len(yb)
        vl_loss /= len(vl.dataset)
        scheduler.step(vl_loss)

        if vl_loss < best_val:
            best_val = vl_loss
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_sd)
    return model


def train_zigzag_nsp(model, ds, tr_indices, device, lr=0.0014476, weight_decay=0.000679,
                     batch_size=32, beta=0.2, max_epochs=100, patience=20):
    """Train Zigzag DIAM with disagreement loss + NSP auxiliary loss."""
    n_val = max(1, int(0.1 * len(tr_indices)))
    perm = np.random.permutation(tr_indices)
    vi, ti = perm[:n_val], perm[n_val:]

    tl = make_loader(ds, ti, shuffle=True, batch_size=batch_size)
    vl = make_loader(ds, vi, shuffle=False, batch_size=batch_size)

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)
    best_val, best_sd, wait = float('inf'), None, 0

    for _ in range(max_epochs):
        model.train()
        for audio, text, speakers, gaps, lengths, yb in tl:
            opt.zero_grad()

            audio = audio.to(device)
            text = text.to(device)
            speakers = speakers.to(device)
            gaps = gaps.to(device)
            yb = yb.to(device)

            p_hat, nsp_logits, nsp_labels, mask = model(audio, text, speakers, lengths, gaps)

            loss_main = F.smooth_l1_loss(p_hat, yb)

            valid_mask = ~mask
            loss_nsp = F.binary_cross_entropy_with_logits(
                nsp_logits[valid_mask], nsp_labels[valid_mask]
            )

            total_loss = loss_main + beta * loss_nsp
            total_loss.backward()
            opt.step()

        model.eval()
        vl_loss = 0.0
        with torch.no_grad():
            for audio, text, speakers, gaps, lengths, yb in vl:
                audio = audio.to(device)
                text = text.to(device)
                speakers = speakers.to(device)
                gaps = gaps.to(device)
                yb = yb.to(device)

                p_hat, nsp_logits, nsp_labels, mask = model(audio, text, speakers, lengths, gaps)
                vl_loss += F.smooth_l1_loss(p_hat, yb).item() * len(yb)
        vl_loss /= len(vl.dataset)
        scheduler.step(vl_loss)

        if vl_loss < best_val:
            best_val = vl_loss
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_sd)
    return model


def predict(model, ds, te_indices, device, batch_size=32, model_type='standard'):
    """Run inference. model_type='nsp' handles ZigzagWithNSP multi-output forward."""
    model.eval()
    out = []
    vl = make_loader(ds, te_indices, shuffle=False, batch_size=batch_size)
    with torch.no_grad():
        for audio, text, speakers, gaps, lengths, _ in vl:
            audio = audio.to(device)
            text = text.to(device)
            speakers = speakers.to(device)
            gaps = gaps.to(device)

            if model_type == 'nsp':
                p_hat, _, _, _ = model(audio, text, speakers, lengths, gaps)
            else:
                p_hat = model(audio, text, speakers, lengths, gaps)
            out.append(p_hat.cpu().numpy())
    return np.concatenate(out) if out else np.array([])
