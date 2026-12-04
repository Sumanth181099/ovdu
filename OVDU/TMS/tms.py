"""Targeted Manifold Scattering and Fisher gradient masking."""
from contextlib import nullcontext
from itertools import cycle

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def tms_loss(
    z_anchor_r: torch.Tensor,
    z_pos_mean_r: torch.Tensor,
    z_f: torch.Tensor,
    yr: torch.Tensor,
    yf: torch.Tensor,
    beta: float = 0.1,
    m_retain: float = 0.0,
    m_confuse: float = 0.3,
    w_retain: float = 1.0,
    w_confuse: float = 1.0,
) -> torch.Tensor:
    """Compare same-class retain positives and mine cross-class neighbours."""
    positive_similarity = (z_anchor_r * z_pos_mean_r).sum(dim=-1, keepdim=True)
    same_class = yr[:, None] == yf[None, :]
    similarity = (z_anchor_r @ z_f.T).masked_fill(~same_class, -1e9)
    retain_loss = -F.logsigmoid(beta * (positive_similarity - similarity - m_retain))
    retain_loss = retain_loss.masked_fill(~same_class, 0).sum()
    retain_loss = retain_loss / same_class.float().sum().clamp(min=1)

    nearest = (z_f @ z_anchor_r.T).masked_fill(same_class.T, -1e9).max(dim=1).values
    valid = nearest > -1e8
    confuse_loss = -F.logsigmoid(beta * (nearest - m_confuse))
    confuse_loss = confuse_loss.masked_fill(~valid, 0).sum()
    confuse_loss = confuse_loss / valid.float().sum().clamp(min=1)
    return w_retain * retain_loss + w_confuse * confuse_loss


def compute_fisher(
    model,
    dataloader: DataLoader,
    forward_fn,
    device: str,
    num_batches: int = 10,
) -> dict:
    """
    Diagonal empirical Fisher Information per parameter.

    F(i) = (1/N) * Σ_batches (∂L/∂θ_i)²

    The loss is F.cross_entropy(forward_fn(images), labels) — the same
    supervised loss used throughout the unlearning pipeline.

    Parameters
    ----------
    model       : the model (parameters with requires_grad=True are tracked)
    dataloader  : data source (forget or retain loader)
    forward_fn  : callable  images → logits  (same closure used in training)
    device      : 'cuda' or 'cpu'
    num_batches : number of batches to accumulate over

    Returns
    -------
    dict  param_name → Fisher tensor (same shape as parameter, on CPU)
    """
    model.eval()

    # Initialise accumulators for all trainable parameters
    fisher: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            fisher[name] = torch.zeros_like(p, device='cpu')

    n = min(num_batches, len(dataloader))
    if n == 0:
        return fisher

    for batch_idx, (images, labels) in enumerate(dataloader):
        if batch_idx >= n:
            break

        images = images.to(device)
        labels = labels.to(device)

        # Zero gradients before each backward
        for p in model.parameters():
            if p.grad is not None:
                p.grad.zero_()

        # Forward + CE loss + backward
        # NOTE: torch.no_grad() is intentionally NOT used here — gradients
        # must flow through the model for Fisher to be meaningful.
        logits = forward_fn(images)
        loss   = F.cross_entropy(logits, labels)
        loss.backward()

        # Accumulate squared gradients (no_grad only for this bookkeeping step)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[name] += (p.grad.detach().clone() ** 2).cpu()

    # Normalise by number of batches processed
    with torch.no_grad():
        for name in fisher:
            fisher[name] /= n

    # Leave model gradients clean
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()

    return fisher

def fisher_mask(model, forget_loader, retain_loader, text_features, threshold, device):
    def logits(images):
        return F.normalize(model.encode_image(images), dim=-1) @ text_features.T

    forget = compute_fisher(model, forget_loader, logits, device)
    retain = compute_fisher(model, retain_loader, logits, device)
    mask = {
        name: ((score - retain[name]) / (score + retain[name] + 1e-8) > threshold).to(device)
        for name, score in forget.items()
    }
    selected = sum(t.sum().item() for t in mask.values())
    total = sum(t.numel() for t in mask.values())
    if not selected:
        raise RuntimeError("The Fisher mask selected zero parameters.")
    print(f"Fisher threshold {threshold:g}, selected {selected:,}/{total:,} parameters")
    return mask


def train(model, forget_loader, retain_loader, text_features, args, device):
    params = dict(model.named_parameters())
    mask = fisher_mask(model, forget_loader, retain_loader, text_features,
                       args.fisher_threshold, device)
    optimizer = torch.optim.AdamW(
        [params[name] for name, selected in mask.items() if selected.any()],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    n_r, n_f = len(retain_loader.dataset), len(forget_loader.dataset)
    alpha_r, alpha_f = n_r / (n_r + n_f), n_f / (n_r + n_f)
    print(f"Support sizes and CE weights: retain={n_r} ({alpha_r:.4f}), "
          f"forget={n_f} ({alpha_f:.4f})")
    backbone = None

    def capture(_module, _inputs, output):
        nonlocal backbone
        backbone = output

    def encode(images):
        nonlocal backbone
        projected = F.normalize(model.encode_image(images), dim=-1)
        if args.ce_only:
            return projected, None
        features, backbone = backbone, None
        if features.ndim == 3:
            features = features[:, 0, :]
        return projected, F.normalize(features, dim=-1)

    history = []
    # ViTs expose the pooled norm; MobileCLIP exposes the final trunk norm.
    layer = (model.visual.trunk.norm if args.model == "MobileCLIP2-B"
             else model.visual.ln_post)
    with nullcontext() if args.ce_only else layer.register_forward_hook(capture):
        model.train()
        for epoch in range(1, args.epochs + 1):
            losses = dict(L_retain=0.0, L_forget=0.0, L_tms=0.0, L_total=0.0)
            if len(forget_loader) > len(retain_loader):
                batches = zip(cycle(retain_loader), forget_loader)
            else:
                batches = zip(retain_loader, cycle(forget_loader))
            for step, ((xr, yr), (xf, yf)) in enumerate(batches, 1):
                xr, yr, xf, yf = (tensor.to(device) for tensor in (xr, yr, xf, yf))
                projected_r, zr = encode(xr)
                projected_f, zf = encode(xf)
                retain_ce = alpha_r * F.cross_entropy(projected_r @ text_features.T, yr)
                forget_ce = alpha_f * F.cross_entropy(projected_f @ text_features.T, yf)
                loss = retain_ce - forget_ce
                tms_value = 0.0
                if not args.ce_only:
                    same = yr[:, None] == yr[None, :]
                    same.fill_diagonal_(False)
                    positive_count = same.float().sum(dim=1, keepdim=True).clamp(min=1)
                    positive_mean = (zr[None, :, :] * same.float()[:, :, None]).sum(dim=1)
                    positive_mean = F.normalize(positive_mean / positive_count, dim=-1)
                    geometric_loss = tms_loss(zr, positive_mean, zf, yr, yf)
                    loss = loss + 0.5 * geometric_loss
                    tms_value = geometric_loss.detach().item()
                model.zero_grad(set_to_none=True)
                loss.backward()
                for name, selected in mask.items():
                    if params[name].grad is not None:
                        params[name].grad.mul_(selected)
                optimizer.step()

                for key, value in zip(losses, (retain_ce.item(), forget_ce.item(),
                                                tms_value, loss.item())):
                    losses[key] += value

            history.append({"epoch": epoch, "steps": step,
                            **{key: value / step for key, value in losses.items()}})
            print(f"Epoch {epoch:02d} | loss={losses['L_total'] / step:.4f}")
    return history, alpha_r, alpha_f
