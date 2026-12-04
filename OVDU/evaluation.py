"""Zero-shot predictions and the archived seen/unseen metrics."""
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


@torch.no_grad()
def predict(model, loaders, text_features, device):
    model.eval()
    predictions = {}
    for domain, loader in loaders.items():
        preds, labels = [], []
        for images, targets in tqdm(loader, desc=f"Eval {domain}"):
            embeddings = F.normalize(model.encode_image(images.to(device)), dim=-1)
            preds.extend((embeddings @ text_features.T).argmax(dim=-1).cpu().tolist())
            labels.extend(targets.tolist())
        predictions[domain] = {"preds": np.array(preds), "labels": np.array(labels)}
    return predictions


def _acc(pred_block, class_set):
    """Top-1 accuracy over samples whose label is in class_set (None = all)."""
    preds  = pred_block['preds']
    labels = pred_block['labels']
    if class_set is not None:
        mask = np.isin(labels, list(class_set))
        preds, labels = preds[mask], labels[mask]
    if len(labels) == 0:
        return None
    return float((preds == labels).mean())


def _mean_over_domains(preds_by_domain, domains, class_set):
    """Equal-weight mean of per-domain accuracies (None-domains dropped)."""
    vals = [_acc(preds_by_domain[d], class_set)
            for d in domains if d in preds_by_domain]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _harmonic(a_f, a_r):
    """2 * (1 - A_f) * A_r / ((1 - A_f) + A_r); None-safe, 0 on zero denom."""
    if a_f is None or a_r is None:
        return None
    num = 2.0 * (1.0 - a_f) * a_r
    den = (1.0 - a_f) + a_r
    return float(num / den) if den != 0 else 0.0


def _sub(a, b):
    return None if (a is None or b is None) else a - b


def _config_metrics(unl_preds, zs_preds, forget_domains, retain_domains,
                    seen_classes, heldout_classes):
    seen = set(seen_classes) if seen_classes else None
    unseen = set(heldout_classes) if heldout_classes else None
    # No held-out classes (e.g. cf==1.0): the unseen partition is undefined,
    # so every *_unseen quantity is reported as null rather than reusing "all".
    has_unseen = unseen is not None

    def block(preds):
        return {
            'A_f_seen':   _mean_over_domains(preds, forget_domains, seen),
            'A_f_unseen': (_mean_over_domains(preds, forget_domains, unseen)
                           if has_unseen else None),
            'A_f_all':    _mean_over_domains(preds, forget_domains, None),
            'A_r_seen':   _mean_over_domains(preds, retain_domains, seen),
            'A_r_unseen': (_mean_over_domains(preds, retain_domains, unseen)
                           if has_unseen else None),
            'A_r_all':    _mean_over_domains(preds, retain_domains, None),
        }

    unl = block(unl_preds)
    zs  = block(zs_preds)

    A_f_seen, A_f_unseen, A_f_all = unl['A_f_seen'], unl['A_f_unseen'], unl['A_f_all']
    A_r_seen, A_r_unseen, A_r_all = unl['A_r_seen'], unl['A_r_unseen'], unl['A_r_all']

    # Selectivity: erasure on forget in excess of collateral damage on retain.
    S_seen   = _sub(_sub(zs['A_f_seen'],   A_f_seen),
                    _sub(zs['A_r_seen'],   A_r_seen))
    S_unseen = _sub(_sub(zs['A_f_unseen'], A_f_unseen),
                    _sub(zs['A_r_unseen'], A_r_unseen))
    if S_seen is None or abs(S_seen) < 0.02:
        S_ratio = None
    else:
        S_ratio = None if S_unseen is None else S_unseen / S_seen

    derived = {
        # Partition-matched harmonic means (new definition).
        'H_seen':   _harmonic(A_f_seen,   A_r_seen),
        'H_unseen': _harmonic(A_f_unseen, A_r_unseen),
        'H_all':    _harmonic(A_f_all,    A_r_all),
        # Old definition: each partition's A_f against the undecomposed A_r_all.
        'H_seen_old':   _harmonic(A_f_seen,   A_r_all),
        'H_unseen_old': _harmonic(A_f_unseen, A_r_all),
        'gap_f': _sub(A_f_seen, A_f_unseen),
        'gap_r': _sub(A_r_seen, A_r_unseen),
        'S_seen':   S_seen,
        'S_unseen': S_unseen,
        'S_ratio':  S_ratio,
    }

    return {
        'primary_quantities':          unl,
        'zeroshot_primary_quantities': zs,
        'derived_quantities':          derived,
    }
