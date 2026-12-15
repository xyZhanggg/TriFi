"""Training objective of TriFi (paper section "Cross-View Consistency Learning").

L_total = L_CE + lambda_is * L_is + lambda_ca * L_ca, with both weights multiplied by the ramp r(e),
i.e. L_total = L_CE + r(e) * (lambda_ca * L_ca + lambda_is * L_is), where

* L_CE is the label-smoothed cross-entropy of the classifier logits;
* L_is (intra-sample consistency) is the mean squared distance of the l2-normalized projected view
  embeddings of a sample to their centroid, averaged over the views and then over the batch;
* L_ca (class-aware contrast) is a supervised contrastive loss over the l2-normalized view centroids of
  the samples in the batch with temperature tau: same-class samples are positives, the others negatives;
  samples without a same-class partner in the batch are skipped;
* r(e) is the linear ramp of the consistency weights over the first epochs (:func:`ramp_weight`).

With training-time view dropout (trifi/model.py) only the kept views enter the centroid and L_is.
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def consistency_losses(z_views: torch.Tensor, labels: torch.Tensor, tau: float,
                       keep: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (L_is, L_ca) for projected view embeddings z_views (B, V, D) and labels (B,).

    keep: optional (B, V) boolean mask of the kept views (default: all views). Computed in FP32.
    """
    batch, num_views, _ = z_views.shape
    z = F.normalize(z_views.float(), p=2, dim=-1)
    if keep is None:
        keep = torch.ones(batch, num_views, dtype=torch.bool, device=z.device)
    weight = keep.to(z.dtype)
    count = weight.sum(dim=1, keepdim=True).clamp_min(1.0)                  # (B, 1) kept views
    centroid = (z * weight[..., None]).sum(dim=1) / count                   # (B, D)
    sq_dist = ((z - centroid[:, None, :]) ** 2).sum(dim=-1)                 # (B, V)
    loss_is = ((sq_dist * weight).sum(dim=1) / count.squeeze(1)).mean()

    proto = F.normalize(centroid, p=2, dim=-1)
    logits = proto @ proto.t() / tau
    self_mask = torch.eye(batch, device=z.device, dtype=torch.bool)
    pos_mask = labels[:, None].eq(labels[None, :]) & ~self_mask
    logits = logits.masked_fill(self_mask, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    log_prob = torch.where(pos_mask, log_prob, torch.zeros_like(log_prob))
    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0
    if not valid.any():
        return loss_is, torch.zeros((), device=z.device, dtype=loss_is.dtype)
    loss_ca = -(log_prob.sum(dim=1)[valid] / pos_count[valid].to(log_prob.dtype)).mean()
    return loss_is, loss_ca


def ramp_weight(epoch: int, ramp_epochs: int) -> float:
    """Linear ramp r(e) of the consistency weights: (e + 1) / ramp_epochs, capped at one (e 0-based), i.e.
    1 / ramp_epochs of the full weight in the first epoch and the full weight from epoch ramp_epochs on."""
    if ramp_epochs <= 0:
        return 1.0
    return min(1.0, float(epoch + 1) / float(ramp_epochs))


def total_loss(logits: torch.Tensor, z_views: torch.Tensor, labels: torch.Tensor, ce: torch.nn.Module,
               lambda_is: float, lambda_ca: float, tau: float, ramp: float,
               keep: Optional[torch.Tensor] = None):
    """L_total with ramp weight r(e) = ramp. Returns (L_total, L_CE, L_is, L_ca)."""
    loss_ce = ce(logits, labels)
    loss_is, loss_ca = consistency_losses(z_views, labels, tau, keep)
    total = loss_ce + ramp * (lambda_ca * loss_ca + lambda_is * loss_is)
    return total, loss_ce, loss_is, loss_ca
