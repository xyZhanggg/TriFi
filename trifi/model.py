"""The TriFi network (paper section "View Encoding and Fusion" and the architecture figure).

Input: DFS images x of shape (B, N, F, T) (N images, F Doppler bins, T time frames) and a fixed list of
views, each a tuple of image indices (see trifi/views.py).

1. Shared view encoder, applied to every view:
   a. each DFS image is normalized to zero mean and unit variance;
   b. the DFS projection (two-layer perceptron) maps the F bins of every time frame to a d=128 vector;
   c. intra-view self-attention and attention pooling merge the image vectors of the view per time frame;
   d. a temporal CNN (one 1-D convolution, kernel 5, max-pooling by 2) and a three-layer Transformer
      with a learned class token give the view embedding (256-d).
2. Fusion: a shared scoring layer gives every view embedding a score; each embedding is multiplied by
   V * softmax(score) over the views, and a two-layer fusion Transformer with a class token aggregates
   the weighted embeddings.
3. The projection head maps the fusion class token to the 128-d sample embedding, from which the linear
   classifier gives the logits; the same head maps every view embedding to the space of the cross-view
   consistency objective (trifi/losses.py).

Training-time view dropout (used for the XRF55 runs, p = 0.15; not used on Widar 3.0): every view of a
sample is dropped with probability p, but at least ceil(V / 2) views are kept. A dropped view embedding is
set to zero, its weight is zero (the weights of the kept views sum to their count) and it is masked
in the fusion Transformer. In evaluation mode all views are kept.
"""
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

D_IMAGE = 128   # per-time-frame image vector
D_VIEW = 256    # view embedding
D_SAMPLE = 128  # projected sample / view embedding


def _transformer(num_layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(d_model=D_VIEW, nhead=4, dim_feedforward=1024,
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, num_layers=num_layers)


class TriFiNet(nn.Module):
    """TriFi model over a fixed list of views.

    views: list of image-index tuples, all of the same length.
    num_freq_bins, num_time_frames: F and T of the DFS images.
    classifier_dropout: dropout before the linear classifier.
    view_dropout: probability p of the training-time view dropout (0 = none).

    Module names follow the implementation used for the paper: the dfs_* modules form the shared view
    encoder ("signal" is one DFS image of a view), and the combo_* modules act on the views ("combo" is a
    view): combo_score_head is the shared scoring layer, combo_fusion_transformer the fusion Transformer.
    """

    def __init__(self, views: Sequence[Tuple[int, ...]], num_classes: int, num_freq_bins: int = 121,
                 num_time_frames: int = 100, classifier_dropout: float = 0.4, view_dropout: float = 0.0):
        super().__init__()
        if not views or len({len(v) for v in views}) != 1:
            raise ValueError("views must be a non-empty list of equally sized image-index tuples")
        self.views = [tuple(int(i) for i in v) for v in views]
        self.num_views = len(self.views)
        self.view_size = len(self.views[0])
        self.register_buffer("view_index", torch.tensor(self.views, dtype=torch.long), persistent=False)
        self.view_dropout = float(view_dropout)
        self.min_keep_views = (self.num_views + 1) // 2

        # 1b. DFS projection
        self.dfs_projection = nn.Sequential(
            nn.Linear(num_freq_bins, D_IMAGE), nn.ReLU(), nn.Linear(D_IMAGE, D_IMAGE), nn.LayerNorm(D_IMAGE))
        # 1c. intra-view self-attention and attention pooling over the images of a view
        self.dfs_signal_attention = nn.MultiheadAttention(embed_dim=D_IMAGE, num_heads=4, batch_first=True)
        self.dfs_signal_attention_norm = nn.LayerNorm(D_IMAGE)
        self.dfs_signal_score = nn.Sequential(nn.Linear(D_IMAGE, 1), nn.Tanh())
        # 1d. temporal CNN and Transformer with class token
        self.dfs_local_temporal_cnn = nn.Sequential(
            nn.Conv1d(D_IMAGE, D_VIEW, kernel_size=5, padding=2), nn.BatchNorm1d(D_VIEW), nn.ReLU(),
            nn.MaxPool1d(2))
        self.dfs_global_temporal_transformer = _transformer(num_layers=3)
        self.dfs_temporal_cls_token = nn.Parameter(torch.randn(1, 1, D_VIEW))
        self.dfs_temporal_pos_embedding = nn.Parameter(torch.empty(1, num_time_frames // 2 + 1, D_VIEW))
        nn.init.trunc_normal_(self.dfs_temporal_pos_embedding, std=0.02)
        self.dfs_norm = nn.LayerNorm(D_VIEW)
        self.single_branch_adapter = nn.LayerNorm(D_VIEW)

        # 2. view scoring and fusion
        self.fusion_dropout = nn.Dropout(0.1)
        self.combo_fusion_transformer = _transformer(num_layers=2)
        self.combo_cls_token = nn.Parameter(torch.randn(1, 1, D_VIEW))
        self.combo_score_head = nn.Sequential(nn.LayerNorm(D_VIEW), nn.Linear(D_VIEW, 1))

        # 3. projection head and classifier
        self.projection_head = nn.Sequential(
            nn.Linear(D_VIEW, D_SAMPLE), nn.LayerNorm(D_SAMPLE), nn.GELU(), nn.Linear(D_SAMPLE, D_SAMPLE))
        self.classifier = nn.Sequential(nn.Dropout(float(classifier_dropout)), nn.Linear(D_SAMPLE, num_classes))

    def encode_views(self, x: torch.Tensor) -> torch.Tensor:
        """Shared view encoder: x (B, N, F, T) -> view embeddings (B, V, 256)."""
        batch, k = x.shape[0], self.view_size
        x = x[:, self.view_index]                                   # (B, V, k, F, T)
        x = x.reshape(batch * self.num_views, k, *x.shape[3:])     # (BV, k, F, T)
        bv, _, freq_bins, time_len = x.shape

        # the factor 10 is kept from the implementation used for the paper; it only interacts with the 1e-6 of the std
        x = x.float() * 10.0
        x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True, unbiased=False) + 1e-6)
        x = x.permute(0, 3, 1, 2).reshape(bv * time_len, k, freq_bins)   # one token per image and frame
        x = self.dfs_projection(x)

        attn_out, _ = self.dfs_signal_attention(x, x, x)
        x = self.dfs_signal_attention_norm(x + attn_out)
        weights = torch.softmax(self.dfs_signal_score(x), dim=1)  # attention pooling over the k images
        x = (x * weights).sum(dim=1)

        x = x.view(bv, time_len, D_IMAGE).permute(0, 2, 1).contiguous()
        x = self.dfs_local_temporal_cnn(x).permute(0, 2, 1)       # (BV, T/2, 256)
        x = torch.cat((self.dfs_temporal_cls_token.expand(bv, -1, -1), x), dim=1)
        x = self.dfs_global_temporal_transformer(x + self.dfs_temporal_pos_embedding)
        x = self.dfs_norm(x)
        return self.single_branch_adapter(x[:, 0, :].reshape(batch, self.num_views, D_VIEW))

    def keep_mask(self, batch: int, device: torch.device) -> torch.Tensor:
        """(B, V) boolean mask of the kept views: all True unless view dropout is active (training)."""
        if not (self.training and self.view_dropout > 0 and self.num_views > 1):
            return torch.ones(batch, self.num_views, dtype=torch.bool, device=device)
        keep = torch.rand(batch, self.num_views, device=device) < 1.0 - self.view_dropout
        for b in range(batch):
            kept = int(keep[b].sum().item())
            if kept < self.min_keep_views:   # restore randomly chosen dropped views up to ceil(V / 2)
                off = torch.nonzero(~keep[b], as_tuple=False).squeeze(1)
                keep[b, off[torch.randperm(off.numel(), device=device)[:self.min_keep_views - kept]]] = True
        return keep

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: (B, N, F, T). Returns logits (B, classes), projected view embeddings z_views (B, V, 128) and the
        mask of kept views keep (B, V)."""
        view_tokens = self.fusion_dropout(self.encode_views(x))
        batch = view_tokens.shape[0]
        scores = self.combo_score_head(view_tokens).squeeze(-1)    # (B, V)
        keep = self.keep_mask(batch, view_tokens.device)

        # weighted view embeddings over the kept views: the weights count * softmax(score) have mean one over them
        kept_tokens = view_tokens.masked_fill(~keep.unsqueeze(-1), 0.0)
        weights = torch.softmax(scores.masked_fill(~keep, -1e4), dim=1)
        count = keep.sum(dim=1, keepdim=True).clamp_min(1).to(view_tokens.dtype)   # (B, 1)
        gated = kept_tokens * weights.unsqueeze(-1) * count.unsqueeze(-1)

        tokens = torch.cat((self.combo_cls_token.expand(batch, -1, -1), gated), dim=1)
        # padding mask of the dropped views; the class token is never masked. Without view dropout the mask
        # is all False, which in evaluation mode selects the same attention kernels as the implementation
        # used for the paper, so evaluation matches it exactly
        padding = torch.cat([torch.zeros(batch, 1, dtype=torch.bool, device=keep.device), ~keep], dim=1)
        fused = self.combo_fusion_transformer(tokens, src_key_padding_mask=padding)

        z_global = self.projection_head(fused[:, 0, :])
        return {"logits": self.classifier(z_global), "z_views": self.projection_head(view_tokens), "keep": keep}
