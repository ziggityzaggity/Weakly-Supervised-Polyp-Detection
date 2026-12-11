"""M2: score every patch, keep the top-k per frame, then a temporal transformer over frames.

forward(cls [T, 384], patch [T, 256, 384]) -> interface-2 dict plus
  "patch_scores" [T, 256]  the scorer's logit for every patch (learned selector only)
  "aux_logit"    scalar    video logit from the scorer alone (smooth max over frames)

Selectors (same class, so the baselines differ from M2 only in how patches are picked):
  "learned"  top-k of the patch scorer                       (M2)
  "random"   k random patches per frame                      (baseline; fixed seed at eval)
  "norm"     the k patches with the largest feature norm     (baseline)

Why two loss terms: top-k indexing passes no gradient to the scores that chose the
patches. Two things fix that. (1) Each selected token is multiplied by sigmoid(score),
so the video loss reaches the scorer through the patches it kept. (2) An auxiliary MIL
loss trains the scorer directly: frame score = mean of its top-k patch logits, video
score = smooth max over frames, BCE against the video label.
loss = BCE(video_logit) + aux_weight * BCE(aux_logit)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from interfaces import CLS_DIM, N_PATCHES, VideoModel, sinusoidal_positions


def smooth_max(x, r=5.0):
    """Log-sum-exp pooling: between mean (r -> 0) and max (r -> inf); gradient reaches every frame."""
    return (torch.logsumexp(r * x, dim=0) - torch.log(torch.tensor(float(x.shape[0]), device=x.device))) / r


class PatchScorer(nn.Module):
    """Small MLP giving each patch token one polyp logit."""

    def __init__(self, input_dim=CLS_DIM, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, patch):              # [T, 256, 384] -> [T, 256]
        return self.net(patch).squeeze(-1)


class AttentionPool(nn.Module):
    """ABMIL-style attention pooling over the k kept patches of each frame: [T, k, d] -> [T, d]."""

    def __init__(self, d, hidden=64):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h):
        a = torch.softmax(self.score(h), dim=1)   # [T, k, 1]
        return (a * h).sum(dim=1)


class TopKPatchTransformer(VideoModel):
    uses_patches = True

    def __init__(self, k=8, selector="learned", input_dim=CLS_DIM, d_model=256, nhead=4,
                 num_layers=2, dim_feedforward=512, dropout=0.2, aux_weight=0.5, use_cls=False,
                 token_mode="patch"):
        super().__init__()
        if selector not in ("learned", "random", "norm"):
            raise ValueError(f"unknown selector {selector!r}")
        if not 1 <= k <= N_PATCHES:
            raise ValueError(f"k must be in 1..{N_PATCHES}")
        if token_mode not in ("patch", "frame"):
            raise ValueError(f"unknown token_mode {token_mode!r}")
        self.k, self.selector, self.aux_weight, self.use_cls = k, selector, aux_weight, use_cls
        # "patch": attention over all T*k kept patch tokens (the plan's M2)
        # "frame": the k patches of each frame are pooled first, attention over T frame tokens
        self.token_mode = token_mode
        self.d_model = d_model

        self.scorer = PatchScorer(input_dim) if selector == "learned" else None
        self.patch_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model))
        self.pool = AttentionPool(d_model) if token_mode == "frame" else None
        if token_mode == "patch":   # where each kept patch sits in the 16x16 grid
            self.patch_pos = nn.Parameter(torch.zeros(N_PATCHES, d_model))
            nn.init.normal_(self.patch_pos, std=0.02)
        # use_cls=True adds each frame's CLS token, but then the model can ignore patches entirely
        self.cls_proj = nn.Linear(input_dim, d_model) if use_cls else None

        self.video_token = nn.Parameter(torch.zeros(1, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.video_head = nn.Linear(d_model, 1)
        self.frame_head = nn.Linear(d_model, 1)

    def select(self, patch, scores):
        T = patch.shape[0]
        if self.selector == "learned":
            return scores.topk(self.k, dim=1).indices
        if self.selector == "norm":
            return patch.norm(dim=-1).topk(self.k, dim=1).indices
        # random: fresh draw while training, a fixed draw at eval so results are reproducible
        g = None if self.training else torch.Generator().manual_seed(0)
        r = torch.rand(T, N_PATCHES, generator=g).to(patch.device)
        return r.topk(self.k, dim=1).indices

    def forward(self, cls, patch=None):
        if patch is None:
            raise ValueError("TopKPatchTransformer needs patch tokens")
        T, _, D = patch.shape
        scores = self.scorer(patch) if self.scorer is not None else None      # [T, 256]
        idx = self.select(patch, scores)                                       # [T, k]
        kept = patch.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))            # [T, k, 384]
        h = self.patch_proj(kept)                                              # [T, k, d]
        if scores is not None:
            kept_scores = scores.gather(1, idx)                                # [T, k]
            h = h * torch.sigmoid(kept_scores).unsqueeze(-1)
        time_pos = sinusoidal_positions(T, self.d_model, patch.device)          # [T, d]
        if self.token_mode == "frame":
            tokens = self.pool(h)                                              # [T, d]
            if self.cls_proj is not None:
                tokens = tokens + self.cls_proj(cls)
            tokens = tokens + time_pos
        else:
            h = h + self.patch_pos[idx] + time_pos.unsqueeze(1)                # [T, k, d]
            if self.cls_proj is not None:
                h = h + self.cls_proj(cls).unsqueeze(1)
            tokens = h.reshape(T * self.k, -1)                                 # [T*k, d]
        x = torch.cat([self.video_token, tokens], dim=0).unsqueeze(0)          # [1, n+1, d]
        x = self.temporal(x).squeeze(0)
        frame_states = x[1:] if self.token_mode == "frame" else x[1:].reshape(T, self.k, -1).mean(dim=1)

        out = {
            "video_logit": self.video_head(x[0]).squeeze(-1),
            "frame_logits": self.frame_head(frame_states).squeeze(-1),
            "selected_patches": idx,
        }
        if scores is not None:
            out["patch_scores"] = scores
            out["aux_logit"] = smooth_max(kept_scores.mean(dim=1))
        return out

    def compute_loss(self, out, label, pos_weight=None):
        loss = super().compute_loss(out, label, pos_weight)
        if "aux_logit" in out and self.aux_weight > 0:
            loss = loss + self.aux_weight * F.binary_cross_entropy_with_logits(
                out["aux_logit"].reshape(1), label.reshape(1).to(out["aux_logit"].dtype), pos_weight=pos_weight)
        return loss
