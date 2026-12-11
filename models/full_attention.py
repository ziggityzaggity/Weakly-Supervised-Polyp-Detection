"""M2 accuracy reference: full patch attention (all 256 patches of every frame) on short clips.

Project plan, M2 step 2: "Train full patch attention on short clips as the accuracy reference."
Every patch token of `clip_len` consecutive frames attends to every other one, so attention
runs over clip_len * 256 (+1) tokens. This is the cost that top-k selection is meant to cut.

  training:   one random clip of clip_len frames per video per step, with the video label
  evaluation: the whole video in non-overlapping windows of clip_len frames;
              video_logit = max over window logits, frame_logits from each frame's own tokens

Same width / depth / heads as TopKPatchTransformer, so differences come from the token set.
"""
import torch
import torch.nn as nn

from interfaces import CLS_DIM, N_PATCHES, VideoModel, sinusoidal_positions


class FullPatchAttention(VideoModel):
    uses_patches = True

    def __init__(self, clip_len=8, input_dim=CLS_DIM, d_model=256, nhead=4, num_layers=2,
                 dim_feedforward=512, dropout=0.2):
        super().__init__()
        self.clip_len, self.d_model = clip_len, d_model
        self.patch_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model))
        self.patch_pos = nn.Parameter(torch.zeros(N_PATCHES, d_model))   # learned position in the 16x16 grid
        nn.init.normal_(self.patch_pos, std=0.02)
        self.clip_token = nn.Parameter(torch.zeros(1, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.video_head = nn.Linear(d_model, 1)
        self.frame_head = nn.Linear(d_model, 1)

    def encode_clip(self, patch, t0):
        """patch: [L, 256, 384] frames t0..t0+L-1 -> (clip logit, [L] frame logits)."""
        L = patch.shape[0]
        h = self.patch_proj(patch) + self.patch_pos                                   # [L, 256, d]
        h = h + sinusoidal_positions(t0 + L, self.d_model, patch.device)[t0:].unsqueeze(1)
        x = torch.cat([self.clip_token, h.reshape(L * N_PATCHES, -1)], dim=0).unsqueeze(0)
        x = self.encoder(x).squeeze(0)
        frame_tokens = x[1:].reshape(L, N_PATCHES, -1).mean(dim=1)                    # [L, d]
        return self.video_head(x[0]).squeeze(-1), self.frame_head(frame_tokens).squeeze(-1)

    def forward(self, cls, patch=None):
        if patch is None:
            raise ValueError("FullPatchAttention needs patch tokens")
        T = patch.shape[0]
        if self.training:
            # one random clip; frames outside it get no score (the loss only uses video_logit)
            t0 = int(torch.randint(0, max(1, T - self.clip_len + 1), (1,)))
            clip_logit, clip_frames = self.encode_clip(patch[t0:t0 + self.clip_len], t0)
            frame_logits = torch.full((T,), -1e4, device=patch.device, dtype=clip_frames.dtype)
            frame_logits = frame_logits.index_copy(0, torch.arange(t0, t0 + clip_frames.shape[0], device=patch.device),
                                                   clip_frames)
            return {"video_logit": clip_logit, "frame_logits": frame_logits}
        logits, frames = [], []
        for t0 in range(0, T, self.clip_len):
            c, f = self.encode_clip(patch[t0:t0 + self.clip_len], t0)
            logits.append(c); frames.append(f)
        return {"video_logit": torch.stack(logits).max(), "frame_logits": torch.cat(frames)}
