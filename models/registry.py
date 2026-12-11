"""Model names for --model, so checkpoints can be rebuilt from (name, kwargs). Add new models here."""
from models.model_choices import ABMIL, frame_level_transformer, two_layers
from models.patch_scorer import TopKPatchTransformer
from models.full_attention import FullPatchAttention

MODELS = {
    # M1 (cls tokens only)
    "mean": lambda **kw: two_layers(pooling="mean", **kw),
    "max": lambda **kw: two_layers(pooling="max", **kw),
    "abmil": lambda **kw: ABMIL(**kw),
    "frame_transformer": lambda **kw: frame_level_transformer(**kw),
    # M2 and its patch-selection baselines (accept k=...)
    "m2": lambda **kw: TopKPatchTransformer(selector="learned", **kw),
    "random_k": lambda **kw: TopKPatchTransformer(selector="random", **kw),
    "norm_k": lambda **kw: TopKPatchTransformer(selector="norm", **kw),
    # M2 accuracy reference: every patch of short clips
    "full_attention": lambda **kw: FullPatchAttention(**kw),
}


def build_model(name, **kwargs):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)
