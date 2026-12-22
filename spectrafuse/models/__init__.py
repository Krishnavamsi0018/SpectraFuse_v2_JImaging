from .baselines import BASELINES, build_baseline
from .spectrafuse import SpectraFuse, SpectraFuseConfig, build_spectrafuse
from .spectrafuse_v2 import SpectraFuseV2, build_spectrafuse_v2

SF_KEYS = {"use_dct", "use_srm", "use_radial", "learnable_bands", "fusion", "heads", "embed_dim", "proj_dim", "dropout"}
V2_KEYS = {"head", "heads", "expert"}


def model_kwargs(cfg: dict) -> dict:
    """Model constructor arguments stored in a run config."""
    keys = {"spectrafuse": SF_KEYS, "spectrafuse_v2": V2_KEYS}.get(cfg["model"], set())
    return {k: v for k, v in cfg.items() if k in keys}


def build_model(name: str, pretrained: bool = True, **kwargs):
    """`spectrafuse` (with optional ablation kwargs), `spectrafuse_v2` or any key of BASELINES."""
    if name.lower() == "spectrafuse":
        return build_spectrafuse(pretrained=pretrained, **kwargs)
    if name.lower() == "spectrafuse_v2":
        return build_spectrafuse_v2(pretrained=True, **kwargs)  # CLIP weights always come from the public release
    return build_baseline(name, pretrained=pretrained)


def load_checkpoint(path: str, device="cpu"):
    """Build the model stored in a checkpoint. Returns (model, cfg)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg["model"], pretrained=False, **model_kwargs(cfg))
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    frozen = getattr(model, "frozen_prefixes", ())
    missing = [k for k in missing if not k.startswith(frozen)]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return model.to(device), cfg


__all__ = ["SpectraFuse", "SpectraFuseConfig", "SpectraFuseV2", "build_spectrafuse", "build_spectrafuse_v2",
           "build_baseline", "build_model", "model_kwargs", "load_checkpoint", "BASELINES"]
