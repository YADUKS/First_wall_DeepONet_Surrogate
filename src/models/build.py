"""Configurable DeepONet construction and exact checkpoint reconstruction."""
from .deeponet import DeepONet
from src.activation_spec import ACTIVATIONS

def apply_variant(cfg):
    if cfg.operator != "deeponet" or cfg.variant not in ("baseline", "custom"):
        raise ValueError("This study supports DeepONet baseline/custom only.")
    if cfg.deeponet_activation not in ACTIVATIONS:
        raise ValueError("Activation must be tanh, gelu, silu or relu.")
    for widths in (cfg.branch_hidden, cfg.trunk_hidden):
        if not widths or any(int(w) != w or w < 1 for w in widths):
            raise ValueError("Hidden widths must be positive integers.")

def build_model(cfg, ny, nx):
    operating_inputs = 1 if cfg.reference_flux else 2
    return DeepONet(ny * nx + operating_inputs, cfg.branch_hidden, cfg.trunk_hidden,
                   cfg.latent_dim, cfg.deeponet_activation)

def model_from_checkpoint(checkpoint):
    if checkpoint["model_kind"] != "deeponet":
        raise ValueError("Not a DeepONet checkpoint.")
    return DeepONet(**checkpoint["architecture"])

def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
