"""MLP architectures for the learned shock indicators (Models A and B).

Model A (classifier) and Model B (regressor) SHARE this architecture; only the loss
differs, and the loss lives in ``train.py``.  Both produce a single scalar in [0, 1]:

  * Model A: p_e -- probability that element e is troubled.  Deployed as
    alpha_e = alpha_max * p_e (docs/methods.md the shared alpha tail).
  * Model B: alpha_hat_e -- regressed blending coefficient.  Deployed as
    alpha_e = min(alpha_max, clamp(alpha_hat_e, 0, 1)).

The exported network must be readable by the dependency-free Julia forward pass in
``src/mlp.jl`` (see the FROZEN weight schema in docs/features.md), so the module is kept
to a plain ``nn.Sequential`` of ``nn.Linear`` + pointwise activations and nothing else.

FIXED hyperparameter grid (preregistration discipline -- see
docs/preregistration.md).  Do NOT search outside it:

    hidden in {(16, 16), (32, 32), (64, 64, 64)}
    act    in {tanh, relu}
    lr     in {1e-3, 3e-4}

Python 3.13 compatible.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

# --------------------------------------------------------------------------------------
# Frozen search grid (preregistration).  Declared here and in docs/preregistration.md.
# --------------------------------------------------------------------------------------
HPARAM_GRID = {
    "hidden": ((16, 16), (32, 32), (64, 64, 64)),
    "act": ("tanh", "relu"),
    "lr": (1e-3, 3e-4),
}

# Activations allowed by the frozen JSON weight schema (docs/features.md).
ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "identity": nn.Identity,
}

# Reverse map used by export.py to name a module in the JSON file.
ACTIVATION_NAMES = {
    nn.Tanh: "tanh",
    nn.ReLU: "relu",
    nn.Sigmoid: "sigmoid",
    nn.Identity: "identity",
}

N_FEATURES = 10  # frozen: docs/features.md feature vector v1
FEATURE_CONFIG_HASH = "lsc-features-v1"


def parse_hidden(spec: str | Sequence[int]) -> tuple[int, ...]:
    """Parse a CLI hidden-layer spec such as ``"32,32"`` into ``(32, 32)``."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.replace(" ", "").split(",") if p.strip()]
        hidden = tuple(int(p) for p in parts)
    else:
        hidden = tuple(int(h) for h in spec)
    if not hidden:
        raise ValueError("hidden spec must contain at least one layer width")
    if any(h <= 0 for h in hidden):
        raise ValueError(f"hidden widths must be positive, got {hidden}")
    return hidden


def check_in_grid(hidden: tuple[int, ...], act: str, lr: float) -> bool:
    """Return True iff (hidden, act, lr) is inside the preregistered grid.

    Callers warn rather than fail so that smoke tests can use tiny throwaway nets, but any
    configuration reported for the study must satisfy this.
    """
    return (
        tuple(hidden) in HPARAM_GRID["hidden"]
        and act in HPARAM_GRID["act"]
        and any(abs(lr - g) <= 1e-12 for g in HPARAM_GRID["lr"])
    )


def build_mlp(
    n_in: int = N_FEATURES,
    hidden: Sequence[int] | str = (32, 32),
    act: str = "tanh",
    head: str = "sigmoid",
) -> nn.Sequential:
    """Build the shared Model A / Model B network.

    Layout::

        Linear(n_in, h1) -> act -> Linear(h1, h2) -> act -> ... -> Linear(hL, 1) -> head

    The head is the LAST module of the returned ``nn.Sequential``.  ``train.py`` relies on
    this: ``model[:-1](x)`` yields pre-activation logits, which lets Model A use the
    numerically stable ``BCEWithLogitsLoss`` while the exported network still carries the
    sigmoid head demanded by the frozen schema.

    Parameters
    ----------
    n_in : input dimension (10 for feature spec v1).
    hidden : hidden layer widths, e.g. ``(32, 32)`` or the string ``"32,32"``.
    act : hidden activation, one of ``tanh`` / ``relu``.
    head : output activation, one of ``sigmoid`` / ``identity``.
    """
    hidden = parse_hidden(hidden)
    if act not in ACTIVATIONS:
        raise ValueError(f"unknown activation {act!r}; allowed: {sorted(ACTIVATIONS)}")
    if head not in ACTIVATIONS:
        raise ValueError(f"unknown head {head!r}; allowed: {sorted(ACTIVATIONS)}")
    if int(n_in) <= 0:
        raise ValueError("n_in must be positive")

    layers: list[nn.Module] = []
    prev = int(n_in)
    for width in hidden:
        layers.append(nn.Linear(prev, width))
        layers.append(ACTIVATIONS[act]())
        prev = width
    layers.append(nn.Linear(prev, 1))
    layers.append(ACTIVATIONS[head]())
    return nn.Sequential(*layers)


def model_config(
    n_in: int, hidden: Sequence[int], act: str, head: str, model: str
) -> dict:
    """Serialisable description of a network, stored inside the checkpoint."""
    return {
        "model": model,
        "n_in": int(n_in),
        "hidden": [int(h) for h in parse_hidden(hidden)],
        "act": act,
        "head": head,
        "feature_config_hash": FEATURE_CONFIG_HASH,
    }


def build_from_config(cfg: dict) -> nn.Sequential:
    """Rebuild a network from the config dict stored in a checkpoint."""
    return build_mlp(
        n_in=int(cfg.get("n_in", N_FEATURES)),
        hidden=cfg.get("hidden", (32, 32)),
        act=cfg.get("act", "tanh"),
        head=cfg.get("head", "sigmoid"),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def describe(model: nn.Sequential) -> str:
    """One-line human-readable summary, e.g. ``10-32-32-1 tanh/sigmoid (1441 params)``."""
    widths = [m.in_features for m in model if isinstance(m, nn.Linear)]
    outs = [m.out_features for m in model if isinstance(m, nn.Linear)]
    if not widths:
        return "empty model"
    shape = "-".join(str(w) for w in widths + [outs[-1]])
    acts = [ACTIVATION_NAMES.get(type(m)) for m in model if type(m) in ACTIVATION_NAMES]
    hidden_act = acts[0] if acts else "?"
    head_act = acts[-1] if acts else "?"
    return f"{shape} {hidden_act}/{head_act} ({count_parameters(model)} params)"


def seed_everything(seed: int) -> None:
    """Deterministic initialisation for torch + python + numpy."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


__all__ = [
    "ACTIVATIONS",
    "ACTIVATION_NAMES",
    "FEATURE_CONFIG_HASH",
    "HPARAM_GRID",
    "N_FEATURES",
    "build_from_config",
    "build_mlp",
    "check_in_grid",
    "count_parameters",
    "describe",
    "model_config",
    "parse_hidden",
    "seed_everything",
]
