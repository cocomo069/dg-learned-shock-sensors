"""PyTorch checkpoint -> JSON weight file, in the FROZEN schema of docs/features.md.

Schema (frozen; ``src/mlp.jl`` reads exactly this and refuses a mismatched hash)::

    {
      "feature_config_hash": "lsc-features-v1",
      "n_features": 10,
      "layers": [
        {"W": [[...], ...], "b": [...], "act": "tanh"},
        {"W": [[...], ...], "b": [...], "act": "sigmoid"}
      ]
    }

``W`` is row-major with shape (out, in): ``y = act(W x + b)``.
Allowed ``act``: ``tanh``, ``relu``, ``sigmoid``, ``identity``.

Weights are written at full precision (Python ``repr`` of a float64, which round-trips
exactly), and key order is fixed -- top level ``feature_config_hash``, ``n_features``,
``layers``; per layer ``W``, ``b``, ``act`` -- so two exports of the same checkpoint are
byte-identical.

CLI::

    python training/export.py --ckpt training/runs/foo/best.pt --out training/runs/foo/weights.json

Python 3.13 compatible.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import torch
import torch.nn as nn

try:  # allow both `python training/export.py` and `from training import export`
    from models import (
        ACTIVATION_NAMES,
        FEATURE_CONFIG_HASH,
        build_from_config,
    )
except ImportError:  # pragma: no cover - package-style import
    from .models import (  # type: ignore
        ACTIVATION_NAMES,
        FEATURE_CONFIG_HASH,
        build_from_config,
    )

ALLOWED_ACTS = ("tanh", "relu", "sigmoid", "identity")


def model_to_dict(
    model: nn.Sequential,
    feature_config_hash: str = FEATURE_CONFIG_HASH,
) -> dict[str, Any]:
    """Convert an ``nn.Sequential`` of Linear + pointwise activations to the frozen schema.

    Every ``nn.Linear`` becomes one layer object; the activation that immediately follows it
    supplies ``act``.  A Linear with no following activation is exported as ``identity``.
    """
    layers: list[dict[str, Any]] = []
    modules = list(model)
    n_in = None

    i = 0
    while i < len(modules):
        mod = modules[i]
        if isinstance(mod, nn.Linear):
            if n_in is None:
                n_in = int(mod.in_features)
            W = mod.weight.detach().to(torch.float64).cpu().numpy()  # (out, in) row-major
            if mod.bias is None:
                b = [0.0] * int(mod.out_features)
            else:
                b = [float(v) for v in mod.bias.detach().to(torch.float64).cpu().numpy()]

            act = "identity"
            if i + 1 < len(modules):
                nxt = modules[i + 1]
                name = ACTIVATION_NAMES.get(type(nxt))
                if name is not None:
                    act = name
                    i += 1  # consume the activation
                elif not isinstance(nxt, nn.Linear):
                    raise TypeError(
                        f"unsupported module {type(nxt).__name__} in position {i + 1}; the "
                        f"JSON schema only supports Linear + {ALLOWED_ACTS}"
                    )
            if act not in ALLOWED_ACTS:
                raise ValueError(f"activation {act!r} is not in the frozen schema")

            layers.append(
                {
                    "W": [[float(v) for v in row] for row in W],
                    "b": b,
                    "act": act,
                }
            )
        elif type(mod) in ACTIVATION_NAMES:
            raise TypeError(
                f"activation {type(mod).__name__} at position {i} does not follow a Linear "
                f"layer; the JSON schema pairs each activation with the preceding Linear"
            )
        else:
            raise TypeError(
                f"unsupported module {type(mod).__name__} at position {i}; the JSON schema "
                f"only supports nn.Linear plus {ALLOWED_ACTS}"
            )
        i += 1

    if not layers:
        raise ValueError("model contains no Linear layers")

    # Fixed key order (deterministic output).
    return {
        "feature_config_hash": str(feature_config_hash),
        "n_features": int(n_in),
        "layers": layers,
    }


def dump_json(obj: dict[str, Any], path: str | os.PathLike, indent: int = 2) -> str:
    """Write the weight dict deterministically (insertion key order, LF newlines)."""
    path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    text = json.dumps(obj, indent=indent, sort_keys=False, ensure_ascii=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.write("\n")
    return path


def export_model(
    model: nn.Sequential,
    out_path: str | os.PathLike,
    feature_config_hash: str = FEATURE_CONFIG_HASH,
) -> str:
    return dump_json(model_to_dict(model, feature_config_hash), out_path)


def load_checkpoint(ckpt_path: str | os.PathLike) -> tuple[nn.Sequential, dict]:
    """Rebuild the network stored in ``best.pt`` (config + state_dict)."""
    ckpt = torch.load(os.fspath(ckpt_path), map_location="cpu", weights_only=False)
    if "config" not in ckpt or "state_dict" not in ckpt:
        raise KeyError(
            f"{ckpt_path} is not a LearnedShockCapturing checkpoint "
            f"(expected keys 'config' and 'state_dict', got {sorted(ckpt)})"
        )
    model = build_from_config(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def export_checkpoint(
    ckpt_path: str | os.PathLike,
    out_path: str | os.PathLike | None = None,
    feature_config_hash: str | None = None,
) -> str:
    """Load a checkpoint and write the JSON weight file next to it (or at ``out_path``)."""
    model, ckpt = load_checkpoint(ckpt_path)
    if out_path is None:
        base = os.path.splitext(os.fspath(ckpt_path))[0]
        out_path = base + "_weights.json"
    fch = feature_config_hash or ckpt.get("config", {}).get(
        "feature_config_hash", FEATURE_CONFIG_HASH
    )
    return export_model(model, out_path, feature_config_hash=fch)


# --------------------------------------------------------------------------------------
# Reference forward pass -- used by round-trip verification and by parity_test.py
# --------------------------------------------------------------------------------------
def forward_json(weights: dict[str, Any], x) -> "Any":
    """Evaluate the JSON network on ``x`` (shape (n_in,) or (batch, n_in)) in numpy float64.

    Mirrors what ``src/mlp.jl`` must do; used to verify the export round-trips and to
    generate/cross-check parity vectors.
    """
    import numpy as np

    xa = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n_in = int(weights.get("n_features", xa.shape[1]))
    if xa.shape[1] != n_in:
        raise ValueError(f"input has {xa.shape[1]} features, network expects {n_in}")
    h = xa
    for layer in weights["layers"]:
        W = np.asarray(layer["W"], dtype=np.float64)
        b = np.asarray(layer["b"], dtype=np.float64)
        h = h @ W.T + b
        act = layer["act"]
        if act == "tanh":
            h = np.tanh(h)
        elif act == "relu":
            h = np.maximum(h, 0.0)
        elif act == "sigmoid":
            h = 1.0 / (1.0 + np.exp(-h))
        elif act == "identity":
            pass
        else:
            raise ValueError(f"unknown activation {act!r}")
    return h


def verify_roundtrip(model: nn.Sequential, weights: dict[str, Any], n: int = 32) -> float:
    """Max |torch(float64) - json/numpy(float64)| over ``n`` random inputs."""
    import numpy as np

    n_in = int(weights["n_features"])
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, n_in))
    ref = forward_json(weights, x)
    m64 = model.to(torch.float64)
    with torch.no_grad():
        got = m64(torch.from_numpy(x)).cpu().numpy()
    model.to(torch.float32)
    return float(np.max(np.abs(ref - got)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export a torch checkpoint to the frozen JSON weight schema."
    )
    ap.add_argument("--ckpt", required=True, help="path to best.pt")
    ap.add_argument("--out", default=None, help="output .json path")
    ap.add_argument(
        "--feature-config-hash",
        default=None,
        help=f"override the embedded hash (default: from checkpoint, else {FEATURE_CONFIG_HASH})",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="reload the JSON and compare a numpy float64 forward pass against torch",
    )
    args = ap.parse_args(argv)

    path = export_checkpoint(args.ckpt, args.out, args.feature_config_hash)
    print(f"wrote {path}")

    if args.verify:
        model, _ = load_checkpoint(args.ckpt)
        with open(path, "r", encoding="utf-8") as fh:
            weights = json.load(fh)
        err = verify_roundtrip(model, weights)
        print(f"round-trip max |torch - json| = {err:.3e}")
        if err > 1e-12:
            print("WARNING: round-trip error is larger than expected for float64")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
