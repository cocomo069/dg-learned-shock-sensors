"""Generate cross-language parity vectors for the Julia MLP forward pass.

Writes ``test/data/mlp_test_vectors.json``::

    {
      "weights": {"feature_config_hash": "lsc-features-v1", "n_features": 10,
                  "layers": [{"W": [[...]], "b": [...], "act": "tanh"},
                             {"W": [[...]], "b": [...], "act": "sigmoid"}]},
      "inputs":  [[10 floats] x 5],
      "outputs": [5 floats],
      "reference_backend": "torch-float64" | "numpy-float64",
      "note": "..."
    }

``test/test_mlp_parity.jl`` (Julia side) loads the SAME file, runs
``src/mlp.jl`` on ``inputs``, and asserts ``|julia - outputs| < 1e-6`` elementwise.
the weight-file contract requires parity in both directions at 1e-6.

Design note: the weights and inputs are drawn from a SEEDED NUMPY generator, not from
torch's initialiser.  That makes the artefact byte-stable regardless of torch version, and
lets the numpy fallback below produce the identical network when torch is unavailable.
Only the reference OUTPUTS come from torch (in float64, on CPU) when torch is present, and
the script cross-checks them against an independent numpy float64 evaluation.

Usage::

    python training/parity_test.py                 # write test/data/mlp_test_vectors.json
    python training/parity_test.py --check         # verify an existing file, write nothing

Python 3.13 compatible.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from export import dump_json, forward_json  # noqa: E402

FEATURE_CONFIG_HASH = "lsc-features-v1"
N_FEATURES = 10
N_HIDDEN = 7          # tiny fixed net: Linear(10,7) tanh -> Linear(7,1) sigmoid == 2 layers
N_INPUTS = 5
PARITY_SEED = 20260824
TOLERANCE = 1e-6

DEFAULT_OUT = os.path.normpath(os.path.join(_HERE, "..", "test", "data", "mlp_test_vectors.json"))


def build_fixed_weights(seed: int = PARITY_SEED) -> dict:
    """Deterministic 2-layer network in the FROZEN JSON schema (docs/features.md)."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, 0.7, size=(N_HIDDEN, N_FEATURES))
    b1 = rng.normal(0.0, 0.3, size=(N_HIDDEN,))
    W2 = rng.normal(0.0, 0.7, size=(1, N_HIDDEN))
    b2 = rng.normal(0.0, 0.3, size=(1,))
    return {
        "feature_config_hash": FEATURE_CONFIG_HASH,
        "n_features": N_FEATURES,
        "layers": [
            {
                "W": [[float(v) for v in row] for row in W1],
                "b": [float(v) for v in b1],
                "act": "tanh",
            },
            {
                "W": [[float(v) for v in row] for row in W2],
                "b": [float(v) for v in b2],
                "act": "sigmoid",
            },
        ],
    }


def build_fixed_inputs(seed: int = PARITY_SEED) -> np.ndarray:
    """Five 10-dimensional probe vectors, spanning benign and saturating inputs."""
    rng = np.random.default_rng(seed + 1)
    x = rng.normal(0.0, 1.0, size=(N_INPUTS, N_FEATURES))
    # Push two rows into the saturating regime so tanh/sigmoid edge behaviour is compared too.
    x[1] *= 4.0
    x[3] *= -3.0
    # One row exercises the exact feature-v1 f10 encoding for degree 7.
    x[4, 9] = 1.0
    return x


def torch_reference(weights: dict, inputs: np.ndarray):
    """Evaluate the network with torch in float64 on CPU.  Returns None if torch is absent."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return None

    layers: list[nn.Module] = []
    acts = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid, "identity": nn.Identity}
    for layer in weights["layers"]:
        W = np.asarray(layer["W"], dtype=np.float64)
        b = np.asarray(layer["b"], dtype=np.float64)
        lin = nn.Linear(W.shape[1], W.shape[0], dtype=torch.float64)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(W))
            lin.bias.copy_(torch.from_numpy(b))
        layers.append(lin)
        layers.append(acts[layer["act"]]())
    model = nn.Sequential(*layers).double().eval()
    with torch.no_grad():
        out = model(torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float64)))
    return out.numpy().ravel().astype(np.float64), torch.__version__


def generate(out_path: str = DEFAULT_OUT, seed: int = PARITY_SEED) -> dict:
    weights = build_fixed_weights(seed)
    inputs = build_fixed_inputs(seed)

    numpy_out = np.asarray(forward_json(weights, inputs), dtype=np.float64).ravel()

    ref = torch_reference(weights, inputs)
    if ref is None:
        backend = "numpy-float64"
        outputs = numpy_out
        note = (
            "Reference outputs computed with numpy float64 (torch was not importable when "
            "this file was generated). The network and inputs are seeded, so re-running with "
            "torch reproduces the same file to float64 round-off."
        )
        print("torch not available -- falling back to numpy float64 reference")
    else:
        outputs, torch_version = ref
        backend = "torch-float64"
        note = (
            f"Reference outputs computed with torch {torch_version} in float64 on CPU; "
            f"cross-checked against an independent numpy float64 forward pass "
            f"(max |diff| = {float(np.max(np.abs(outputs - numpy_out))):.3e})."
        )
        delta = float(np.max(np.abs(outputs - numpy_out)))
        print(f"torch vs numpy (both float64): max |diff| = {delta:.3e}")
        if delta > 1e-12:
            raise RuntimeError(
                f"torch and numpy float64 references disagree by {delta:.3e}; refusing to "
                f"write parity vectors"
            )

    payload = {
        "schema": "lsc-mlp-parity-v1",
        "feature_config_hash": FEATURE_CONFIG_HASH,
        "tolerance": TOLERANCE,
        "seed": int(seed),
        "reference_backend": backend,
        "note": note,
        "weights": weights,
        "inputs": [[float(v) for v in row] for row in inputs],
        "outputs": [float(v) for v in outputs],
    }
    dump_json(payload, out_path)
    print(f"wrote {out_path}")
    print(f"  network: 10-{N_HIDDEN}-1 tanh/sigmoid, {N_INPUTS} probe inputs")
    print("  outputs: " + ", ".join(f"{v:.12f}" for v in outputs))
    return payload


def check(path: str = DEFAULT_OUT) -> int:
    """Recompute from the stored weights/inputs and compare against the stored outputs."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    for key in ("weights", "inputs", "outputs"):
        if key not in payload:
            print(f"FAIL: {path} is missing required key {key!r}")
            return 1
    w = payload["weights"]
    if w.get("feature_config_hash") != FEATURE_CONFIG_HASH:
        print(f"FAIL: feature_config_hash is {w.get('feature_config_hash')!r}")
        return 1
    if int(w.get("n_features", -1)) != N_FEATURES:
        print(f"FAIL: n_features is {w.get('n_features')!r}")
        return 1

    inputs = np.asarray(payload["inputs"], dtype=np.float64)
    stored = np.asarray(payload["outputs"], dtype=np.float64)
    got = np.asarray(forward_json(w, inputs), dtype=np.float64).ravel()
    delta = float(np.max(np.abs(got - stored)))
    print(f"numpy recomputation vs stored outputs: max |diff| = {delta:.3e}")

    ref = torch_reference(w, inputs)
    if ref is not None:
        t_delta = float(np.max(np.abs(ref[0] - stored)))
        print(f"torch  recomputation vs stored outputs: max |diff| = {t_delta:.3e}")
        delta = max(delta, t_delta)

    # Also regenerate the network from the seed and confirm the file is reproducible.
    regen_w = build_fixed_weights(int(payload.get("seed", PARITY_SEED)))
    regen_x = build_fixed_inputs(int(payload.get("seed", PARITY_SEED)))
    w_delta = max(
        float(np.max(np.abs(np.asarray(a["W"]) - np.asarray(b["W"]))))
        for a, b in zip(regen_w["layers"], w["layers"])
    )
    x_delta = float(np.max(np.abs(regen_x - inputs)))
    print(f"regenerated-from-seed: weights max |diff| = {w_delta:.3e}, inputs = {x_delta:.3e}")

    ok = delta < TOLERANCE and w_delta == 0.0 and x_delta == 0.0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate/verify Julia<->PyTorch MLP parity vectors (tolerance 1e-6)."
    )
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=PARITY_SEED)
    ap.add_argument(
        "--check",
        action="store_true",
        help="verify an existing vectors file instead of regenerating it",
    )
    args = ap.parse_args(argv)

    if args.check:
        return check(args.out)
    generate(args.out, args.seed)
    return check(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
