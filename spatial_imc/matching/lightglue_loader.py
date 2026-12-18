"""Strict offline LightGlue checkpoint loading and derived buffer migration.

Ported cleanly from the verified checkpoint & migration contracts:
- Remaps legacy `self_attn.{i}` / `cross_attn.{i}` keys to `transformers.{i}.*`
  without ever overwriting collisions.
- Migrates the single deterministic `confidence_thresholds` persistent buffer when
  absent from legacy `v0.1_arxiv` checkpoints while forbidding arbitrary missing keys.
- Enforces `weights_only=True`, finite float32 tensors, and strict `load_state_dict`.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack, contextmanager
import hashlib
from pathlib import Path
import socket
from typing import Any
from unittest.mock import patch

BUFFER = "confidence_thresholds"
CHECKPOINT_BYTES = 47632573
CHECKPOINT_URL = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth"
FIXED_CONFIG = {
    "input_dim": 128,
    "descriptor_dim": 256,
    "add_scale_ori": True,
    "n_layers": 9,
    "num_heads": 4,
    "flash": False,
    "weights": None,
}
BUFFER_HEX = "6666663fd7365d3f1153573f4f8c533f7220513f00934f3f2b944e3fc6f04d3f02884d3f"


class Rejected(ValueError):
    """Structured rejection raised whenever a strict checkpoint invariant fails."""

    def __init__(self, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.details = {"reason": reason, **details}


def deny(*args: Any, **kwargs: Any) -> None:
    raise Rejected("network access forbidden")


@contextmanager
def offline():
    """Block socket network calls while keeping the socket class intact for SSL imports."""
    with ExitStack() as stack:
        for obj, names in (
            (socket, ("create_connection", "getaddrinfo")),
            (socket.socket, ("connect", "connect_ex", "sendto")),
        ):
            for name in names:
                stack.enter_context(patch.object(obj, name, deny))
        yield


def key_summary(names: Any) -> dict[str, Any]:
    ordered = sorted(names)
    return {
        "count": len(ordered),
        "keys": ordered,
        "sha256_utf8_newline_keys": hashlib.sha256(
            ("\n".join(ordered) + "\n").encode("utf-8")
        ).hexdigest(),
    }


def tensor_bytes(tensor: Any, torch: Any) -> bytes:
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def bytes_equal(left: Any, right: Any, torch: Any) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and left.device.type == right.device.type == "cpu"
        and tensor_bytes(left, torch) == tensor_bytes(right, torch)
    )


def derived_buffer(np: Any, torch: Any, n_layers: int = 9) -> Any:
    """Compute the deterministic upstream LightGlue `confidence_thresholds` buffer."""
    if type(n_layers) is not int or n_layers < 1:
        raise Rejected("derived buffer requires positive integer n_layers")
    return torch.tensor(
        [np.clip(0.8 + 0.1 * np.exp(-4.0 * i / n_layers), 0, 1) for i in range(n_layers)],
        dtype=torch.float32,
        device="cpu",
    )


def remap_legacy_state_dict(state: dict[str, Any], n_layers: int = 9) -> dict[str, Any]:
    """Apply upstream LightGlue legacy key renaming without overwriting collisions."""
    if type(state) not in (dict, OrderedDict) or not state:
        raise Rejected("expected nonempty plain state dictionary")
    if type(n_layers) is not int or n_layers < 1:
        raise Rejected("invalid n_layers")
    result: dict[str, Any] = {}
    for key, value in state.items():
        if type(key) is not str:
            raise Rejected("state keys must be strings")
        target = key
        for i in range(n_layers):
            target = target.replace(f"self_attn.{i}", f"transformers.{i}.self_attn")
            target = target.replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn")
        if target in result:
            raise Rejected("rename collision", target=target)
        result[target] = value
    return result


def validate_tensor(name: str, value: Any, expected: Any, torch: Any) -> None:
    if type(value) is not torch.Tensor or value.layout != torch.strided or value.is_quantized:
        raise Rejected("nonplain checkpoint tensor", key=name)
    if value.device.type != "cpu":
        raise Rejected("checkpoint tensor must be CPU", key=name)
    if value.dtype != expected.dtype or value.shape != expected.shape:
        raise Rejected(
            "checkpoint shape or dtype mismatch",
            key=name,
            expected_shape=list(expected.shape),
            actual_shape=list(value.shape),
            expected_dtype=str(expected.dtype),
            actual_dtype=str(value.dtype),
        )
    if not bool(torch.isfinite(value).all()):
        raise Rejected("nonfinite checkpoint tensor", key=name)


def check_config(model: Any) -> None:
    for name, value in FIXED_CONFIG.items():
        actual = getattr(model.conf, name, object())
        if type(actual) is not type(value) or actual != value:
            raise Rejected("fixed migration config mismatch", field=name)


def strict_load(model: Any, state: dict[str, Any], torch: Any) -> dict[str, Any]:
    """Validate shapes, types, and CPU placement before strict `load_state_dict`."""
    mapped = remap_legacy_state_dict(state)
    counts = {
        "remapped_key_count": sum(a != b for a, b in zip(state, mapped)),
        "tensor_count": sum(type(v) is torch.Tensor for v in mapped.values()),
        "strict": False,
    }
    invalid = [k for k, v in mapped.items() if type(v) is not torch.Tensor]
    if invalid:
        raise Rejected("state values must be plain tensors", keys=invalid, **counts)
    expected = model.state_dict()
    missing = sorted(expected.keys() - mapped.keys())
    unexpected = sorted(mapped.keys() - expected.keys())
    wrong = {
        k: {"expected": list(expected[k].shape), "actual": list(mapped[k].shape)}
        for k in expected.keys() & mapped.keys()
        if expected[k].shape != mapped[k].shape
    }
    if missing or unexpected or wrong:
        raise Rejected(
            "state validation failed",
            missing_keys=missing,
            unexpected_keys=unexpected,
            wrong_shapes=wrong,
            **counts,
        )
    if any(v.device.type != "cpu" for v in mapped.values()):
        raise Rejected("checkpoint tensors must be CPU", **counts)
    result = model.load_state_dict(mapped, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise Rejected(
            "strict load returned incompatible keys",
            missing_keys=result.missing_keys,
            unexpected_keys=result.unexpected_keys,
            **counts,
        )
    return {**counts, "strict": True, "missing_keys": [], "unexpected_keys": []}


def validate_and_migrate(
    model: Any, state: dict[str, Any], torch: Any, np: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prevalidate state dict and inject the single derived `confidence_thresholds` buffer if missing."""
    expected = model.state_dict()
    params = list(model.named_parameters(remove_duplicate=False))
    persistent = []
    for prefix, submodule in model.named_modules(remove_duplicate=False):
        for name, value in submodule._buffers.items():
            if value is not None and name not in submodule._non_persistent_buffers_set:
                persistent.append(((prefix + "." if prefix else "") + name, value))
    names_p = {k for k, _ in params}
    names_b = {k for k, _ in persistent}
    if (
        len(names_p) != len(params)
        or len(names_b) != len(persistent)
        or names_p & names_b
        or set(expected) != names_p | names_b
    ):
        raise Rejected("model parameter/buffer partition mismatch")
    named = params + persistent
    if len({id(t) for _, t in named}) != len(named):
        raise Rejected("model parameter/buffer alias")
    if BUFFER not in names_b or BUFFER in names_p:
        raise Rejected("derived name is not an exclusive persistent buffer")
    for name, value in expected.items():
        if value.device.type != "cpu" or value.dtype != torch.float32 or value.layout != torch.strided:
            raise Rejected("expected state is not fixed CPU float32", key=name)

    n_layers = int(getattr(getattr(model, "conf", None), "n_layers", 9))
    derived = derived_buffer(np, torch, n_layers)
    if not bytes_equal(expected[BUFFER], derived, torch):
        raise Rejected("constructor derived buffer conflict")

    mapped = remap_legacy_state_dict(state, n_layers)
    unknown = sorted(set(mapped) - set(expected))
    missing = sorted(set(expected) - set(mapped))
    missing_learned = sorted(names_p - set(mapped))
    if unknown or set(missing) - {BUFFER} or missing_learned:
        raise Rejected(
            "migration only permits exact derived buffer missing",
            missing_keys=missing,
            missing_learned_keys=missing_learned,
            unexpected_keys=unknown,
        )
    for name, value in mapped.items():
        validate_tensor(name, value, expected[name], torch)
    if BUFFER in mapped and not bytes_equal(mapped[BUFFER], derived, torch):
        raise Rejected("incoming derived buffer conflict; never overwrite")

    originals = {k: tensor_bytes(v, torch) for k, v in mapped.items()}
    migrated_names: list[str] = []
    migrated = dict(mapped)
    if BUFFER not in migrated:
        migrated[BUFFER] = derived
        migrated_names.append(BUFFER)
    if set(migrated) != set(expected) or any(migrated[k] is not mapped[k] for k in mapped):
        raise Rejected("incoming tensor identity changed")
    if any(tensor_bytes(mapped[k], torch) != value for k, value in originals.items()):
        raise Rejected("incoming tensor modified")

    report = {
        "expected": key_summary(expected),
        "incoming": key_summary(mapped),
        "learned": key_summary(names_p),
        "persistent_buffers": key_summary(names_b),
        "final": key_summary(migrated),
        "missing_before": missing,
        "unexpected": [],
        "remapped_key_count": sum(a != b for a, b in zip(state, mapped)),
        "migrated_names": migrated_names,
        "derived": {
            "name": BUFFER,
            "dtype": "torch.float32",
            "device": "cpu",
            "n_layers": n_layers,
            "values": derived.tolist(),
            "bytes_hex": tensor_bytes(derived, torch).hex(),
        },
    }
    return migrated, report


def load_migrated_state_dict(
    model: Any,
    checkpoint_path: str | Path,
    torch: Any,
    np: Any | None = None,
) -> dict[str, Any]:
    """Load a local LightGlue checkpoint offline with `weights_only=True` and strict migration."""
    if np is None:
        import numpy as np
    path = Path(checkpoint_path)
    if not path.is_file():
        raise Rejected("checkpoint file not found", path=str(path))
    with offline():
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        migrated, report = validate_and_migrate(model, state, torch, np)
        result = model.load_state_dict(migrated, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise Rejected(
                "strict migrated load incompatible keys",
                missing_keys=result.missing_keys,
                unexpected_keys=result.unexpected_keys,
            )
    return report
