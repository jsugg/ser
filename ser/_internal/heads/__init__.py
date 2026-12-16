"""Internal classifier head helpers."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ser._internal.heads.decoupled_head_trainer import (
        DecoupledHeadTrainConfig,
        DecoupledHeadTrainResult,
        train_decoupled_res_head,
        train_dedicated_vad_trunk,
    )
    from ser._internal.heads.torch_head import build_torch_mlp_head, forward_torch_head
    from ser._internal.heads.torch_trainer import (
        TorchHeadTrainConfig,
        TorchHeadTrainResult,
        train_torch_mlp_head,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "DecoupledHeadTrainConfig": (
        "ser._internal.heads.decoupled_head_trainer",
        "DecoupledHeadTrainConfig",
    ),
    "DecoupledHeadTrainResult": (
        "ser._internal.heads.decoupled_head_trainer",
        "DecoupledHeadTrainResult",
    ),
    "TorchHeadTrainConfig": ("ser._internal.heads.torch_trainer", "TorchHeadTrainConfig"),
    "TorchHeadTrainResult": ("ser._internal.heads.torch_trainer", "TorchHeadTrainResult"),
    "build_torch_mlp_head": ("ser._internal.heads.torch_head", "build_torch_mlp_head"),
    "forward_torch_head": ("ser._internal.heads.torch_head", "forward_torch_head"),
    "train_decoupled_res_head": (
        "ser._internal.heads.decoupled_head_trainer",
        "train_decoupled_res_head",
    ),
    "train_dedicated_vad_trunk": (
        "ser._internal.heads.decoupled_head_trainer",
        "train_dedicated_vad_trunk",
    ),
    "train_torch_mlp_head": ("ser._internal.heads.torch_trainer", "train_torch_mlp_head"),
}


def __getattr__(name: str) -> object:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])


__all__ = [
    "DecoupledHeadTrainConfig",
    "DecoupledHeadTrainResult",
    "TorchHeadTrainConfig",
    "TorchHeadTrainResult",
    "build_torch_mlp_head",
    "forward_torch_head",
    "train_decoupled_res_head",
    "train_dedicated_vad_trunk",
    "train_torch_mlp_head",
]
