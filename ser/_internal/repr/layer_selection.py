"""Configurable hidden-layer selection and averaging for transformer speech encoders."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

LAYER_POLICY_ENV = "SER_ENCODER_LAYER_POLICY"


@dataclass(frozen=True, slots=True)
class LayerSelectionPolicy:
    """Selects either the final hidden state or a mean over specific hidden-state indices."""

    mode: str = "last"
    indices: tuple[int, ...] = ()

    @property
    def needs_hidden_states(self) -> bool:
        return self.mode != "last"

    @property
    def policy_id(self) -> str:
        if self.mode == "last":
            return "last"
        if self.mode == "mean_all":
            return "mean_all"
        return "layers:" + ",".join(str(idx) for idx in self.indices)


def parse_layer_selection_policy(raw: str | None) -> LayerSelectionPolicy:
    """Parses ``SER_ENCODER_LAYER_POLICY`` or recorded ``policy_id`` values.

    Accepted forms:
    - ``""`` or ``"last"``: final transformer layer (default).
    - ``"mean_all"``: uniform average across all returned hidden states.
    - ``"12"`` or ``"-6"``: a single 0-based or negative hidden-state index.
    - ``"8,12,16,20"``, ``"layers:8,12,16,20"``, or ``"12:19"``: uniform average of the named layers.
    """
    text = (raw or "").strip().lower()
    if not text or text == "last":
        return LayerSelectionPolicy(mode="last")
    if text == "mean_all":
        return LayerSelectionPolicy(mode="mean_all")
    if text.startswith("layers:"):
        text = text.removeprefix("layers:")
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid encoder layer slice {raw!r}; expected 'start:stop'.")
        start, stop = int(parts[0]), int(parts[1])
        if stop <= start:
            raise ValueError(f"Invalid encoder layer slice {raw!r}; stop must exceed start.")
        return LayerSelectionPolicy(mode="indices", indices=tuple(range(start, stop)))
    indices = tuple(int(token.strip()) for token in text.split(",") if token.strip())
    if not indices:
        raise ValueError(f"Invalid encoder layer policy {raw!r}.")
    return LayerSelectionPolicy(mode="indices", indices=indices)


def resolve_layer_selection_policy(env_var: str = LAYER_POLICY_ENV) -> LayerSelectionPolicy:
    """Resolves the active encoder layer selection policy from the environment."""
    return parse_layer_selection_policy(os.getenv(env_var, ""))


def extract_selected_hidden_state(
    *,
    outputs: object,
    policy: LayerSelectionPolicy,
    normalize: Callable[[object], NDArray[np.float32]],
) -> NDArray[np.float32]:
    """Extracts and averages the selected hidden-state layers into ``(frames, hidden)``."""
    if not policy.needs_hidden_states:
        last_hidden = getattr(outputs, "last_hidden_state", None)
        if last_hidden is None:
            raise RuntimeError("Encoder outputs did not provide 'last_hidden_state'.")
        return normalize(last_hidden)
    hidden_states = getattr(outputs, "hidden_states", None)
    if not isinstance(hidden_states, Sequence) or not hidden_states:
        raise RuntimeError(
            f"Encoder layer policy {policy.policy_id!r} requires model outputs.hidden_states, "
            "but none were returned."
        )
    if policy.mode == "mean_all":
        selected = [normalize(layer) for layer in hidden_states]
    else:
        total = len(hidden_states)
        selected = []
        for idx in policy.indices:
            if idx < -total or idx >= total:
                raise ValueError(
                    f"Encoder layer index {idx} out of range for {total} hidden states."
                )
            selected.append(normalize(hidden_states[idx]))
    if len(selected) == 1:
        return selected[0]
    stacked = np.stack(selected, axis=0)
    return np.ascontiguousarray(stacked.mean(axis=0), dtype=np.float32)


def with_hidden_states_kwarg(
    inputs: Mapping[str, object],
    policy: LayerSelectionPolicy,
) -> dict[str, object]:
    """Returns model kwargs with ``output_hidden_states=True`` when required by ``policy``."""
    kwargs = dict(inputs)
    if policy.needs_hidden_states:
        kwargs["output_hidden_states"] = True
    return kwargs


__all__ = [
    "LAYER_POLICY_ENV",
    "LayerSelectionPolicy",
    "extract_selected_hidden_state",
    "parse_layer_selection_policy",
    "resolve_layer_selection_policy",
    "with_hidden_states_kwarg",
]
