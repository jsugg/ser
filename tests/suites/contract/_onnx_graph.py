"""The medium ONNX stand-in graph and its pin; imports neither pytest nor SER.

The graph has the pinned XLS-R graph's interface, ``input_values`` ``[1, samples]`` to
``last_hidden_state`` ``[1, frames, 1024]``, with one frame per 320 samples. Every hidden
value of a frame is the mean absolute change between adjacent samples, so the heads
``_model_files.write_medium_model`` writes tell a low tone from noise. The contract
suite's ``generated_medium`` fixture and ``scripts/workflows/write_medium_onnx_stand_in.py``
(the clean ``ser[medium-onnx]`` install check) both write it. Building it needs ``onnx``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OnnxGraph:
    path: Path
    sha256: str
    size_bytes: int


def medium_graph_bytes() -> bytes:
    """The serialised stand-in graph, checked by ``onnx.checker``."""
    from onnx import TensorProto, checker, helper

    graph = helper.make_graph(
        [
            helper.make_node("Unsqueeze", ["input_values", "axis"], ["channels"]),
            helper.make_node("Conv", ["channels", "difference"], ["steps"]),
            helper.make_node("Abs", ["steps"], ["magnitude"]),
            helper.make_node(
                "AveragePool", ["magnitude"], ["pooled"], kernel_shape=[319], strides=[320]
            ),
            helper.make_node("Transpose", ["pooled"], ["frames"], perm=[0, 2, 1]),
            helper.make_node("Tile", ["frames", "width"], ["last_hidden_state"]),
        ],
        "contract-medium",
        [helper.make_tensor_value_info("input_values", TensorProto.FLOAT, [1, "samples"])],
        [
            helper.make_tensor_value_info(
                "last_hidden_state", TensorProto.FLOAT, [1, "frames", 1024]
            )
        ],
        [
            helper.make_tensor("axis", TensorProto.INT64, [1], [1]),
            helper.make_tensor("width", TensorProto.INT64, [3], [1, 1, 1024]),
            helper.make_tensor("difference", TensorProto.FLOAT, [1, 1, 2], [-1.0, 1.0]),
        ],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    checker.check_model(model)
    data: bytes = model.SerializeToString()
    assert len(data) < 4096
    return data


def write_medium_graph(path: Path) -> OnnxGraph:
    """Writes the stand-in graph to ``path`` and returns its pin."""
    data = medium_graph_bytes()
    path.write_bytes(data)
    return OnnxGraph(path, hashlib.sha256(data).hexdigest(), len(data))
