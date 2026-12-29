from pathlib import Path

import numpy as np
from onnx import TensorProto, helper
from wake_training.evaluate import scores


def test_the_runtime_scores_each_overlapping_window_in_frame_order(tmp_path: Path) -> None:
    # [LAW:behavior-not-structure] Use the real runtime with a numerical model whose answer exposes a reordered frame.
    positions = TensorProto(
        name="positions", data_type=TensorProto.FLOAT, dims=[6, 1], float_data=[1, 10, 100, 1000, 10000, 100000]
    )
    graph = helper.make_graph(
        [
            helper.make_node("Flatten", ["frames"], ["sequence"], axis=1),
            helper.make_node("MatMul", ["sequence", "positions"], ["heard"]),
        ],
        "frame_order",
        [helper.make_tensor_value_info("frames", TensorProto.FLOAT, [1, 3, 2])],
        [helper.make_tensor_value_info("heard", TensorProto.FLOAT, [1, 1])],
        [positions],
    )
    model = tmp_path / "frame_order.onnx"
    network = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    _ = model.write_bytes(network.SerializeToString())

    features = np.arange(1, 9, dtype=np.float32).reshape(4, 2)
    assert scores(model, features) == [654321, 876543]
