"""Generate independently sourced FP32 rewrites and INT8 candidates with ORT and Olive."""
from collections import Counter
import gc
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)

from sources import CPU, OUT, WORK, digest, feed, rows

# The reference and rewrite must agree on logits, not just their argmax.
TOLERANCE = {"image": {"atol": 1e-5, "rtol": 1e-4},
             "text": {"atol": 1e-4, "rtol": 1e-4}}


def path_for(kind, variant):
    suffix = "" if variant == "fp32" else "-" + variant
    return WORK / f"{kind}{suffix}.onnx"


def inspect_graph(path):
    onnx.checker.check_model(str(path))
    graph = onnx.load(str(path), load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
        raise ValueError("single-file graphs required for this recipe")
    ops = Counter(n.op_type for n in graph.graph.node)
    return dict(bytes=path.stat().st_size, sha256=digest(path), nodes=sum(ops.values()),
                ops=dict(sorted(ops.items())),
                opsets={i.domain or "ai.onnx": i.version for i in graph.opset_import})


def rewrite(original, target, before):
    # Prefer portable basic optimizations. Extended fusions may require ORT kernels.
    for level in ("ORT_ENABLE_BASIC", "ORT_ENABLE_EXTENDED"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
        options.optimized_model_filepath = str(target)
        ort.InferenceSession(str(original), options, providers=[CPU])
        after = inspect_graph(target)
        if before["ops"] != after["ops"]:
            return {**after, "method": level}
    raise ValueError("no effective graph change observed")


class Calibration(CalibrationDataReader):
    def __init__(self, original):
        session = ort.InferenceSession(str(original), providers=[CPU])
        self.data = [feed("image", session, x) for _, x, _ in rows("image")["cal"]]
        self.rewind()

    def get_next(self):
        return next(self.items, None)

    def rewind(self):
        self.items = iter(self.data)


def quantize_image(original, target, exclude=None):
    quantize_static(
        str(original), str(target), Calibration(original),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8, per_channel=False,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=exclude or [],
    )


def quantize_text(original, target, exclude=None):
    from olive.model import ONNXModelHandler
    from olive.passes.olive_pass import create_pass_from_dict
    from olive.passes.onnx.quantization import OnnxDynamicQuantization

    recipe = create_pass_from_dict(
        OnnxDynamicQuantization,
        {"op_types_to_quantize": ["MatMul"], "per_channel": True,
         "nodes_to_exclude": exclude or [], "quant_preprocess": False},
        disable_search=True,
    )
    model = recipe.run(ONNXModelHandler(model_path=str(original)), str(target))
    if Path(model.model_path).resolve() != target.resolve():
        raise RuntimeError("unexpected Olive destination")


def build(kind):
    original, transformed, quant = [path_for(kind, v) for v in ("fp32", "rewrite", "int8")]
    before = inspect_graph(original)
    print("BUILD", kind, "fp32", before["nodes"], before["ops"], flush=True)
    changed = rewrite(original, transformed, before)
    print("BUILD", kind, "rewrite", changed["method"], changed["nodes"], flush=True)
    gc.collect()
    if kind == "image":
        quantize_image(original, quant)
        method, expected = "ORT static QDQ MinMax", "QuantizeLinear"
    else:
        quantize_text(original, quant)
        method, expected = "Olive dynamic per-channel MatMul", "MatMulInteger"
    q = inspect_graph(quant)
    if not q["ops"].get(expected):
        raise ValueError("no quantized operator")
    print("BUILD", kind, "int8", q["nodes"], q["ops"], flush=True)
    result = {"fp32": before, "rewrite": changed, "int8": {**q, "method": method}}
    (OUT / f"{kind}-graphs.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    return result


def check_outputs(kind):
    samples = rows(kind)["search"][:128]
    for variant in ("fp32", "rewrite", "int8"):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
        sess = ort.InferenceSession(str(path_for(kind, variant)), so, providers=[CPU])
        assigned = Counter((s.ep_name, n.op_type) for s in sess.get_provider_graph_assignment_info()
                           for n in s.get_nodes())
        assert assigned and all(ep == CPU for ep, op in assigned)
        outputs = np.vstack([sess.run(None, feed(kind, sess, x))[0] for _, x, _ in samples])
        assert outputs.shape == (len(samples), 10 if kind == "image" else 2)
        assert np.isfinite(outputs).all()
        if variant == "fp32":
            ref = outputs
        if variant == "rewrite":
            np.testing.assert_allclose(outputs, ref, **TOLERANCE[kind])
        print("PROBE", kind, variant, int((outputs.argmax(1) == [y for _, _, y in samples]).sum()),
              "of", len(samples), "max_abs", float(np.abs(outputs - ref).max()),
              "ops", sum(assigned.values()), flush=True)
        del sess


if __name__ == "__main__":
    import sys
    build(sys.argv[1])
    check_outputs(sys.argv[1])
