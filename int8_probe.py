#!/usr/bin/env python3
"""Check CPU MatMulInteger arithmetic in memory, independently of model quality."""
import argparse
import json
from pathlib import Path
import platform
import sys

CPU = "CPUExecutionProvider"
CASES = (("int8", 127), ("int8", 63), ("uint8", 127))
EXIT = {"exact": 0, "signed_range_mismatch": 1, "inconclusive": 2}


def stress(dtype, weight):
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper, numpy_helper
    import onnxruntime as ort

    # A single exact integer product. Large adjacent products can exceed int16
    # even though the final dot product is well within int32.
    k, columns = 768, 64
    x = np.full((1, k), 255, dtype=np.uint8)
    w = np.full((k, columns), weight, dtype=dtype)
    node = helper.make_node("MatMulInteger", ["x", "w", "z_a", "z_b"], ["y"])
    graph = helper.make_graph(
        [node], "range-check",
        [helper.make_tensor_value_info("x", T.UINT8, [1, k])],
        [helper.make_tensor_value_info("y", T.INT32, [1, columns])],
        initializer=[numpy_helper.from_array(w, "w"),
                     numpy_helper.from_array(np.array(0, dtype=np.uint8), "z_a"),
                     numpy_helper.from_array(np.array(0, dtype=dtype), "z_b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(model.SerializeToString(), opts, providers=[CPU])
    sess.disable_fallback()
    if sess.get_providers() != [CPU]:
        raise RuntimeError("unexpected execution provider")
    y, = sess.run(None, {"x": x})
    truth = x.astype(np.int32) @ w.astype(np.int32)
    expected = int(k * 255 * weight)
    if not (truth == expected).all() or y.shape != truth.shape or y.dtype != np.int32:
        raise ValueError("unexpected reference or output layout")
    return dict(dtype=w.dtype.name, weight=weight, expected=expected,
                observed_min=int(y.min()), observed_max=int(y.max()),
                count=y.size, different=int((y != truth).sum()))


def probe():
    import numpy as np

    return [stress(np.dtype(dtype).type, w) for dtype, w in CASES]


def classify(rows):
    """Validate the three measured product summaries before interpreting a mismatch."""
    if not isinstance(rows, list) or len(rows) != len(CASES):
        raise ValueError("expected the signed stress case and both controls")
    bad = []
    for (dtype, w), r in zip(CASES, rows):
        if not isinstance(r, dict) or r.get("dtype") != dtype:
            raise ValueError("invalid case order")
        fields = ("weight", "count", "expected", "observed_min", "observed_max", "different")
        if set(r) != {"dtype", *fields} or any(type(r.get(k)) is not int for k in fields):
            raise ValueError("unexpected field or non-integer value")
        target, lo, hi = r["expected"], r["observed_min"], r["observed_max"]
        n, misses = r["count"], r["different"]
        if (w, 64, 768 * 255 * w) != (r["weight"], n, target):
            raise ValueError("different test dimensions or reference")
        if not (0 <= misses <= n and -(2**31) <= lo <= hi < 2**31):
            raise ValueError("invalid extrema or count")
        if (lo == hi == target) != (misses == 0):
            raise ValueError("inconsistent match count")
        if misses < n and not lo <= target <= hi:
            raise ValueError("the range excludes a reported match")
        if misses == n and target in (lo, hi):
            raise ValueError("the extrema include a reported non-match")
        if lo < target < hi and misses < 2:
            raise ValueError("both extrema differ")
        bad.append(misses > 0)
    if any(bad[1:]):
        return "inconclusive"
    return "signed_range_mismatch" if bad[0] else "exact"


def measure():
    import onnxruntime as ort

    return dict(source="live", provider=CPU, ort=ort.__version__, arch=platform.machine(),
                synthetic=probe())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="read only the three arithmetic cases from a saved JSON report")
    args = parser.parse_args(argv)
    report = {"source": "record" if args.record is not None else "live", "model_validated": False}
    try:
        if args.record is None:
            report.update(measure())
        else:
            data = json.loads(args.record.read_text(encoding="utf-8"))
            if "diagnostic" in data:
                data = data["diagnostic"]["range"]
            report["synthetic"] = data["synthetic"]
        status = classify(report["synthetic"])
    except Exception as exc:
        report.pop("synthetic", None)
        report["error"] = type(exc).__name__
        status = "inconclusive"
    report["status"] = status
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return EXIT[status]


if __name__ == "__main__":
    sys.exit(main())
