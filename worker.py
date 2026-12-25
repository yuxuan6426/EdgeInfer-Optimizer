"""Isolated ORT performance and execution-provider measurements on Linux."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from sources import CPU, WORK, feed, rows

POOL = {"session.intra_op.allow_spinning": "0", "session.inter_op.allow_spinning": "0"}
BASE = dict(variant="fp32", threads=1, level=99)
MAIN_OP = ("Conv", "Gemm", "MatMul", "Attention", "QLinearConv")


def key(cfg):
    return f'{cfg["variant"]}-t{cfg["threads"]}-g{cfg["level"]}'


def model_path(kind, variant):
    suffix = "" if variant == "fp32" else "-" + variant
    return WORK / f"{kind}{suffix}.onnx"


def endpoints(cfg):
    """Only use an explicitly requested device. Check again after session creation."""
    ep = cfg.get("provider", CPU)
    if ep == CPU:
        return [CPU]
    if ep not in ort.get_available_providers():
        raise RuntimeError("requested provider unavailable: " + ep)
    if ep == "OpenVINOExecutionProvider":
        options = {"device_type": "CPU", "load_config": json.dumps({"CPU": {
            "INFERENCE_PRECISION_HINT": "f32", "NUM_STREAMS": "1",
            "INFERENCE_NUM_THREADS": str(cfg["threads"])}})}
    elif ep == "CUDAExecutionProvider":
        options = {"device_id": "0", "use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC",
                   "do_copy_in_default_stream": "1"}
    elif ep in ("MIGraphXExecutionProvider", "CANNExecutionProvider"):
        options = {"device_id": "0"}
    else:
        raise ValueError("provider has no reviewed configuration")
    return [(ep, options), CPU]


def session(kind, cfg, trace=False):
    opt = ort.SessionOptions()
    opt.inter_op_num_threads = 1
    opt.intra_op_num_threads = cfg["threads"]
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.graph_optimization_level = {1: ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                                    99: ort.GraphOptimizationLevel.ORT_ENABLE_ALL}[cfg["level"]]
    for k, v in POOL.items():
        opt.add_session_config_entry(k, v)
    if trace:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(WORK / "diagnostic")
        opt.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    requested = endpoints(cfg)
    sess = ort.InferenceSession(str(model_path(kind, cfg["variant"])), opt, providers=requested)
    sess.disable_fallback()
    names = [p if isinstance(p, str) else p[0] for p in requested]
    if sess.get_providers() != names:
        raise RuntimeError("requested providers do not match active session")
    return sess


def forward(sess, inputs):
    start = perf_counter_ns()
    out = sess.run(None, inputs)
    ns = perf_counter_ns() - start
    return ns, out[0]


def measure(kind, cfg):
    data = rows(kind)["search"]
    start = perf_counter_ns()
    sess = session(kind, cfg)
    create = perf_counter_ns() - start
    inputs = [feed(kind, sess, x) for _, x, _ in data]
    cold, _ = forward(sess, inputs[0])
    for values in inputs[:20]:
        sess.run(None, values)
    samples = [forward(sess, v)[0] for v in inputs[20:100]]
    # Whole-process high-water mark, including data preparation and ORT,
    # captured before a separate diagnostic session is created.
    # Linux wait4/getrusage high-water marks can include the pre-exec parent.
    peak = int(next(line for line in Path("/proc/self/status").read_text().splitlines()
                    if line.startswith("VmHWM:")).split()[1])
    del sess
    shapes = {}
    for inp in inputs:
        tensor = next(iter(inp.values()))
        shapes.setdefault(str(tensor.shape[-1]), inp)
    record = dict(create_ns=create, cold_ns=cold, peak_rss_kib=peak, vram_bytes=None,
                  raw_ns=samples, shapes=len(shapes))
    if cfg.get("per_shape"):
        # Fresh profile per bucket. A global event count cannot distinguish a
        # missing width from two invocations of the same width.
        record["by_width"] = {w: trace_operations(kind, cfg, [sample])
                              for w, sample in sorted(shapes.items())}
    else:
        record.update(trace_operations(kind, cfg, list(shapes.values())))
    return record


def trace_operations(kind, cfg, batches):
    diag = session(kind, cfg, trace=True)
    assigned = Counter((sub.ep_name, n.op_type)
                       for sub in diag.get_provider_graph_assignment_info() for n in sub.get_nodes())
    for sample in batches:
        diag.run(None, sample)
    profile = Path(diag.end_profiling())
    events = json.loads(profile.read_text())
    profile.unlink()
    executed = Counter((e["args"].get("provider", "unknown"), e["args"].get("op_name", "unknown"))
                       for e in events if e.get("cat") == "Node"
                       and e.get("name", "").endswith("_kernel_time"))
    def format_ops(ops):
        return {f"{ep}/{op}": count for (ep, op), count in sorted(ops.items())}
    return dict(registered=diag.get_providers(), assigned=format_ops(assigned),
                executed=format_ops(executed))


def device_status(result, provider=CPU):
    if not result or not result.get("registered") or not result.get("assigned") or not result.get("executed"):
        return "insufficient"
    if provider not in result["registered"]:
        return "keep_fp32"
    for field in ("assigned", "executed"):
        core = [s.split("/", 1)[0] for s, count in result[field].items()
                if count > 0 and any(k in s.split("/", 1)[-1] for k in MAIN_OP)]
        if not core:
            return "insufficient"
        if set(core) != {provider}:
            return "keep_fp32"
    return "pass"


if __name__ == "__main__":
    print(json.dumps(measure(sys.argv[1], json.loads(sys.argv[2])), allow_nan=False))
