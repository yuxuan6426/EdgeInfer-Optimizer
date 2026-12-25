"""Validate per-shape ORT evidence. The OpenVINO exception is CPU-only."""
import re

CPU = "CPUExecutionProvider"
OV = "OpenVINOExecutionProvider"
CUDA = "CUDAExecutionProvider"
KNOWN = (CPU, OV, CUDA, "MIGraphXExecutionProvider", "CANNExecutionProvider")
AUX = {"Shape", "Size", "Unsqueeze", "Squeeze", "Slice", "Concat", "Cast", "Reshape",
       "Gather", "ConstantOfShape", "Expand", "MemcpyFromHost", "MemcpyToHost"}
DENSE = ("Conv", "MatMul", "Gemm", "Attention")
MAIN = {
    "image": {"Conv", "FusedConv", "NhwcConv", "QLinearConv", "ConvInteger",
              "NhwcFusedConv", "NhwcFusedConvTranspose"},
    "text": {"MatMul", "MatMulInteger", "DynamicQuantizeMatMul", "MatMulIntegerToFloat",
             "FusedMatMul", "QLinearMatMul", "Attention", "QAttention", "MultiHeadAttention"},
}


def explain_trace(trace, target, task, *, original_order=False):
    if not isinstance(trace, dict):
        return "insufficient", "trace"
    registered = trace.get("registered", [])
    if target not in KNOWN or not registered:
        return "insufficient", "registration"
    if registered != ([CPU] if target == CPU else [target, CPU]):
        return "keep_fp32", "provider-order"
    groups = []
    unreviewed = None
    for field in ("assigned", "executed"):
        counts = trace.get(field)
        if not isinstance(counts, dict) or not counts:
            return "insufficient", field
        nodes = []
        for key, n in counts.items():
            if not isinstance(key, str) or key.count("/") != 1 or type(n) is not int or n <= 0:
                return "insufficient", "malformed-" + field
            owner, op = key.split("/")
            if owner not in registered or op in ("", "unknown"):
                return "insufficient", "unknown-" + field
            if owner != target:
                if any(t in op for t in DENSE):
                    return "keep_fp32", "main-fallback-" + field
                if op not in AUX:
                    # Inspect all operators before deciding. An unsupported auxiliary
                    # operation must not hide an explicit dense fallback later on.
                    reason = "unreviewed-fallback-" + field
                    if original_order:
                        return "insufficient", reason
                    unreviewed = unreviewed or reason
            nodes.append((owner, op, n))
        groups.append(nodes)

    if unreviewed:
        return "insufficient", unreviewed

    def core(nodes):
        return any(ep == target and op in MAIN[task] for ep, op, _ in nodes)

    assigned, executed = groups
    if task not in ("image", "text") or not core(assigned):
        return "insufficient", "no-main-assignment"
    if core(executed):
        return "pass", "named-operators"
    # The observed CPU OpenVINO trace consists of exactly one EP event
    # for the whole invocation. Require complete assignment to that EP,
    # including all dense nodes. Never generalize this to a GPU provider.
    if (target == OV and all(ep == OV for ep, _, _ in assigned) and len(executed) == 1
            and executed[0][0] == OV and executed[0][2] == 1
            and re.fullmatch(r"OpenVINO-EP-subgraph_[0-9]+", executed[0][1])):
        return "pass", "single-openvino-cpu-subgraph"
    return "insufficient", "no-main-execution"


def covered(timing, target, task, widths, *, original_order=False):
    shapes = timing.get("by_width", {})
    if not isinstance(shapes, dict) or not widths or set(shapes) != set(map(str, widths)):
        return "insufficient", {"reason": "shape-coverage"}
    decisions = {k: explain_trace(t, target, task, original_order=original_order) for k, t in shapes.items()}
    for bad in ("keep_fp32", "insufficient"):
        if any(v[0] == bad for v in decisions.values()):
            return bad, decisions
    return "pass", decisions
