"""Run the bundled ONNX Runtime sigmoid example on a hosted CPU."""
import json
import platform
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.datasets import get_example


def main():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    ep = "CPUExecutionProvider"
    session = ort.InferenceSession(get_example("sigmoid.onnx"), options, providers=[ep])
    tensor = session.get_inputs()[0]
    x = np.linspace(-3, 3, 60, dtype=np.float32).reshape(tensor.shape)
    y, = session.run(None, {tensor.name: x})
    np.testing.assert_allclose(y, 1 / (1 + np.exp(-x)), rtol=1e-5, atol=1e-6)
    if session.get_providers() != [ep]:
        raise RuntimeError("unexpected provider")
    report = dict(task="sigmoid", python=platform.python_version(),
                  arch=platform.machine(), ort=ort.__version__, numpy=np.__version__,
                  provider=ep, shape=list(y.shape), checked=int(y.size), ok=True)
    record = json.dumps(report, sort_keys=True)
    Path("smoke.json").write_text(record + "\n", encoding="utf-8")
    print(record)


if __name__ == "__main__":
    main()
