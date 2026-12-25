"""Olive's standard mean-latency measurement on one fixed real input."""
from olive.data.template import raw_data_config_template
from olive.evaluator.metric import LatencySubType, Metric, MetricType
from olive.model import ONNXModelHandler
from olive.passes.olive_pass import create_pass_from_dict
from olive.passes.onnx.session_params_tuning import OrtSessionParamsTuning

from sources import WORK

from worker import POOL


def olive_reference(kind, path, inputs, cfg, provider):
    root = WORK / ("olive-" + kind)
    for name, array in inputs.items():
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        array.tofile(directory / "sample.bin")
    raw = raw_data_config_template(
        str(root.resolve()), list(inputs), [list(a.shape) for a in inputs.values()],
        input_types=[str(a.dtype) for a in inputs.values()],
        input_dirs=list(inputs), input_suffix=".bin",
    )
    tuner = create_pass_from_dict(
        OrtSessionParamsTuning, {"data_config": raw, "providers_list": provider},
        disable_search=True,
    )
    metric = Metric(name="latency", type=MetricType.LATENCY,
                    sub_types=[{"name": LatencySubType.AVG}], data_config=raw)
    settings = {
        "execution_provider": [provider], "provider_options": [{}],
        "session_options": dict(execution_mode=0, graph_optimization_level=cfg["level"],
                                intra_op_num_threads=cfg["threads"], inter_op_num_threads=1,
                                extra_session_config=POOL),
    }
    record = tuner.evaluate(ONNXModelHandler(model_path=str(path)), tuner.config, metric,
                            test_params=settings, io_bind=False)
    return float(record["latency_ms"])
