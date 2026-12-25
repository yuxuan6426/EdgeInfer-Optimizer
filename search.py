"""Use Olive's exhaustive sampler and its own latency definition."""
from olive.evaluator.metric import LatencySubType
from olive.evaluator.olive_evaluator import OliveEvaluator
from olive.search.samplers.sequential_sampler import SequentialSampler
from olive.search.search_parameter import Categorical
from olive.search.search_space import SearchSpace


def configurations(variants, threads=(1, 2), levels=(1, 99)):
    space = SearchSpace([("variant", Categorical(list(variants))),
                         ("threads", Categorical(list(threads))),
                         ("level", Categorical(list(levels)))])
    if len(space) > 12:
        raise ValueError("exceeds per-model, per-provider budget")
    sampler = SequentialSampler(space, {"max_samples": 12})
    while (point := sampler.suggest()) is not None:
        yield {k: v[1] for k, v in point.values.items()}


def olive_metrics(times_ns):
    result = OliveEvaluator.latency_helper([t / 1e9 for t in times_ns])
    return {"mean_ms": float(result[LatencySubType.AVG]),
            "p95_ms": float(result[LatencySubType.P95])}


if __name__ == "__main__":
    grid = list(configurations(["fp32", "rewrite", "int8"]))
    print("OLIVE", len(grid), grid[0], grid[-1])
    assert len(grid) == len(set(str(sorted(g.items())) for g in grid)) == 12
    assert olive_metrics([9000000] * 190 + [15000000] * 10)["p95_ms"] == 9.3
