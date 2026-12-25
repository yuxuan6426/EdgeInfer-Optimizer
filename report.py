"""Build a portable report and per-candidate CSV from verified records (stdlib only)."""
import csv
import hashlib
import html
import json
from pathlib import Path
from statistics import median
import sys

from review import compare, pct, read, verify


STYLE = """
:root{--ink:#142326;--muted:#445659;--green:#006253;--line:#d7e3df;--pale:#eef6f3}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#fff;font:16px/1.58 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:36px 4vw 70px}
header{border-top:5px solid var(--green);border-bottom:1px solid var(--line);padding:20px 0 26px}
small,.note{color:var(--muted);font-size:14px}
h1,h2,h3,p{margin:0 0 .65em}
h1{font-size:clamp(28px,4vw,44px);line-height:1.24;margin-top:.4em;letter-spacing:-.03em}
h2{font-size:26px;line-height:1.3;margin-top:1.45em}
h3{font-size:18px;margin-top:1.2em}
p{max-width:80ch}
.eyebrow{font-weight:650;color:var(--green);letter-spacing:.09em;font-size:14px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.call{padding:18px 0 10px;border-bottom:1px solid var(--line)}
.big{font-size:24px;font-weight:650;letter-spacing:-.02em}
table{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}
th,td{padding:9px 11px;text-align:right;border-bottom:1px solid var(--line)}
th{background:var(--pale);font-weight:600}
th:first-child,td:first-child{text-align:left}
td:first-child,code{font:14px/1.5 ui-monospace,Consolas,monospace}
tr.chosen{font-weight:650;color:var(--green)}
.scroll{overflow-x:auto;margin:.4em 0 1em}
.bar{display:inline-block;width:90px;text-align:left;vertical-align:middle;margin-right:10px}
.bar b{display:block;height:7px;background:#608f87}
.chosen .bar b{background:var(--green)}
a{color:var(--green)}
details{margin:14px 0}
summary{cursor:pointer;font-weight:600}
footer{margin-top:32px;border-top:1px solid var(--line);padding-top:16px}
@media(max-width:700px){.cols{grid-template-columns:1fr;gap:4px}main{padding:18px 5vw 36px}.bar{width:42px}}
@media print{@page{size:A4 landscape;margin:10mm}main{max-width:none;padding:0}table{font-size:12px}th,td{padding:4px 8px}.scroll{overflow:visible}tr,.call{break-inside:avoid}h2,h3{break-after:avoid}section{break-before:page}details{display:none}}
"""
TASKS = {"image": "MNIST-12 · 图像分类", "text": "DistilBERT SST-2 · 文本分类"}
REASONS = {"p95": "收益未达标", "stable-p95": "性能通过", "control-drift": "对照漂移",
           "order-reversal": "换序翻转", "percentile-conflict": "分位数冲突"}


def esc(value):
    return html.escape(str(value))


def table(headers, rows):
    title = "".join(f'<th scope="col">{esc(h)}</th>' for h in headers)
    body = ""
    for chosen, cells in rows:
        cls = ' class="chosen"' if chosen else ""
        body += f"<tr{cls}>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>"
    return f'<div class="scroll"><table><thead><tr>{title}</tr></thead><tbody>{body}</tbody></table></div>'


def write_summary(folder):
    env = read(folder, "environment")
    summary = {"environment": env, "tasks": {}}
    csv_rows = []
    for task in TASKS:
        s, g, hold, trial = [read(folder, task + "-" + suffix) for suffix in
                             ("screen", "graphs", "holdout", "selection")]
        baseline, winner = s["baseline"], hold["winner"]
        final = hold["checked"]
        tested = trial["tested"]
        decision = dict(winner=winner, frozen=trial["frozen"], baseline=baseline,
                        search_top=[s[x][0] for x in ("by_native_mean", "by_same_trace_mean", "by_p95")],
                        holdout_count=final[baseline]["n"],
                        accuracy_pct={k: 100 * v["correct"] / v["n"] for k, v in final.items()},
                        models={k: v["bytes"] for k, v in g.items()}, confirmations={})
        for k, attempts in tested.items():
            last = attempts[-1]
            data = last["rounds"]
            decision["confirmations"][k] = {
                "gain_pct": [100 * a for a in last["gains"]],
                "median_pct": 100 * median(last["gains"]), "n": last["count"],
                "baseline_p95_ms": [pct(r["a"]) / 1e6 for r in data],
                "candidate_p95_ms": [pct(r["b"]) / 1e6 for r in data],
                "decision": last["decision"], "reason": last["reason"]}
        for name, row in s["candidates"].items():
            t = row.get("timing", {})
            v = row["config"]["variant"]
            conf = decision["confirmations"].get(name, {})
            csv_rows.append(dict(
                task=task, config=name, selected=int(name == winner), eligible=row["status"],
                model_bytes=g[v]["bytes"], search_top1_pct=100 * row["accuracy"],
                holdout_top1_pct=decision["accuracy_pct"].get(name),
                olive_one_input_ms=row.get("native_mean_ms"),
                matched_mean_ms=row.get("olive", {}).get("mean_ms"),
                screen_p95_ms=row["p95_ns"] / 1e6 if t else None,
                process_peak_kib=t.get("peak_rss_kib"), serial_qps=row.get("ort", {}).get("QPS"),
                setup_ms=t["create_ns"] / 1e6 if t else None, first_ms=t["cold_ns"] / 1e6 if t else None,
                paired_median_gain_pct=conf.get("median_pct"), paired_reason=conf.get("reason")))
        summary["tasks"][task] = decision
    with (folder / "decisions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary, csv_rows

def section(task, result, rows, trial):
    chosen = result["winner"]
    h = f'<section><h2>{esc(TASKS[task])}</h2>'
    first, mean, tail = result["search_top"]
    h += (f'<p>Olive 单输入均值首选 <code>{esc(first)}</code>。同一批 80 次请求的均值首选 '
          f'<code>{esc(mean)}</code>，P95 首选 <code>{esc(tail)}</code>。</p>')
    h += '<h3>配对复测 · 每列为同一轮基线与候选的 P95</h3>'
    pairs = []
    for k, tests in trial["tested"].items():
        for t in tests:
            cells = [esc(k), t["count"]]
            for r in t["rounds"]:
                cells.append(f'{pct(r["a"]) / 1e6:.4f} → {pct(r["b"]) / 1e6:.4f}')
            cells += [f'{median(t["gains"]):+.2%}', esc(REASONS.get(t["reason"], t["reason"]))]
            pairs.append((k == chosen and t == tests[-1], cells))
    h += table(["配置", "每组次数", "第 1 轮 / ms", "第 2 轮 / ms", "第 3 轮 / ms",
                "改善中位数", "性能判断"], pairs)
    aa = []
    for n, data in trial["controls"].items():
        values = compare(data, int(n))[0]
        aa.append(f'{esc(n)} 次对照的三轮波动为 ' + "、".join(f'{x:+.2%}' for x in values))
    h += '<p class="note">A/A 使用相同的原模型配置。' + "。".join(aa) + "。</p>"
    h += f'<h3>留出集 · {result["holdout_count"]:,} 个标签</h3>'
    baseline = result["accuracy_pct"][result["baseline"]]
    hold = [(k == chosen, [esc(k), f'{score:.3f}%', f'{score - baseline:+.3f}',
                           "采用" if k == chosen else "对照"])
            for k, score in result["accuracy_pct"].items()]
    h += table(["配置", "Top-1", "较原版变化 / 百分点", "最终选择"], hold)
    h += '<h3>全部候选 · 单请求短测</h3>'
    def rank(row):
        return row["screen_p95_ms"] if row["screen_p95_ms"] is not None else float("inf")
    peak = max(rank(r) for r in rows if r["screen_p95_ms"] is not None)
    body = []
    for r in sorted(rows, key=rank):
        ms = r["screen_p95_ms"]
        cells = [esc(r["config"]), f'{r["search_top1_pct"]:.3f}%']
        if ms is None:
            cells += ["精度未通过", "—", "—", "—", "—"]
        else:
            bar = f'<span class="bar"><b style="width:{100 * ms / peak:.1f}%"></b></span>'
            cells += [bar + f'{ms:.5f}', f'{r["matched_mean_ms"]:.5f}', esc(r["serial_qps"]),
                      f'{r["process_peak_kib"] / 1024:.1f}', f'{r["first_ms"]:.3f}']
        cells.append(f'{r["model_bytes"] / 1048576:.3f}')
        body.append((r["config"] == chosen, cells))
    h += table(["配置", "搜索 Top-1", "P95 / ms", "均值 / ms", "请求/秒", "峰值 MiB",
                "首次 ms", "模型 MiB"], body)
    return h + ('<p class="note">条形仅在同一任务内比较。峰值为独立进程 VmHWM，含加载器、运行库和输入。'
                '首次推理不含会话建立时间。精度与计时采用不同阶段。</p></section>')


def render(folder):
    verify(folder)
    summary, rows = write_summary(folder)
    e = summary["environment"]
    h = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>EdgeInfer · CPU 复测报告</title><style>{STYLE}</style>
<main><header><div class="eyebrow">EDGEINFER　 /　 CPU　·　{esc(e["arch"])}</div>
<h1>哪些模型值得替换？</h1>
<p>{esc(e["cpu"])} · {e["affinity_count"]} 个可用逻辑核心 · Python {esc(e["python"])}
· ONNX Runtime {esc(e["dependencies"]["onnxruntime"])}</p>
<small>运行 {esc(e["run"])}　·　提交 {esc(e["revision"][:12])}　·　批量 1　·　并发 1</small>
</header><div class="cols">"""
    for task, r in summary["tasks"].items():
        winner = r["winner"]
        score = r["accuracy_pct"][winner]
        if winner == r["baseline"]:
            label = "保留原始 FP32"
            explanation = "候选未通过全部条件"
        else:
            label = esc(winner)
            explanation = f'三轮 P95 改善中位数 {r["confirmations"][winner]["median_pct"]:.2f}%'
        h += (f'<div class="call"><div class="eyebrow">{esc(TASKS[task])}</div>'
              f'<div class="big">{label}</div><p>{explanation} · 留出集准确率 {score:.2f}%</p></div>')
        print("DECISION", task, winner, explanation, "Top1", round(score, 3))
    h += """</div><h2>如何解读</h2>
<p>先按真实标签过滤，再对短测排名靠前的三个替代配置做配对复测。三轮 P95 均需改善，改善率中位数至少 5%，
留出集 Top-1 下降不超过 1 个百分点。分位数冲突、环境漂移或顺序干扰可触发一次扩样复测。</p>
<p>t1 与 t2 分别使用一个和两个算子内线程，g1 与 g99 分别使用基本优化和全部优化。
计时从张量就绪到同步返回，预热与跟踪分开。对比量化效果时，请先核对线程数与图优化级别。</p>"""
    for task, result in summary["tasks"].items():
        h += section(task, result, [r for r in rows if r["task"] == task], read(folder, task + "-selection"))
    h += """<footer><p>结果仅适用于本次托管 CPU。实际执行已经过图分配及独立节点跟踪检查。
48 个构造样例用于回归测试，无法证明加速器性能。完整记录中保留了输入摘要、逐次纳秒耗时、执行后端与独立复算结果。</p>
<small>EDGEINFER　 /　 CPU PREVIEW　·　离线报告</small></footer></main></html>"""
    (folder / "report.html").write_text(h, encoding="utf-8")
    names = sorted([*folder.glob("*.json"), folder / "decisions.csv", folder / "report.html"])
    (folder / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in names))


if __name__ == "__main__":
    render(Path(sys.argv[1] if len(sys.argv) > 1 else "out"))
