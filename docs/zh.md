# EdgeInfer-Optimizer 的 CPU 试验

给定一个分类模型，什么时候值得从 FP32 切到 INT8？项目把同一组候选交给三种方法排序，再用配对复测、真实标签和算子执行记录检查推荐结论。

[运行记录](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/workflows/cpu.yml) · [版本记录](../CHANGELOG.md) · [逐次提交与算力](compute.md) · [实验约定](protocol.md) · [数据与许可](../THIRD_PARTY.md) · [48 个预设样例](decisions.csv)

## 同一台 CPU 上切换执行后端

在 EPYC 9V45 上，ORT CPU 和 OpenVINO CPU 各测了 12 种图像与文本配置。文本任务中，ORT CPU 双线程 INT8 相对原始单线程 FP32 将 P95 降低 76.39%，留出集答对 395/437。OpenVINO CPU 的双线程改写图将 P95 降低 51.84%，答对 397/437。图像任务保留原始 FP32。两种后端均在 CPU 上执行。

[同机实验约定](providers.md) · [离线报告](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/providers/openvino-01/report.html?raw=1) · [候选与淘汰原因](../results/providers/openvino-01/decisions.csv) · [独立复核](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51733300377)

## 新发现 · 相同的量化文件在 ARM 上触发回退

[Neoverse-N2](../results/cpu-51727569530) 上的双线程 INT8 文本候选将 P95 降低 85.29%，最终留出集却只答对 392 / 437 条，原模型答对 397 条。准确率下降约 1.14 个百分点，按事先约定保留原始 FP32。[Xeon 6975P-C](../results/cpu-51727569593) 上的相同 INT8 文件答对 395 条，通过精度门槛。选择部署配置时需要在目标设备复测。[实测对照与报告](portability.md)

[第二组对照](portability.md#replication-on-two-new-workers)在新的 Neoverse-N2 和 EPYC 9V74 上分别复现了 392 和 395 条。两台机器的文本 INT8 延迟均有明显改善，按同一条精度标准，只有 EPYC 采用了这份量化图。复测沿用同一批样本，不能把样本量相加。

## 初版的两次独立验收

两台运行器均报告 AMD EPYC 9V74，可用 4 个逻辑核心。两次都保留原始 MNIST-12，文本分类则选用双线程动态 INT8。下表以单线程 FP32、全部图优化为基线，列出各次运行中三轮配对 P95 改善率的中位数。负值代表变慢。

| 复测方案 | 第一次 | 第二次 | 留出集正确数 | 结论 |
| --- | ---: | ---: | ---: | --- |
| MNIST-12 改写后 FP32，单线程 | −1.07% | −0.41% | 4,953 / 5,001 | 保留原图 |
| DistilBERT 动态 INT8，单线程 | 67.59% | 67.74% | 395 / 437 | 同线程对照 |
| DistilBERT 动态 INT8，双线程 | **78.54%** | **80.19%** | 395 / 437 | 本次选择 |

原始文本模型在留出集上答对 397 条。量化后少答对 2 条，准确率下降 0.458 个百分点。双线程一行同时改变了量化方式与线程数。第二次验收中，双线程候选三轮 P95 分别为 11.11、12.35、11.13 毫秒，对应的单线程原版为 56.15、56.11、56.19 毫秒。

图像模型体现了保留基线的价值。静态 INT8 模型从 26,143 字节缩至 19,931 字节，第二次验收同线程短测 P95 却从 0.0371 增至 0.0758 毫秒，未进入前三。相同短测记录的平均值优先选择改写图，P95 优先选择原图。配对复测显示改写的收益无法稳定复现。

**延迟结论比精度结论稳定。** 对每次运行的配对记录分别做 1 万次重采样，双线程文本候选全部满足三轮改善且中位数至少 5% 的门槛。两轮复用了相同的 437 条留出样本。量化后 4 条由对变错，2 条由错变对。按样本配对重采样，准确率下降的中间 95% 范围为 −0.686 至 +1.602 个百分点，其中 8,528 次满足 1 个百分点门槛。对精度有硬性要求时，应另取贴近实际业务的数据检验冻结配置。[方法与限制](sensitivity.md) · [两批结果](../evidence/cpu/sensitivity.jsonl)

| 证据 | 报告与数据 |
| --- | --- |
| 第一次 · [运行 51718178283](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51718178283) | [HTML](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/cpu-51718178283/report.html?raw=1) · [CSV](../results/cpu-51718178283/decisions.csv) · [JSON](../results/cpu-51718178283/summary.json) · [逐次记录](../results/cpu-51718178283) |
| 第二次 · [运行 51719683471](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51719683471) | [HTML](https://github.com/yuxuan6426/EdgeInfer-Optimizer/blob/main/results/cpu-51719683471/report.html?raw=1) · [CSV](../results/cpu-51719683471/decisions.csv) · [JSON](../results/cpu-51719683471/summary.json) · [逐次记录](../results/cpu-51719683471) |

HTML 可单独保存后离线阅读。CSV 给出每次验收的 24 个候选，JSON 保留准确率、两侧绝对延迟和最终配置。[新运行器已复核两组报告](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720854562)。48 个预设样例中 32 项可判定且全部正确，16 项证据不足，20 项高风险案例零误放。现阶段沿用 Olive 和 ONNX Runtime，仓库提供可复现的实验与判断依据。

## 直接复用本次配置

- 只想查验报告时，运行 **Actions → Replay published evidence**，无需模型和数据。
- [重建测试](https://github.com/yuxuan6426/EdgeInfer-Optimizer/actions/runs/51720912277)已通过。想重建推荐图时，运行 **Actions → Restore CPU choices**。也可在干净的参考远端环境安装下方依赖后执行 `python examples/restore`。脚本读取[公开配置](../examples/cpu.json)，核对模型摘要及逐样本判断是否正确，再与两次运行的留出记录逐一比对。模型留在远端的 `work/image.onnx` 和 `work/text-int8.onnx`。
- 需要重新选择线程或量化方式时，使用下方完整验收流程。换设备后请重测。

## 如何复现

在已有的免费远端 Linux CPU 环境运行。使用 GitHub 时，在**公开的**仓库副本中进入 **Actions → CPU acceptance → Run workflow**，选择标准托管运行器。工作流仅需仓库读取权限，禁用持久缓存，不上传模型或计费构建产物。单次作业最多 40 分钟，提前完成时自动释放实例。

同一份配方也可在远端临时 Python 3.11.18 环境中复现。按照[英文说明](../README.md)安装 CPU 依赖，使用 `bash run.sh` 执行全流程。来源锁定在 [sources.py](../sources.py)，数据和模型首次使用时从上游获取，摘要不一致时停止。原始输入及生成模型只保存在远端工作目录。

## 如何读结果

- 以一个请求为单位，从输入张量就绪开始，计至输出同步返回。预处理、会话建立、首次推理与预热分开记录。吞吐量为串行服务速率。峰值内存包含进程本身、加载器和输入。
- 图像采用 MNIST-12，静态 INT8 使用训练集的 128 张图校准。文本使用 DistilBERT SST-2 和 GLUE 验证集，按固定长度分桶，动态 INT8 不使用校准集。两项任务均在选定配置后才检查留出集。文本留出集是本试验内部划分，无法代表官方隐藏测试集。
- 首轮对每个任务生成 12 组配置。每组先测真实精度，准确率下降超过 1 个百分点即淘汰。记录 Olive 在一条真实输入上的平均值，再用相同的 80 次请求比较均值和 P95。两种均值的输入范围不同。
- 以单线程、全部图优化的原始 FP32 为基线。对短测 P95 靠前的三个替代方案独立复测。先测两次相同配置的差异，再均衡交换原版与候选的先后顺序。每组每轮预热 20 次、采样至少 200 次，三轮均改善且改善率中位数至少 5% 才通过性能门槛。
- 分位数定义改变结论、基线自身波动足以解释收益或换序使收益逆转时，使用新会话追加三轮，每轮 400 次。保留原轮次。仍然无法确定时保留原模型。候选还要通过独立留出集，失败后不再挑选其他候选。
- `t1` 和 `t2` 表示算子内线程数。`g1` 和 `g99` 表示 ORT 基本优化和全部优化。解释量化收益时，请优先比较相同线程数、相同优化级别的两行。

## 复核与适用范围

在远端对已保存的结果目录执行 `python review.py out`，仅靠 Python 标准库从逐次记录重算分位数、控制组波动、准入条件和最终选择。每条记录都能追溯到源代码、模型版本、数据划分和 CPU。第三方样例只检查复算流程。48 个样例用构造数据检验判断规则，其中模拟的设备回退不代表真实 GPU 测试。

工作流通过代表测试已按约定完成。保留 FP32 是有效结果。托管 CPU 数据只说明这些环境下的观察，手机、嵌入式设备和各类加速器需要各自在目标设备上验证。
