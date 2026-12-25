# Sources and redistribution boundaries

The repository contains original integration code, selected derived measurements and links. Dependency packages, upstream test inputs, model weights, tokenized features, image files, calibration data and raw corpus text are omitted. The project license does not grant rights to those materials.

## Model and data provenance

| Input | Upstream terms and handling |
| --- | --- |
| [ONNX Model Zoo MNIST-12](https://huggingface.co/onnxmodelzoo/mnist-12) | Card marked Apache-2.0. Use [the prescribed input range and layout](https://huggingface.co/onnxmodelzoo/mnist-12#preprocessing). |
| [MNIST archive used by Keras](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) | Yann LeCun, Corinna Cortes and Christopher J. C. Burges. Follow the dataset's [CC BY-SA 3.0 terms as referenced by Keras](https://creativecommons.org/licenses/by-sa/3.0/). The archive stays with the worker. |
| [DistilBERT fine-tuned on SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) | Model card marked Apache-2.0. Download only ONNX, vocabulary and label configuration from the same revision. Sentiment predictions can exhibit bias. |
| [GLUE SST-2 validation split](https://huggingface.co/datasets/nyu-mll/glue/tree/main/sst2) | The GLUE card lists “other”. Respect the upstream [Stanford Sentiment Treebank](https://nlp.stanford.edu/sentiment/) and original review terms. Used for research evaluation only. No dataset redistribution license is assumed. See [Socher et al., EMNLP 2013](https://aclanthology.org/D13-1170/) and [Wang et al., ICLR 2019](https://openreview.net/forum?id=rJ4km2R5t7). |

[Source pins and digests](sources.py) are part of the experiment. Review upstream terms for any new use.

## Runtime and existing examples

- [ONNX Runtime 1.24.4](https://github.com/microsoft/onnxruntime/tree/v1.24.4) and [Olive 0.13.0](https://github.com/microsoft/Olive/tree/v0.13.0) are MIT-licensed. Imports include ORT's [sigmoid example](https://onnxruntime.ai/docs/api/python/auto_examples/plot_load_and_predict.html), [benchmark helper](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/python/tools/transformers/benchmark_helper.py), [quantization API](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) and Olive's [tuning pass](https://github.com/microsoft/Olive/blob/v0.13.0/olive/passes/onnx/session_params_tuning.py).
- [ONNX](https://github.com/onnx/onnx), [Transformers](https://github.com/huggingface/transformers), [Tokenizers](https://github.com/huggingface/tokenizers) and [Apache Arrow](https://github.com/apache/arrow) provide models, tooling or data interfaces under Apache-2.0. [NumPy](https://github.com/numpy/numpy) and [PyTorch](https://github.com/pytorch/pytorch) use BSD-style licenses. See the [resolved reference environment](requirements-cpu.lock) for dependencies. Each upstream distribution contains its own notices.
- The [public batch timings](https://github.com/johnquevedo/cpu-gpu-inference-tuning/blob/71d7c3fafe424ca12ab68cbcffd0eff83ab4d793/benchmarks/final-evidence.json) and [synthetic precision matrix](https://github.com/JafarBanar/mini-ai-deploy-pipeline/blob/d41db345240af25d5eac5d8fd4259dc9b10c0a9e/artifacts/precision_matrix.json) come from MIT-licensed projects by johnquevedo and JafarBanar. The test retrieves immutable JSON as data only and publishes computed summaries.
- The paired design draws on [Het-Benchmark](https://github.com/wangjingyi34/Het-Benchmark/blob/main/experiments/20261025/code/interventions/paired_confirmation.py). Its measurements are not included in the CPU results. Output consistency checks draw on the [NNSmith comparison approach](https://github.com/ise-uiuc/nnsmith/blob/main/nnsmith/difftest.py). These are methodological references.

## Optional provider runs

- The [OpenVINO provider](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html) and [CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) are obtained from distinct ORT packages on separate runs. The OpenVINO run targets the host CPU. The [CUDA environment](environments/cuda12.lock) fetches NVIDIA runtime wheels under their own terms. No driver or library binary is redistributed here.
- The [isolated T4 entry](tools/colab-env) uses [uv](https://pypi.org/project/uv/0.10.0/) and its [managed Python distribution](https://docs.astral.sh/uv/guides/install-python/). The [notebook](examples/colab-t4.ipynb) calls Colab's [runtime release function](https://github.com/googlecolab/colabtools/blob/main/google/colab/runtime.py). Provider terms and usage limits apply.
