# Third-party notices and data licenses

This file is attribution, not legal advice. Review the upstream terms before commercial use.

## DABstep

- Project: [Adyen/Hugging Face DABstep](https://huggingface.co/spaces/adyen/DABstep)
- Dataset: [adyen/DABstep](https://huggingface.co/datasets/adyen/DABstep)
- Paper: [DABstep: Data Agent Benchmark for Multi-step Reasoning](https://arxiv.org/abs/2506.23719)
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Attribution: DABstep © 2025 Alexander David Egg, Martin Iglesias Goyanes, Andreu Mora,
  Friso H. Kingma, Thomas Wolf, and Leandro Von Werra.

The DABstep context and public task files included here are redistributed under CC BY 4.0. The
10 local extension answers are MLVisor calculations over the licensed source data and are marked
as local, not upstream ground truth.

## InfiAgent-DABench / DAEval

- Project: [InfiAgent/InfiAgent](https://github.com/InfiAgent/InfiAgent)
- Paper: [InfiAgent-DABench: Evaluating Agents on Data Analysis Tasks](https://arxiv.org/abs/2401.05507)
- Upstream code license: Apache License 2.0
- Upstream data license: CC BY-NC 4.0, as declared by the upstream project

The Apache 2.0 code license is reproduced at `licenses/INFIAGENT-CODE-APACHE-2.0.txt`. The
questions, labels and CSV data are not redistributed by this package because the upstream data
license is noncommercial. `scripts/prepare_infiagent_data.py` requires an explicit license
acknowledgement and copies data only from a separately obtained official source.

## OpenML-CC18

- Documentation: [OpenML benchmarking suites](https://docs.openml.org/benchmark/)
- Paper: [OpenML Benchmarking Suites](https://arxiv.org/abs/1708.03731)
- Suite: OpenML-CC18, suite ID 99

OpenML datasets are downloaded on demand. Individual datasets can carry individual licenses;
inspect the metadata returned by OpenML before redistribution. No OpenML dataset is bundled.

## Baseline software

FLAML, AutoGluon, OpenML-Python, scikit-learn, NumPy, pandas, SciPy and the provider SDKs remain
subject to their respective upstream licenses. This package does not change those licenses.

## Provider names and trademarks

OpenAI, Anthropic, Gemini, Qwen, DeepSeek, Kimi, FLAML and AutoGluon names are used only to
identify tested systems or adapters. No affiliation or endorsement is implied.
