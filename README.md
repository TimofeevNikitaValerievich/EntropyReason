# EntropyReason

Uncertainty-Aware Adaptive Reasoning in Large Language Models.

## Overview

EntropyReason is a research-oriented machine learning project
investigating the relationship between token-level uncertainty
and the correctness of LLM reasoning.

The primary objective is to develop an adaptive inference strategy
that allocates computational resources based on the estimated
probability of reasoning failure.

## Research Questions

- Can token-level uncertainty predict reasoning errors?
- Are entropy dynamics more informative than aggregate entropy?
- How early can reasoning failures be detected?
- Can uncertainty-aware inference reduce computational costs
  without significantly affecting accuracy?

## Methodology

- Open-weight large language models
- Token-level probability distributions
- Token-level uncertainty metrics:
  - Shannon entropy
  - Normalized entropy
  - Negative log-likelihood (NLL)
  - Maximum token probability
  - Top-two probability margin
- Statistical analysis of reasoning trajectories
- Machine learning-based error prediction
- Adaptive test-time computation

## Dataset

The initial experiments use
[GSM8K](https://github.com/openai/grade-school-math),
a benchmark of multi-step mathematical word problems.

The initial experimental subset contains:

| Split | Problems |
| --- | ---: |
| Train | 200 |
| Validation | 50 |
| Test | 100 |

The training and validation subsets are sampled from the
original GSM8K training split. The test subset is sampled
from the original test split.

A fixed random seed is used for reproducibility.
Reference solutions are not included in LLM prompts.

### Dataset Preparation

Download `train.jsonl` and `test.jsonl` from the official
GSM8K repository and place them in `data/raw/gsm8k/`.

Run:

```bash
python src/math_dataset.py
```

The processed experimental splits are saved to
`data/processed/`.

## Technology Stack

- Python 3.12
- PyTorch
- CUDA
- Hugging Face Transformers
- Matplotlib
- pytest

## Getting Started

### Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

For Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

### Installation

Install PyTorch with CUDA 12.8 support:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

### Model Setup

Download the model files from the official
[Qwen3-0.6B repository](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main).

Place them in the following directory:

```text
models/
└── Qwen3-0.6B/
    ├── config.json
    ├── generation_config.json
    ├── merges.txt
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── vocab.json
```

The model is loaded locally without requiring an internet
connection during inference.

### Run the Inference Demo

```bash
python src/inference.py
```

The inference pipeline:

1. Loads the pretrained language model.
2. Generates a reasoning trajectory.
3. Extracts raw token-level logits.
4. Computes Shannon entropy for each generation step.
5. Visualizes the entropy trajectory.

The resulting plot is saved to:

```text
artifacts/entropy_trajectory.png
```

Token-level uncertainty metrics are exported to
`artifacts/token_metrics.csv` for further statistical analysis.

### Running Tests

```bash
python -m pytest -v
```

Unit tests validate uncertainty metrics against analytically
known probability distributions and verify computational
consistency across different chunk sizes.

## Project Structure

## Project Structure

```text
EntropyReason/
├── models/
├── src/
│   ├── inference.py
│   ├── math_dataset.py
│   └── uncertainty.py
├── tests/
│   │── test_uncertainty.py
│   └── test_math_dataset.py
├── artifacts/
├── data/
│   ├── processed/
│   │   │── test.jsonl
│   │   │── train.jsonl
│   │   └── validation.jsonl
│   └── raw/
│        └── gsm8k/
│            ├── test.jsonl
│            └── train.jsonl
├── .gitignore
├── requirements.txt
└── README.md
```

Model weights and generated artifacts are excluded from
version control.

## Current Progress

- [x] Project initialization
- [x] Local LLM inference
- [x] Raw logits extraction
- [x] Token-level Shannon entropy
- [x] Entropy trajectory visualization
- [x] Extended uncertainty metrics
- [x] Token-level metrics export
- [x] Unit tests for uncertainty metrics
- [x] Mathematical reasoning datasets
- [x] Reproducible dataset splitting
- [ ] Automated answer evaluation
- [ ] Reasoning trajectory collection
- [ ] Exploratory data analysis
- [ ] Reasoning failure prediction
- [ ] Adaptive inference strategy
- [ ] Experimental evaluation
- [ ] Statistical hypothesis testing

## Related Work

- [Detecting hallucinations in large language models using semantic entropy](https://doi.org/10.1038/s41586-024-07421-0)
- [Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning](https://arxiv.org/abs/2408.03314)
- [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)

## Project Status

Under active development. Research hypotheses have not yet
been experimentally validated.