# EntropyReason

**Uncertainty-Aware Adaptive Reasoning in Large Language Models**

## 1. Research Motivation

Large language models can produce convincing but incorrect
reasoning while exhibiting high token-level confidence.

EntropyReason investigates whether uncertainty signals observed
during autoregressive generation can predict reasoning failures
and improve the allocation of inference-time computational
resources.

The primary objective is to investigate the relationship between
token-level uncertainty, answer correctness, and computational cost.

## 2. Research Hypotheses

- **H1:** Token-level uncertainty metrics contain information
  about the probability of reasoning failure.
- **H2:** Temporal characteristics of uncertainty trajectories
  provide additional predictive information beyond their
  aggregate statistics.
- **H3:** Uncertainty-aware adaptive inference can improve
  the accuracy–computation trade-off compared with
  fixed-budget generation strategies.

These hypotheses are subject to experimental validation.

## 3. Mathematical Framework

### Autoregressive Generation

At generation step $t$, a language model estimates the conditional
probability distribution of the next token:

$$
p_{t,i} =
P(X_t=i \mid x_1,\ldots,x_{t-1})
$$

The probability distribution is obtained from the model logits
using the softmax transformation:

$$
p_{t,i} =
\frac{\exp(z_{t,i})}
{\sum_{j=1}^{V}\exp(z_{t,j})}
$$

where $V$ is the dimensionality of the model's output space.

### Shannon Entropy

Token-level uncertainty is measured using Shannon entropy:

$$
H_t = -\sum_{i=1}^{V}p_{t,i}\ln p_{t,i}
$$

A generation of length $T$ produces an entropy trajectory:

$$
\mathbf{H}=(H_1,H_2,\ldots,H_T)
$$

Entropy measures uncertainty over possible next tokens,
rather than the probability of semantic or mathematical error.

### Additional Uncertainty Metrics

Normalized entropy:

$$
\widetilde{H}_t=\frac{H_t}{\ln V}
$$

Negative log-likelihood of the generated token $k_t$:

$$
S_t=-\ln p_{t,k_t}
$$

Maximum token probability:

$$
P_t^{\max}=\max_i p_{t,i}
$$

Top-two probability margin:

$$
M_t=p_{t,(1)}-p_{t,(2)}
$$

All metrics are computed from raw model logits before
temperature scaling and sampling transformations.

Normalized entropy is a rescaled version of Shannon entropy
and does not provide independent information for a fixed vocabulary.

### Reasoning Failure Prediction

Let $\mathbf{x}$ denote the features extracted from an observed
uncertainty trajectory.

The proposed prediction task is formulated as:

$$
\widehat{r}(\mathbf{x}) =
\widehat{P}(Y=1\mid\mathbf{x})
$$

where $Y=1$ represents an unsuccessful generation and
$Y=0$ represents a completed generation with a correct answer.

The incremental predictive value of uncertainty features
will be evaluated against non-uncertainty baselines,
including generated sequence length.

### Adaptive Inference

The long-term objective is to minimize the expected
computational cost of an inference policy $\pi$:

$$
\min_{\pi}\mathbb{E}[C_{\pi}(X)]
$$

subject to:

$$
\mathbb{E}[A_{\pi}(X)]\geq A_{\min}
$$

where $C_{\pi}(X)$ represents computational cost,
$A_{\pi}(X)$ indicates answer correctness, and
$A_{\min}$ is the required accuracy.

## 4. Experimental Methodology

### Language Model

Initial experiments use
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
with frozen pretrained weights.

| Parameter | Value |
| --- | --- |
| Model | Qwen3-0.6B |
| Precision | BF16 on supported hardware |
| Quantization | None |
| Thinking mode | Enabled |
| Temperature | 0.6 |
| Top-p | 0.95 |
| Top-k | 20 |
| Random seed | 42 for the initial demo |

### Dataset

The initial experiments use
[GSM8K](https://github.com/openai/grade-school-math),
a benchmark of multi-step mathematical word problems.

| Split | Number of problems |
| --- | ---: |
| Training | 200 |
| Validation | 50 |
| Test | 100 |
| Total | 350 |

Training and validation subsets are sampled from the original
GSM8K training split. The test subset is sampled from the
original test split.

These subsets are intended for training and evaluating the
failure prediction model, not for fine-tuning Qwen3.

Reference solutions are excluded from LLM prompts.

### Answer Evaluation

The evaluator separates reasoning content from the final response
and extracts a numerical answer from a LaTeX `\boxed{}` expression.

Numerical answers are compared using exact decimal arithmetic.

| Status | Definition |
| --- | --- |
| `correct` | Completed generation with a correct answer |
| `incorrect` | Completed generation with an incorrect answer |
| `incomplete` | Generation stopped without an EOS token |
| `unparseable` | Completed generation without a valid extracted answer |

The evaluation protocol distinguishes mathematical answer
correctness from generation completeness and format compliance.

Individual reasoning steps are not verified.

## 5. Experimental Results

### Preliminary Single-Problem Experiment

The initial experiment investigated token-level entropy during
the solution of a simple arithmetic word problem involving
a percentage discount followed by sales tax.

The reference answer was:

$$
120(1-0.2)(1+0.1)=105.6
$$

| Metric | Observed value |
| --- | ---: |
| Generated tokens | 512 |
| Output dimensionality | 151,936 |
| Mean entropy | 0.3617 nats |
| Maximum entropy | 2.1720 nats |
| Peak allocated GPU memory | 1.49 GiB |
| Generation budget reached | Yes |

The model obtained the correct numerical result within
its reasoning but continued generating verification steps
until the token budget was exhausted.

This observation illustrates a potential source of
computational inefficiency in reasoning models.

However, a single generation cannot establish whether
uncertainty signals predict reasoning failures or whether
early termination would preserve answer accuracy.

This experiment preceded the standardized answer evaluation
protocol and is not included in the benchmark results.

### GSM8K Pilot Experiment

A pilot experiment was conducted on ten problems from
the GSM8K training subset using Qwen3-0.6B with a
generation budget of 1,024 new tokens.

| Metric | Observed value |
| --- | ---: |
| Evaluated problems | 10 |
| Correct answers | 7 |
| Incorrect answers | 0 |
| Incomplete generations | 3 |
| Unparseable answers | 0 |
| Overall accuracy | 70% |
| Conditional accuracy | 100% |
| Truncation rate | 30% |
| Mean generated tokens | 841.8 |
| Mean generation time | 21.28 s |

### Extended GSM8K Experiment

The extended experiment evaluates 250 mathematical problems
using a generation budget of 2,048 tokens.

| Metric | Train | Validation |
| --- | ---: | ---: |
| Problems | 200 | 50 |
| Correct | 145 | 33 |
| Incorrect | 13 | 5 |
| Incomplete | 41 | 12 |
| Unparseable | 1 | 0 |
| Accuracy | 72.5% | 66.0% |
| Conditional accuracy | 91.8% | 86.8% |
| Truncation rate | 20.5% | 24.0% |

### Early Failure Prediction

Early uncertainty was measured over a fixed generation prefix:

$$
\overline{H}_{256} =
\frac{1}{256}\sum_{t=1}^{256}H_t
$$

![Early failure prediction](results/development_analysis/prefix_auc.png)

*Figure 3. Predictive performance of mean entropy across
different observation horizons.*

Mean entropy over the first 256 tokens achieved a ROC-AUC
of 0.7965 on the training subset and 0.7219 on the
validation subset for predicting unsuccessful generation.

However, ROC-AUC for distinguishing correct and incorrect
completed responses was only 0.5576 on validation.

This suggests that token-level entropy is more informative
about overall generation failure than mathematical
correctness alone.

### Benefit of Additional Computation

Increasing the generation budget from 1,024 to 2,048 tokens
improved accuracy from 50% to 72.5% on training and from
50% to 66% on validation.

Among trajectories that remained unfinished at 1,024 tokens,
lower early entropy was associated with a higher probability
of successful continuation.

![Continuation benefit](results/development_analysis/continuation_entropy.png)

*Figure 4. Early entropy distributions grouped by the
observed benefit of additional computation.*

Using negative mean entropy as a continuation benefit score
yielded ROC-AUC values of 0.7153 and 0.8173 on training
and validation, respectively.

### Predictive Models

Logistic regression models were trained using different
feature groups derived from the first 256 generated tokens.

| Feature group | Failure ROC-AUC | Benefit ROC-AUC |
| --- | ---: | ---: |
| Question length | 0.5606 | 0.6154 |
| Mean entropy | 0.7219 | 0.8173 |
| Aggregate uncertainty | 0.7201 | 0.8173 |
| Dynamic uncertainty | 0.7362 | 0.8846 |

All reported model scores are validation results.

Dynamic uncertainty features improved ROC-AUC, although
the statistical reliability of this improvement remains
to be established.

### Uncertainty-Aware Adaptive Inference

A preliminary adaptive policy allocates additional tokens
to unfinished trajectories with sufficiently low early
entropy:

$$
B(\overline{H}_{256}) =
\begin{cases}
2048, & \overline{H}_{256}\leq\tau,\\
1024, & \overline{H}_{256}>\tau.
\end{cases}
$$

The threshold is estimated from the training subset:

$$
\tau = 0.4096155604
$$

The policy is evaluated through offline simulation of
recorded autoregressive trajectories.

| Strategy | Validation accuracy | Mean tokens |
| --- | ---: | ---: |
| Fixed 1024 | 50.00% | 864.1 |
| Fixed 2048 | 66.00% | 1158.9 |
| Random allocation | 56.31% | 980.3 |
| EntropyReason | 62.00% | 980.3 |

Random allocation is evaluated in expectation at a matched
expected computational cost.

![Accuracy-computation trade-off](results/development_analysis/adaptive_tradeoff.png)

*Figure 5. Accuracy and token consumption under different
inference policies.*

Relative to fixed-budget generation with 2,048 tokens,
the proposed policy reduced token consumption by 15.41%,
with a decrease of four percentage points in accuracy.

At the same expected token cost, it outperformed random
allocation by 5.69 percentage points.

These results are preliminary and require independent
held-out evaluation.

The complete analysis is available in
[development_analysis.ipynb](notebooks/development_analysis.ipynb).

#### Token-Level Entropy

![Entropy trajectory](results/pilot_train_1024/entropy_first_problem.png)

*Figure 1. Shannon entropy during a successful generation.*

#### Uncertainty and Generation Outcomes

Sequence-level uncertainty statistics were compared
between successful and incomplete generations.

| Metric | Correct | Incomplete |
| --- | ---: | ---: |
| Number of observations | 7 | 3 |
| Mean entropy | 0.3081 | 0.4723 |
| Mean maximum entropy | 2.4529 | 2.8106 |
| Mean entropy standard deviation | 0.4480 | 0.5878 |
| Mean absolute entropy change | 0.3459 | 0.4295 |
| Mean maximum token probability | 0.8891 | 0.8408 |

To investigate early failure prediction, uncertainty was
also evaluated over a fixed prefix of the generation:

$$
\overline{H}_k = \frac{1}{k}\sum_{t=1}^{k} H_t
$$

![Early uncertainty analysis](results/pilot_train_1024/pilot_entropy_comparison.png)

*Figure 2. Mean entropy over the first 256 tokens and
exploratory ROC-AUC across generation prefixes.*

| Observed prefix | ROC-AUC |
| --- | ---: |
| Full generation | 0.7143 |
| First 128 tokens | 0.8095 |
| First 256 tokens | 1.0000 |
| First 384 tokens | 0.9524 |

Mean entropy over the first 256 tokens perfectly separated
successful and incomplete generations within the pilot sample.

However, this result is exploratory. The sample contains
only ten observations, all observed failures are truncations,
and prefix lengths were explored after observing outcomes.

No conclusions regarding out-of-sample predictive performance
or mathematical error detection can yet be drawn.

#### Preliminary Findings

- Incomplete generations exhibited higher average uncertainty.
- Early uncertainty signals may contain information about
  subsequent generation failure.
- Two of the three incomplete generations contained the
  reference numerical answer within their reasoning.
- Additional reasoning does not necessarily produce a
  successful final response within a fixed token budget.

The pilot motivates a larger experiment with a higher
generation budget and independent evaluation subsets.

The complete exploratory analysis is available in
[pilot_analysis.ipynb](notebooks/pilot_analysis.ipynb).

Experimental metadata:
[configuration](results/pilot_train_1024/manifest.json) and
[summary](results/pilot_train_1024/summary.json).


#### Example Entropy Trajectory

![Entropy trajectory of the first pilot problem](results/pilot_train_1024/entropy_first_problem.png)

*Figure 1. Token-level Shannon entropy for the first problem
in the pilot subset.*

The experimental configuration and numerical results are
available in:

- [Experiment configuration](results/pilot_train_1024/manifest.json)
- [Experimental summary](results/pilot_train_1024/summary.json)

The pilot experiment is intended to validate the experimental
pipeline and identify methodological limitations rather
than establish statistically reliable conclusions.

## 6. Limitations

- Token-level uncertainty is not equivalent to semantic uncertainty.
- A low-entropy generation can contain incorrect reasoning.
- High entropy can reflect multiple valid linguistic alternatives.
- Strict answer extraction may reject mathematically valid
  but differently formatted responses.
- GSM8K contamination in LLM pretraining cannot be ruled out.
- Initial experiments are limited to one small language model.
- Some GSM8K reference answers may be incorrect or ambiguous.
  For example, `gsm8k_train_00474` has a reference answer
  of 6, whereas the problem implies 12.
- Strict answer extraction may reject repeated but identical
  correct answers, as observed in `gsm8k_train_04729`.
- Development-set results do not constitute independent
  confirmation of the proposed hypotheses.
- Offline token savings do not directly establish wall-clock
  inference acceleration.
- Each problem is evaluated using a single sampled trajectory,
  limiting the assessment of generation variability.

## 7. Reproducibility

### Environment

- Python 3.12
- PyTorch with CUDA support
- Hugging Face Transformers
- Matplotlib
- pytest
- NumPy
- pandas
- scikit-learn
- Jupyter

Create a virtual environment and activate it.

Install the CUDA-enabled PyTorch build:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```
### Run the Pilot Experiment

```bash
python src/collect_trajectories.py
```

Experimental observations are saved after each generation.
Interrupted experiments can be resumed provided that the
model, dataset, source code, and run configuration remain
unchanged.

Aggregated results and figures are stored in `results/`.

### Model and Dataset Setup

Download the model files from the
[Qwen3-0.6B repository](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main)
and place them in `models/Qwen3-0.6B/`.

Download the original GSM8K `train.jsonl` and `test.jsonl`
files into `data/raw/gsm8k/`.

Prepare the experimental subsets:

```bash
python src/math_dataset.py
```

Run the inference demonstration:

```bash
python src/inference.py
```

Run the unit tests:

```bash
python -m pytest -v
```

### Project Structure

```text
EntropyReason/
├── src/
│   ├── inference.py
│   ├── uncertainty.py
│   ├── math_dataset.py
│   ├── evaluation.py
│   ├── collect_trajectories.py
│   └── run_development.py
├── notebooks/
│   ├── pilot_analysis.ipynb
│   └── development_analysis.ipynb
├── tests/
│   ├── test_uncertainty.py
│   ├── test_math_dataset.py
│   ├── test_evaluation.py
│   └── test_collect_trajectories.py
├── results/
│   ├── pilot_train_1024/
│   ├── main_train_2048/
│   ├── main_validation_2048/
│   └── development_analysis/
├── artifacts/
├── models/
├── data/
├── requirements.txt
├── .gitignore
└── README.md
```

Model weights, local datasets, and intermediate artifacts
are excluded from version control.


## 8. References

1. Kuhn et al. (2023).
   [Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation](https://arxiv.org/abs/2302.09664).

2. Farquhar et al. (2024).
   [Detecting Hallucinations in Large Language Models Using Semantic Entropy](https://doi.org/10.1038/s41586-024-07421-0).

3. Snell et al. (2024).
   [Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Parameters for Reasoning](https://arxiv.org/abs/2408.03314).

4. Cobbe et al. (2021).
   [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168).

5. Yang et al. (2025).
   [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).
