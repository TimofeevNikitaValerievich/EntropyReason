# EntropyReason

**Early token-level uncertainty and adaptive computation in LLM reasoning**

## Abstract

Can uncertainty measured early in a language model's reasoning trajectory predict the outcome of generation and help allocate additional computation? We investigate this question using Qwen3-0.6B and 350 distinct GSM8K problems, with separate training, validation and held-out test subsets. We compare token-level uncertainty statistics, eight logistic regression models and an entropy-based continuation policy. On 100 held-out problems, mean entropy over the first 256 tokens predicts protocol-level generation failure with ROC-AUC **0.668** (95% bootstrap CI: 0.538–0.791). A classifier incorporating dynamic uncertainty features achieves ROC-AUC **0.732**. The prespecified entropy policy consumes **13.84% fewer generated tokens** than the 2,048-token baseline, with accuracy decreasing from **74% to 63%**. Its point estimate exceeds random allocation at the same expected token cost, but the paired confidence interval includes zero. Thus, early uncertainty is informative, while the practical advantage of uncertainty-guided allocation remains inconclusive.

## 1. Research questions

1. Does early token-level uncertainty predict unsuccessful generation under a fixed token budget?
2. Do dynamic uncertainty features provide predictive information beyond aggregated statistics?
3. Among unfinished trajectories, can early uncertainty identify which ones benefit from additional tokens?
4. Can a fixed uncertainty-aware continuation rule improve the accuracy–token-cost trade-off relative to random allocation?

We do not fine-tune the language model. The uncertainty estimators and continuation policies are evaluated on its frozen pretrained weights.

## 2. Mathematical framework

At generation step $t$, an autoregressive language model produces logits $z_{t,i}$ over $V$ output positions. The raw next-token probability distribution is

$$
p_{t,i}=\frac{\exp(z_{t,i})}{\sum_{j=1}^{V}\exp(z_{t,j})}.
$$

We compute five token-level metrics from the raw logits, before temperature scaling and sampling transformations:

| Metric | Definition |
| --- | --- |
| Shannon entropy | $H_t=-\sum_i p_{t,i}\ln p_{t,i}$ |
| Normalized entropy | $\widetilde H_t=H_t/\ln V$ |
| Negative log-likelihood of sampled token $k_t$ | $S_t=-\ln p_{t,k_t}$ |
| Maximum probability | $P_t^{\max}=\max_i p_{t,i}$ |
| Top-two probability margin | $M_t=p_{t,(1)}-p_{t,(2)}$ |

Entropy measures uncertainty over possible next tokens, not the probability of semantic or mathematical error. For a fixed output dimensionality, normalized entropy is redundant with Shannon entropy.

### Early prediction

The primary observation horizon is $K=256$ generated tokens. The mean entropy of this prefix is

$$
\overline H_K=\frac{1}{K}\sum_{t=1}^K H_t.
$$

Dynamic features include the standard deviation, maximum, mean absolute adjacent change and the difference between the last and first 64-token mean entropies:

$$
\sigma_H=\sqrt{\frac1K\sum_{t=1}^K(H_t-\overline H_K)^2},\qquad
\Delta H=\frac1{K-1}\sum_{t=2}^K|H_t-H_{t-1}|.
$$

$$
H_{\mathrm{trend}}=\frac1{64}\sum_{t=193}^{256}H_t-\frac1{64}\sum_{t=1}^{64}H_t.
$$

We consider two binary prediction tasks:

- **Failure:** predict any non-correct outcome by the 2,048-token budget.
- **Gain:** among trajectories still active at 1,024 tokens, predict whether continuing to at most 2,048 tokens yields a correct answer.

The predictors use only the first 256 tokens and/or the question length. Final sequence length, reference answer and final generation status are excluded from predictors.

## 3. Experimental protocol

| Parameter | Value |
| --- | --- |
| Language model | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) |
| Precision | BF16, no integer quantization |
| Thinking mode | Enabled |
| Temperature / top-p / top-k | 0.6 / 0.95 / 20 |
| Low / high token budget | 1,024 / 2,048 |
| Primary observation horizon | 256 tokens |
| Base seed | 42; deterministic per-problem seeds |
| Hardware | NVIDIA RTX 3050 Laptop GPU |

The dataset is [GSM8K](https://github.com/openai/grade-school-math). Training and validation are sampled from its original training split, while test is sampled from its original test split. These splits are used for studying the LLM and fitting the auxiliary classifiers, not for LLM fine-tuning.

| Split | Problems | Role |
| --- | ---: | --- |
| Train | 200 | Feature and model development; threshold estimation |
| Validation | 50 | Development-set comparison |
| Test | 100 | Held-out evaluation |

One sampled trajectory per problem is recorded. Model file and source-code SHA-256 hashes, hardware and software configurations agree between the three main runs; task identifiers are disjoint. The ten pilot problems are part of Train, not ten additional independent observations.

### Answer evaluation

The model is instructed to place its final numerical answer in `\boxed{}` after reasoning. The evaluator separates the reasoning and final response using token IDs, checks for EOS, extracts one numerical boxed answer and compares it exactly using decimal arithmetic.

| Status | Meaning |
| --- | --- |
| `correct` | EOS-terminated response with a valid matching numerical answer |
| `incorrect` | EOS-terminated response with a valid non-matching numerical answer |
| `incomplete` | Generation stopped without EOS |
| `unparseable` | EOS-terminated response without a valid extracted final answer |

Overall accuracy counts only `correct` as success; conditional accuracy is calculated among `correct` and `incorrect` cases. Individual reasoning steps are not verified. Thus, failure is a protocol-level outcome, not a pure mathematical error label.

## 4. Pilot and development experiments

The ten-task pilot at 1,024 tokens obtained seven correct and three incomplete generations. Mean generation length was 841.8 tokens. The first 256 tokens' mean entropy perfectly separated the two groups in this small pilot (ROC-AUC 1.0), motivating the 256-token observation horizon. This was exploratory, not an independent estimate of generalization.

![Entropy trajectory of a successful generation](results/pilot_train_1024/entropy_first_problem.png)

*Figure 1. Token-level entropy for the first pilot problem.*

![Early entropy in the pilot](results/pilot_train_1024/pilot_entropy_comparison.png)

*Figure 2. Exploratory pilot analysis.*

Increasing the budget to 2,048 tokens on the development data improved accuracy from 50% to 72.5% on Train and from 50% to 66% on Validation. Among unfinished trajectories, lower early entropy was associated with more successful continuations. The prefix token IDs and entropy values of all ten pilot cases match the corresponding extended-run prefixes, supporting (but not proving universally) offline budget replay.

![Continuation benefit on development data](results/development_analysis/continuation_entropy.png)

*Figure 3. Early uncertainty grouped by continuation outcome.*

## 5. Held-out results

### Generation outcomes

| Metric | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Problems | 200 | 50 | 100 |
| Correct | 145 | 33 | 74 |
| Incorrect | 13 | 5 | 8 |
| Incomplete | 41 | 12 | 18 |
| Unparseable | 1 | 0 | 0 |
| Accuracy | 72.5% | 66.0% | 74.0% |
| Conditional accuracy | 91.8% | 86.8% | 90.2% |
| Mean generated tokens | 1185.47 | 1158.90 | 1172.80 |
| Mean measured generation time (s) | 37.02 | 34.95 | 35.26 |

Across the three splits, incomplete generations consistently exhibit higher mean early entropy than correct generations. Test means are 0.3529, 0.3806 and 0.4384 nats for correct, incorrect and incomplete outcomes, respectively.

### Early entropy as a predictor

| Target on Test | N | ROC-AUC | 95% bootstrap CI |
| --- | ---: | ---: | --- |
| Failure at 1,024 tokens | 100 | 0.6995 | [0.5973, 0.7985] |
| Failure at 2,048 tokens | 100 | 0.6684 | [0.5379, 0.7905] |
| Incorrect among completed parsed answers | 82 | 0.5490 | [0.3581, 0.7365] |
| Gain among unfinished trajectories | 50 | 0.5962 | [0.4391, 0.7500] |

For gain, the score is negative mean entropy; for failure, it is positive mean entropy. Intervals use 5,000 stratified bootstrap replicates. The results support an association with overall generation failure, but do not establish reliable detection of mathematical error alone or reliable ranking of continuation benefit.

![Held-out entropy ROC-AUC](results/final_analysis/entropy_auc.png)

*Figure 4. Held-out predictive performance and bootstrap confidence intervals.*

### Logistic regression and feature ablation

Four feature groups are compared for both prediction tasks (eight L2-regularized logistic regressions in total). Standardization and fitting use Train only. No hyperparameter search is performed. Failure uses 200 training and 100 test observations; Gain uses 93 training and 50 test observations.

| Group | Features |
| --- | --- |
| Length | Number of characters in the question |
| Entropy | Mean prefix entropy |
| Aggregate | Length, mean entropy, mean NLL, mean maximum probability, mean probability margin |
| Dynamic | Aggregate plus entropy standard deviation, maximum, adjacent change and trend |

The logistic regression model is $\widehat P(Y=1\mid\mathbf{x})=\sigma(\mathbf{w}^\top\mathbf{x}+b)$, where $\sigma(z)=(1+e^{-z})^{-1}$.

| Feature group | Failure ROC-AUC | Failure AP | Gain ROC-AUC | Gain AP |
| --- | ---: | ---: | ---: | ---: |
| Length | 0.6299 | 0.4015 | 0.5673 | 0.5999 |
| Entropy | 0.6684 | 0.5027 | 0.5962 | 0.6082 |
| Aggregate | 0.7048 | 0.5120 | 0.5994 | 0.6145 |
| Dynamic | **0.7318** | **0.5380** | **0.6458** | **0.6608** |

AP denotes average precision. The dynamic group achieves the best point estimates. However, the paired 95% bootstrap intervals for its ROC-AUC improvement over Aggregate include zero for both tasks: Failure +0.0270 [−0.0146, +0.0712]; Gain +0.0465 [−0.0337, +0.1330]. The incremental value of dynamics is therefore promising, not conclusively established.

![ROC and precision-recall curves](results/final_analysis/classifier_curves.png)

*Figure 5. Held-out classifier comparison.*

## 6. Adaptive inference policy

At token 1,024, continue only unfinished trajectories satisfying the frozen entropy criterion:

$$
B(\overline H_{256})=\begin{cases}
2048,&\overline H_{256}\leq\tau,\\
1024,&\overline H_{256}>\tau.
\end{cases}
$$

The threshold $\tau=0.4096155603545459$ is the median early entropy among unfinished training trajectories and was fixed before test evaluation.

The secondary Dynamic policy uses the Gain classifier and continues if its predicted probability reaches the median training prediction (approximately 0.4729215). This exact threshold rule was not documented before the test experiment, so its policy comparison is exploratory, even though its fitting and threshold estimation use Train alone.

### Offline evaluation

For problem $i$, let $a_i$ denote success by the low budget, $g_i$ additional success if continued, $c_i$ low-budget token cost, $e_i$ additional token cost and $d_i$ the continuation decision. Then

$$
A=\frac1N\sum_{i=1}^{N}(a_i+d_i g_i),\qquad
C=\frac1N\sum_{i=1}^{N}(c_i+d_i e_i).
$$

A cost-matched random policy continues unfinished problems with probability $q=\sum_i d_i e_i/\sum_i e_i$. Its expected accuracy is $\overline a+q\overline g$. This is an offline reference matched in expected cost on the evaluated cohort, not a deployable cost guarantee.

| Strategy | Test accuracy | Mean generated tokens |
| --- | ---: | ---: |
| Fixed 1024 | 48.00% | 859.91 |
| Fixed 2048 | 74.00% | 1172.80 |
| Random matched to EntropyReason | 60.52% | 1010.52 |
| EntropyReason | 63.00% | 1010.52 |
| Random matched to Dynamic | 61.79% | 1025.91 |
| Dynamic (exploratory) | 66.00% | 1025.91 |

Of 50 unfinished test trajectories, the entropy policy continues 27 and obtains 15 additional correct answers; the full-budget policy obtains 26 additional correct answers.

![Adaptive inference trade-off](results/final_analysis/adaptive_tradeoff.png)

*Figure 6. Held-out offline accuracy–token-cost comparison.*

### Paired statistical comparison

Confidence intervals use 10,000 paired bootstrap resamples of complete test problem records, with random allocation cost matching recomputed within each resample. Fixed trained models and thresholds are not refitted. Intervals are not adjusted for multiple exploratory comparisons.

| Comparison | EntropyReason (95% CI) | Dynamic, exploratory (95% CI) |
| --- | --- | --- |
| Relative token savings vs. Fixed 2048 | 13.84% [8.87%, 18.76%] | 12.52% [7.64%, 17.49%] |
| Accuracy difference vs. Fixed 2048 | −11 pp [−17, −5] | −8 pp [−14, −3] |
| Accuracy difference vs. matched random | +2.48 pp [−2.85, +7.82] | +4.21 pp [−1.01, +9.35] |

The adaptive rules reduce generated tokens, but at the cost of lower accuracy relative to full-budget generation. Neither establishes superiority to its cost-matched random baseline at the reported confidence level. Token savings are simulated; no wall-clock acceleration is claimed.

## 7. Discussion and conclusion

The main finding is that early token-level uncertainty generalizes as a modest predictor of protocol-level reasoning failure, especially in the presence of unfinished generations. It is not a reliable stand-alone detector of incorrect mathematics. Predicting whether more computation will help is a distinct, harder problem.

Dynamic uncertainty features improve point estimates of classifier performance, but the paired analysis cannot rule out zero incremental benefit. The frozen entropy policy achieves a clear token–accuracy trade-off rather than an established accuracy-preserving speedup. Its estimated advantage over cost-matched random allocation decreases from 5.69 percentage points on Validation to 2.48 on Test, highlighting the importance of independent evaluation.

The primary research objective is therefore partially supported: uncertainty signals are informative, but the proposed adaptive allocation rule has not demonstrated a statistically conclusive practical advantage. Future work should investigate stronger continuation predictors and benchmark the online prototype on new held-out problems, rather than tune against this already evaluated test set.

### Limitations

- One small language model, one mathematical benchmark and one sampled trajectory per problem.
- GSM8K pretraining contamination cannot be ruled out.
- The strict numerical parser can reject correct answers with different formatting. For example, `gsm8k_train_04729` contains repeated identical boxed answers.
- Reference labels may be incorrect or ambiguous. Development example `gsm8k_train_00474` has reference 6, whereas the wording implies 12. Original labels are retained.
- Only eight incorrect completed test responses are available, limiting statistical precision for mathematical-error detection.
- The token-budget comparison assumes prefix consistency; ten pilot matches support this assumption but do not prove it for every generation.
- Offline generated-token cost does not measure FLOPs, memory, or actual end-to-end adaptive inference latency.
- Bootstrap intervals condition on the trained models and observed evaluation protocol; they do not capture all sources of training or sampling uncertainty.

## Online inference prototype

The frozen entropy policy is implemented in
[`src/adaptive_inference.py`](src/adaptive_inference.py). Unlike offline
replay, it can stop the actual generation loop at 1,024 new tokens.
The pretrained model is unchanged.

The prototype observes raw next-token logits through a forward hook,
computes Shannon entropy in FP32 for the first 256 generated tokens,
and uses a custom stopping criterion. It retains only scalar entropy
measurements rather than the full logit trajectory. EOS always takes
precedence over a policy stop. Continuation uses the existing KV cache
within a single generation call; no prefix is regenerated.

The default policy uses the frozen threshold of 0.4096155603545459 nats
and the 1,024/2,048 token budgets from the held-out study. The prototype
is intended for single-sequence Qwen3-0.6B mathematical reasoning under
the original sampling configuration. The threshold is not established
for other models, prompts, or decoding settings. A policy-stopped
response may be incomplete and must not be presented as a verified answer.

After installing the dependencies and downloading the local model as
specified below, run:

```bash
python src/adaptive_inference.py
```

To provide a new question, optionally supply an exact numerical reference:

```bash
python src/adaptive_inference.py --question "What is 15 percent of 240?" --reference-answer 36
```

To compare adaptive and fixed-budget generation on the same question
and random seed:

```bash
python src/adaptive_inference.py --mode compare --question "What is 15 percent of 240?" --reference-answer 36 --seed 42
```

The comparison reports token counts, stopping reasons, wall-clock
generation times, peak allocated GPU memory and token-prefix agreement.
The fixed-budget modes do not collect full logit trajectories either.
Single-run timings are diagnostics, not a statistically reliable latency
benchmark. The published accuracy and token savings above remain results
of offline replay, not measurements from this online implementation.

### Online Prototype Verification

The online implementation was verified using two selected
GSM8K test problems representing both branches of the
adaptive policy.

All strategies were executed using identical prompts,
sampling parameters, and random seeds.

| Problem | Strategy | Tokens | Time (s) | Status |
| --- | --- | ---: | ---: | --- |
| 00004 | Fixed 1024 | 1024 | 26.24 | Incomplete |
| 00004 | Fixed 2048 | 1684 | 48.33 | Correct |
| 00004 | EntropyReason | 1024 | 26.45 | Incomplete |
| 00014 | Fixed 1024 | 1024 | 26.08 | Incomplete |
| 00014 | Fixed 2048 | 1629 | 45.27 | Correct |
| 00014 | EntropyReason | 1629 | 46.29 | Correct |

Both adaptive generations matched the corresponding
fixed-budget token prefixes exactly.

The implementation reproduced the expected policy decisions:
early termination for the first problem and successful
continuation for the second.

For the first problem, adaptive termination reduced token
consumption by 39.19% and observed generation time by 45.27%,
at the cost of losing a correct final answer.

For the second problem, the controller preserved the correct
answer with approximately 2.25% observed time overhead.

These selected cases validate the functionality of the
online prototype. They do not constitute an independent
accuracy evaluation or a statistically reliable latency
benchmark.

## 8. Reproducibility

Python 3.12.6, PyTorch 2.9.1+cu128, Transformers 4.57.6 were used for data collection. The analysis uses NumPy, pandas, scikit-learn, Matplotlib and Jupyter. SHA-256 manifests record the model and code versions used for the experiments.

Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Download all model weight, configuration and tokenizer files from the [official model repository](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main) to `models/Qwen3-0.6B/`. Place [GSM8K train and test JSONL files](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) in `data/raw/gsm8k/`.

```bash
python src/math_dataset.py
python src/inference.py
python -m pytest -v
python src/run_development.py
python src/run_test.py
```

The original pilot was collected with the earlier source revision. To reproduce it exactly, use that revision and its manifest; the current collector's configuration check intentionally prevents incompatible resumption.

The executed notebooks and numerical outputs are published:

- [Pilot analysis](notebooks/pilot_analysis.ipynb)
- [Development analysis](notebooks/development_analysis.ipynb)
- [Held-out analysis](notebooks/final_analysis.ipynb)
- [Classifier results](results/final_analysis/models.csv)
- [Entropy ROC-AUC intervals](results/final_analysis/entropy_auc.csv)
- [Policy comparisons](results/final_analysis/policies.csv)
- [Paired policy confidence intervals](results/final_analysis/policy_intervals.csv)
- [Policy configuration](results/final_analysis/policy_config.json)
- [Test experiment manifest](results/final_analysis/test_manifest.json)

To rerun the analysis, retain or regenerate the recorded experiment directories under `artifacts/experiments/`. The final notebook can also read the three experiment ZIP archives placed at the project root. Model weights, raw datasets and full recorded generations are not committed. The results tables and notebook outputs can be inspected without downloading the model.

```text
EntropyReason/
├── src/
│   ├── inference.py
│   ├── uncertainty.py
│   ├── math_dataset.py
│   ├── evaluation.py
│   ├── collect_trajectories.py
│   ├── run_development.py
│   ├── run_test.py
│   └── adaptive_inference.py
├── notebooks/
│   ├── pilot_analysis.ipynb
│   ├── development_analysis.ipynb
│   └── final_analysis.ipynb
├── tests/
│   ├── test_uncertainty.py
│   ├── test_math_dataset.py
│   ├── test_evaluation.py
│   ├── test_collect_trajectories.py
│   └── test_adaptive_inference.py
├── results/
│   ├── pilot_train_1024/
│   ├── main_train_2048/
│   ├── main_validation_2048/
│   ├── main_test_2048/
│   ├── development_analysis/
│   └── final_analysis/
├── artifacts/                # Local trajectories
├── models/                   # Local model files
├── data/                     # Local datasets
├── requirements.txt
├── .gitignore
└── README.md
```

## References

1. Kuhn et al. (2023). [Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation](https://arxiv.org/abs/2302.09664).
2. Farquhar et al. (2024). [Detecting Hallucinations in Large Language Models Using Semantic Entropy](https://doi.org/10.1038/s41586-024-07421-0).
3. Snell et al. (2024). [Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning](https://arxiv.org/abs/2408.03314).
4. Cobbe et al. (2021). [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168).
5. Yang et al. (2025). [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).
