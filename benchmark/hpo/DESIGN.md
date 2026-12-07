# Hyperparameter tuning benchmark: survey and design

Status: proposal, nothing built yet. The question: does the agent, which reads the
data and changes its method block by block, tune hyperparameters as well as the
methods people use for HPO, across model types and problems?

## 1. Survey of existing methods

| Family | Methods | What it exploits | Where it fails |
|---|---|---|---|
| Model-free | grid, random search (Bergstra and Bengio 2012), Sobol/LHS | nothing; random is strong when few hyperparameters matter | small budgets with narrow good regions |
| GP Bayesian optimization | Spearmint, BoTorch/Ax (LogEI, qNEI), SAASBO for high d, HEBO (input warping, used to win NeurIPS 2020 BBO) | smooth, low-dimensional, continuous response | categorical and conditional spaces, d > ~15, cubic cost |
| Tree-model BO | TPE (Hyperopt, Optuna's default), SMAC (random-forest BO, its HPO facade) | mixed, categorical and conditional spaces; cheap | slow on smooth continuous landscapes; weak local refinement |
| Evolutionary | CMA-ES (Optuna's CMA sampler), DE, PBT (population-based training, schedules) | moderate d, rugged landscapes, parallel workers | sample hungry at small budgets; no categoricals |
| Trust region / local BO | TuRBO | high d, local structure | multimodal landscapes |
| Multi-fidelity | Successive Halving, Hyperband, ASHA, BOHB, DEHB, SMAC's multi-fidelity facade, freeze-thaw / learning-curve methods (DyHPO, ifBO) | cheap low-fidelity runs (few epochs, data subsets) that rank configurations | low fidelity that misranks (learning curves that cross) |
| Transfer / meta-learning | warm starts, HPO-B, prior-guided BO (πBO), PriorBand, portfolios (Auto-sklearn) | knowledge from earlier tasks or experts | when priors are wrong |
| Selectors / portfolios | Nevergrad's Shiwa/NGOpt, Auto-sklearn's portfolio, Optuna's AutoSampler | pick a method from problem features | rules fixed in advance, not revised from the data |
| LLM-based | LLAMBO (LLM as surrogate and sampler inside BO; Liu et al., ICLR 2024; best on Bayesmark, mostly early in the search), AgentHPO (LLM agent proposes configurations from task info and history; Liu et al. 2024), "Using LLMs for HPO" (Zhang et al. 2023), Centaur (an LLM steering CMA-ES) | prior knowledge of what hyperparameters mean; early search | tracking state across trials; validity; cost; memorization of famous benchmarks |

**The comparison most like ours** is Ferreira et al. 2026 (arXiv 2603.24647). They tuned 14
hyperparameters of a 50M-parameter GPT on nanochat with a 24-hour budget per method. In
the fixed search space, classical methods beat LLM agents: TPE 0.9768, SMAC 0.9778 and
CMA-ES 0.9785, against 0.9814 for the best LLM agent (val bpb). LLAMBO ran out of memory
on 48% of its trials. The best result was a hybrid in which the LLM steers CMA-ES's
state. Their diagnosis is that LLMs "struggle to track optimization state across
trials", which is what our skill's records and its written optimizers are meant to fix.
That study covered one task, so a multi-task comparison is not yet published. AgentHPOBench (arXiv
2607.29626, 30 executable ML tasks, 12 agents) reports progress but also limits
in "sustained iterative refinement". I could only read its abstract.

**Benchmark collections** in use: Bayesmark (sklearn models on small datasets, live,
the suite LLAMBO used), HPOBench (tabular, surrogate and raw, multi-fidelity), YAHPO Gym
(surrogates of rbv2 sklearn/xgboost, LCBench, NAS-Bench), JAHS-Bench-201, PD1 and LCBench
via mf-prior-bench (deep learning, with learning curves), HPO-B (transfer), and carps
(2025), which wraps BBOB, HPOBench, YAHPO, MFPBench and Pymoo behind one ask-and-tell
interface (3,336 tasks, with subsets chosen by star discrepancy).

## 2. What HPO adds over the BBOB tasks

The current benchmark is continuous [-5, 5]^d. HPO differs in six ways, and each one
can become a task property:

1. **Mixed, log-scaled and conditional spaces** (log learning rate, integer depth,
   categorical kernel, and a gamma that applies only to the rbf kernel).
2. **Noise from data splits and seeds**, and a **validation–test gap**: the optimizer
   can overfit the validation score.
3. **Low effective dimension**: of 10–20 hyperparameters, two or three matter.
4. **Multi-fidelity**: epochs and data subsets give cheap, rough evaluations.
5. **Meaningful names**: "learning_rate" carries a prior, which is the agent's likely
   edge, and also the risk that it remembers a benchmark.
6. **Failures**: divergence (NaN loss) and out-of-memory errors in parts of the space.

## 3. Proposed tasks

Following the AGENTS.md rule, the set stays small, and each baseline should be good on one
task and bad on another. Budgets are small, as in practice.

| Task | Tests | Model / data | Space | Budget | Expected good | Expected bad |
|---|---|---|---|---|---|---|
| `svm_narrow_ridge` | a narrow good region in 2 log-scale variables | SVC (rbf) on a tabular dataset, 5-fold CV error | C, gamma, both log | 40 | GP-BO | random, CMA-ES |
| `gbm_low_effective_dim` | 9 mixed variables, 2–3 of which matter | HistGradientBoosting on a tabular dataset | lr (log), depth, leaves, min leaf, l2, max bins, subsample... | 100 | TPE, random | GP-BO |
| `mlp_conditional` | categorical and conditional hyperparameters | sklearn MLP (solver → its own lr, momentum parameters) | ~10, with conditions | 100 | SMAC, TPE | GP-BO, CMA-ES |
| `small_data_noisy` | split noise, and the validation–test gap | elastic-net or kNN on a small dataset, one random split per evaluation | 3–4 | 60 | SMAC, replicated BO | greedy local methods |
| `nn_many_hparams` | 15+ hyperparameters, all of them continuous, with failures | small torch net (Fashion-MNIST MLP or a CIFAR subset CNN), few epochs, CPU | lr, wd, momentum, warmup, dropout, width, batch, ... | 80 | CMA-ES, TPE | GP-BO, random |
| `nn_multi_fidelity` | cheap low-fidelity runs | LCBench or PD1 surrogate, epochs as fidelity | 7 + epochs | 50 full-run equivalents | Hyperband, BOHB/DEHB | every full-fidelity method |

Scoring: the optimizer sees validation error. We score the test error of the
configuration it would choose, and validation regret against the best value known
(from a long run of many methods). Per task, regret is normalized as
(y − y_best) / (y_random_median − y_best), so tasks can be averaged. We report curves
over the budget, final normalized regret, rank per task, and both the mean and the worst
task.

## 4. Arms

- **Baselines** (one shared ask-and-tell interface over the mixed space): random, Sobol,
  TPE (Optuna), SMAC3 HPO facade, GP-BO (BoTorch, mixed kernel), CMA-ES (Optuna), and on the
  multi-fidelity task Hyperband and BOHB (SMAC's multi-fidelity facade). Optuna's
  AutoSampler is the selector arm, as Shiwa is now.
- **Agent, black box**: variables named `x0`.., with their types and ranges only.
- **Agent, grey box**: real names plus a description of the model and the data. This is
  how HPO is really done. The gap between the two arms measures how much the agent's
  advantage comes from knowledge (or memory) rather than from reasoning about the data.
- Optional: LLAMBO on the same tasks, the published LLM baseline.

Seeds: 10 per baseline (free), 5 per agent arm. The seed changes the CV splits, the
model's seed and the dataset's subsample.

## 5. What the code needs

- **Tasks**: a task interface with a variable list (the skill's problem.yaml types) and
  `evaluate(config) → (val, test, failed)`. Today `tasks.py`, `agent/problem.py` and
  `campaign.measure_pending` all assume `x{i}` floats on [-5, 5].
- **Baselines**: a new `aobench.hpo` baselines module for mixed spaces. The present
  baselines take a bounds array. New dependency: `optuna` (`uv add`). For the
  multi-fidelity task, `yahpo_gym` or `mf-prior-bench` and a surrogate data download.
- **Skill gap**: `budget` is a count of measurements (`aoptcore/problem.py`). A
  multi-fidelity task needs a cost-weighted budget, a change to the skill and not only
  to the benchmark. Without it, the agent can only treat fidelity as an ordinary
  variable, with every run charged as a full one.
- **Failures** already exist in the skill (failed rows are charged to the budget), so
  divergence can be reported as failed rows.

## 6. Cost

Earlier runs cost about $0.8 per campaign (Opus, high effort, 60 evaluations) and $2–3 at
1500 evaluations. Sonnet at medium effort costs about $0.3. At about $1 per campaign, 6
tasks × 5 seeds × 2 arms ≈ 60 campaigns ≈ $60–120 on Opus. The torch task adds CPU time
(about 30–60 s per evaluation, so about an hour per campaign).
