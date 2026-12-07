# Literature review: agentic black-box optimization, and where this work fits

Written 2026-11-30, and revised the same day after a second search (§2), which found
OnDesign and HERA. Sources were read on the page by research agents and checked again for
the closest papers. A claim marked *(unverified)* was seen only in an abstract or search
snippet. Quotes are short, and each should be checked against the PDF before citing.

## 1. Summary

**The story we want to tell.** The structure of a black-box problem is not known in advance.
As data arrive, an agent reasons over them and designs an optimizer that exploits the
structure it finds. Because it designs optimizers rather than picking points, it can also
build domain knowledge into the design, as a prior.

**The state of the art (late 2026).** LLMs now sit inside the optimization loop in many
ways. They propose points (OPRO, LLAMBO, AgentHPO, AgenticBBO-Bench's agent). They act as
surrogates (LLAMBO, BO-ICL). They configure a fixed BO engine online (Sara + lenz, CAKE,
LMABO). They steer a classical optimizer (Centaur). They write BO model code from context
(HarBO). They also design whole optimizers offline over a distribution of problems
(LLaMEA, FunBO, Code-to-Harness, AgenticBBO's "developed optimizers"). Since September
2026 they also rewrite one component of the optimizer at every step of a run (OnDesign),
and choose among fixed strategies block by block from the run's diagnostics (HERA). The
broadest evaluation is AgenticBBO-Bench (Chen et al., Oct 2026). Its coding agent beats
direct LLM proposers in all five domains and the best numerical optimizer in four of five.
Section 2 lists the papers for each way an LLM can enter the loop.

**What is already taken, and should not be claimed:**
- an LLM agent for black-box optimization or HPO;
- an agent that writes code during optimization;
- domain knowledge improving optimization;
- switching optimizers based on observed data;
- an LLM rewriting optimizer code during the run (OnDesign, LLM4EO);
- an agent that runs a numerical engine for a block it chose, then revises its hypothesis
  from diagnostics (HERA).

Each has prior work below.

**What is open.** No paper does the combination: the LLM writes a *whole* optimizer as
code (any family, with its model, transform, region and restarts), for this instance, from
its own scripted analysis of the run's raw data; runs it without the LLM for a block; and
rewrites it when the data say the design is wrong. The other approaches each miss a part:
- **Per-point agents** never hand control to code they wrote.
- **Online component designers** (OnDesign, LLM4EO) rewrite one slot of a fixed skeleton,
  an acquisition function or an operator, at every step, from summaries that fixed
  analysers compute.
- **Block-level strategy agents** (HERA, NextEval) choose and configure from a fixed menu
  of methods.
- **Offline designers** spend 10³–10¹⁰ evaluations on a training distribution.
- **Online configurators** change one component of a fixed GP-BO.
- **Classical selectors** choose from a fixed portfolio using fixed features.
- **Knowledge in BO** almost always enters as a prior term layered on an unchanged
  optimizer, with decay or a gate for robustness. It does not enter as a design decision
  that later data can overturn. Where an LLM does write knowledge into optimizer code
  (HarBO, LLaMEA with domain insight), the code is not revised from the run's data, and no
  one tests what wrong knowledge does there.

**The niche:** *block-wise design of the whole optimizer*. The LLM is the designer of the
optimizer for the instance at hand, not its sampler, not its configurator, and not a
designer trained offline. OnDesign has taken the name "online LLM-based algorithm design",
so the word *online* no longer sets us apart. Four things do: what is designed (a whole
optimizer, not one slot), how often (once per block, not every step), from what (the
agent's own analyses of the raw data, not a fixed state report), and knowledge (none of
the online designers use it). Two claims follow, one for each half of the story:

1. **Structure.** Designing the whole optimizer from the run's own data, block by block,
   beats fixed methods, fixed portfolios chosen block by block (HERA-style) and per-step
   component design (OnDesign-style) across problems with different structure. It does so
   at a number of LLM calls set by decisions, not by evaluations.
2. **Knowledge.** Knowledge entering through the design, and tested against data at each
   block, gives the gain of correct knowledge at a bounded cost when the knowledge is
   wrong. That cost should be no worse than prior-based methods built for robustness
   (πBO, DynaBO, HypBO).

Neither claim is shown yet. Section 7 lists the experiments each needs, and which we
already have.

## 2. Prior work for each way an LLM enters the loop

There are four ways an LLM could enter the optimization loop. For each one, this section
lists the papers that exist and what they show:
- it proposes the next points;
- it designs the optimizer before the run;
- it changes the optimizer during the run;
- it builds domain knowledge into the optimizer it writes.

These papers were found in a second search on 2026-11-30. Each was checked on its arXiv
page, by abstract at least. The closest, OnDesign and HERA, were read in full here. Numbers
from a results section were read by a research agent, and those marked *(abstract)* come
from the abstract only.

### 2.1 The LLM proposes the next points: done, and weak beyond a few dimensions

**Verdict.** Many papers do this. Since 2025, every independent comparison finds it loses to
classical optimizers once a problem has more than about 2–5 dimensions or needs more than a
dozen evaluations. What works is the start, a warm start from the problem's semantics. The
most careful HPO study traces even that to a sensible default configuration, not to the
model. The failure analyses agree on why:
- the LLM refines greedily and locally;
- it covers little of the space;
- it proposes points it has already tried.

**Systems:**
- OPRO, Zhang et al. 2023, LLAMBO, AgentHPO, SLLMBO, Coscientist;
- EvoLLM (2402.18381), where the LLM is an evolution strategy's mean update;
- LEO (2403.02054) and MOEA/D-LLM (2310.12541), where the LLM is an evolutionary operator;
- ARBO (2609.32394), where an agent with a workspace writes each batch of reward functions;
- the agents of AgenticBBO-Bench, Sara + lenz (it commits every point itself, §4.4), Greedy
  and AgentHPOBench.

**The evidence:**

| Paper | Setting | Finding |
|---|---|---|
| Centaur (2603.24647, Mar 2026) | 14 hyperparameters of a 50M-parameter GPT | TPE, SMAC and CMA-ES beat every pure-LLM optimizer; LLMs "struggle to track optimization state across trials" |
| Redko et al. (2605.19782, May 2026) | BBOB, 50 trials, three open models | At 5-D the LLM beats CMA-ES on only 11–16 of 48 functions, covering 19.6% of the space against 41.1%; at 2-D about even; more trials don't change the ranking |
| Y. Zhang et al. survey (2509.08269, v7 Aug 2026), its own experiment | OPRO-style loop, four BBOB functions | GPT-5-mini's relative improvement falls from 0.896 at 2-D to 0.516 at 10-D, while CMA-ES and PSO stay above 0.98; the authors keep classical EAs as the default |
| Rodrigues (2606.21641, Jun 2026) | LLM HPO advisor, 8 tabular datasets × 5 seeds, budget-matched | The strong first point is the default configuration, not the LLM. Its proposals add +0.40 pp CV and −0.01 pp test (p = 0.92). Seeded random search overtakes it within 12 evaluations; at 40, random search, TPE and GP-BO lead by 0.6–0.8 pp |
| LLINBO (2505.14756, May 2025) | LLAMBO vs GP-UCB, 2–6-D | LLM-based BO significantly underperforms; regret is often flat |
| Rychert et al. (2511.18891, Nov 2025) | Reproduction of LLAMBO | The warm start holds; the surrogate is weaker than a GP or SMAC and overconfident; it needs a ~70B model; the gain comes from semantic variable names |
| HERA (2609.34281, Sep 2026) | 100–300-D, 100 evaluations | LLAMBO, Centaur and Sara all do worse than numerical high-dimensional BO |
| X. Zhang et al. (2604.19440, Apr 2026) | 15 LLMs, 8 tasks | The good LLM optimizers are local refiners *(abstract)* |
| J. Chen et al. (2610.15738, Oct 2026) | Catalog of 40 edits, not numeric | 28–63% of proposals repeat candidates already evaluated |

On the other side, AgenticBBO-Bench's coding agent beats the best numerical optimizer in four
of five domains, and 2609.03177 finds frontier LLMs effective as batch optimizers. Both give
the LLM more than a prompt: tools, code or batches. No paper tests directly whether the model
remembers BBOB or HPO benchmarks; Sara's agent naming Ackley is an anecdote.

### 2.2 The LLM designs the optimizer before the run: done, at a large evaluation cost

**Verdict.** Many papers do this. They search over optimizer programs on a distribution of
training problems and deploy one frozen design. Recent ones test on held-out instances and
report wins, mostly against weak or self-chosen baselines:
- none deploys against BIPOP-CMA-ES, NGOpt or SMAC;
- design cost is reported as a count of candidates, rarely as evaluations or dollars;
- rankings between design methods flip with the number of seeds and the budget (Oved et al.,
  2609.19799).

A cheaper kind designs once from the problem's description, with no training runs.

| Paper | What is designed | Design cost | Transfer and baselines |
|---|---|---|---|
| LLaMEA (2405.20132) | a whole metaheuristic | ~2.16M evaluations per candidate on BBOB-5D; 9.7×10⁹ in total | — |
| LLaMEA-SAGE (2601.21511, Jan 2026) | a whole optimizer, guided by features of its code | 200 candidates × 10 instances × 5000·d evaluations, ~10⁸ per run | Beats the 2025 MA-BBOB competition winner at 10-D and 20-D, not 5-D; no gain over plain LLaMEA (p = 0.44); no CMA-ES baseline |
| LLaMEA for multi-objective BO (2607.08791, Jul 2026) | whole MOBO algorithms | ~900 candidates over 9 runs | Held-out problems: hypervolume 0.971 vs qParEGO 0.869 |
| HADA (2609.35328, Sep 2026) | a whole MetaBBO project (RL policy, low-level optimizer, state features, training code), edited by a task agent whose prompt a hyper agent rewrites | 100 steps; each trains the policy for 5 epochs and tests it 5 times; tokens not reported | BBOB-20D, 10⁴ evaluations, 16 functions held out from training: 0.967 vs GLEET 0.894 vs CMA-ES 0.834, on a linear normalized score. As written, the search scores candidates on the same test set it reports |
| AgenticBBO "developed optimizers" (2610.12183) | a `strategy.py`: starts from GP-EI, revised 6 times on development tasks, then frozen | 6 revisions | Held out: 0.501, vs 0.451 for a fixed GP and 0.569 for the online agent |
| Landscape-aware LLaMEA (2602.04529) | an optimizer designed on proxies matched to the instance | 150·D real samples for landscape features | The closest of these to per-instance design |
| Code-to-Harness (2609.09468) | a frozen text harness of 197 words | thousands of practice evaluations | — |
| Willemsen et al. (2510.17899, Oct 2025) | optimizers for GPU kernel auto-tuning | — | +72.4% over state-of-the-art auto-tuners *(abstract)* |
| Others | LLaMEA-BO, LLaMEA-HPO, FunBO and EvolCAF (acquisition functions), EoH, ReEvo, FunSearch, AlphaEvolve, BLADE, AutoSG, DyACE, EvoStage, EvoX, lean agentic design (2610.35595) | — | — |
| **Once, from a description** | BBOWP-Bench (2608.02612): a search space and an optimizer, as JSON. Agentic Optimization (Mashak et al., 2611.31275, Nov 2026): reads the problem description and configures and launches MOEAs. LLaMoCo (2403.01131): optimizer code from a description | no design evaluations | Never revised during the run |

**Two corrections to §9:**
- DesignX (2505.17866) is a dual-agent reinforcement-learning designer over a modular
  algorithm space, meta-trained on 10k instances. It is not an LLM.
- ARBO's agent writes each batch of reward candidates itself. It is a proposer (§2.1), not
  an optimizer designer.

### 2.3 The LLM changes the optimizer during the run: done in parts, almost all since September 2026

**Verdict.** Yes, it has been done, and mostly in the last three months. Two papers come
close from opposite sides:
- **OnDesign** writes new optimizer code within a single run, but only one slot of a fixed
  skeleton, and again at every step.
- **HERA** works in blocks like ours and revises its choice from the run's diagnostics, but
  it picks from a menu and writes no code.

Nothing does both. None of the online designers puts domain knowledge into the design, and
none has been run on noisy problems.

| Paper | What the LLM changes | How often | Driven by | Setting and result |
|---|---|---|---|---|
| **OnDesign** (Z. Zhang et al., 2609.25325, 21 Sep 2026) | Python code for one component: an acquisition function, (incumbent, μ, σ) → utility, on a fixed Matérn GP; or an offspring operator in a fixed EA | Every BO evaluation (100 designs per run) or every generation (~50). By our count four LLM calls per design (an analyst, two proposers, an arbiter), plus a guideline refiner every 10 designs | A state report that an LLM writes from fixed types of observation; past designs and their gains are kept, past states are not | Noiseless BBOB and CEC, 10–30-D; 2D+1 Sobol points then 100 evaluations (BO) or 5000 (EA); DeepSeek-V4; 10 runs. Best average rank in every suite; beats FunBO, EoH, ReEvo and LogEI/UCB/JES. No CMA-ES or TuRBO in BO; no LLM cost reported |
| **HERA** (Gao et al., 2609.34281, 28 Sep 2026; Nanjing, the AgenticBBO group) | Chooses one of five high-dimensional BO strategies (vanilla BO, LassoBO, ALEBO-style, Add-GP-UCB, TuRBO); configures or restarts it; sets the block length, 1–50. Four typed tools, no shell, no code | Once per block | The engine's diagnostics (sparsity, subspace, interactions) and task metadata, behind a working hypothesis revised every block | 60–300-D, 100 evaluations, 10 seeds. Matches the best numerical methods on synthetic tasks, has the best mean on 6 of 8 real ones, and beats LLAMBO, Centaur and Sara. Deciding after every evaluation costs ~10× the inference with no consistent gain. Without the diagnostics it uses different strategies, but the final result is similar on most tasks |
| LLM4EO (Liao et al., 2511.16485, Nov 2025) | Operator code (gene selection) in a GA | At the start, then on stagnation | The run's fitness and population statistics | Flexible job-shop scheduling (combinatorial) |
| NextEval (S. Chen et al., 2610.36553, Oct 2026) | Picks derivative-free methods (trust region, poll, geometry repair), their parameters and the budget each gets; the history is shared across switches | Per tool call | The run's history | Low-dimensional DFO; beats DFO baselines |
| STaSBO (Yoon & Li, 2611.19214, Nov 2026) | Kernel, ARD and acquisition, chosen jointly under a plan | Every iteration | Surrogate fit and diagnostics | Best average rank against 11 baselines |
| Sara + lenz (2608.00316) | Reconfigures BoTorch and commits every point. In the bash-only ablation it built its own GP and a full BO loop in bash during the run | Every evaluation | The run and a natural-language prior | The only agent seen writing a whole optimizer mid-run, but only as an ablation, at every point, and less reliable on coupled functions |
| La Agente Óptima (2609.04564) | Writes a campaign program that configures BayBE; expanded the search space from data after 16 observations | When events occur | The run's data and chemistry | The optimizer itself is never rewritten |
| AgenticBBO-Bench handoff (2610.12183) | One switch to a fixed optimizer | Once, after 8–16 evaluations | — | 0.570 vs 0.569 for the online agent |
| Per-iteration configurators | CAKE (kernel grammar), LMABO, AutoEP, LLM-SAEA (2507.02892), Agentic-MatriBO (2610.17832), LLMDE (2609.16846) *(unverified)*; SLLMBO refines HPO search spaces | Every iteration | The run | A menu or grammar |

**Not matches:**
- InstSpecHH (2506.00490) designs heuristics offline for each subclass of instances.
- TTT-Discover (2601.16175) and AlphaEvolve evolve the answer program for one problem, not an
  optimizer for an expensive black box.
- AutoSAT designs SAT heuristics offline.
- AMM (2611.06879) switches optimizers during a run, but with no LLM. It belongs with the
  classical switchers (§4.9).

### 2.4 Domain knowledge built into the optimizer: partly done, never tested with wrong knowledge

**Verdict.** Using knowledge is common. Building it into the optimizer has been done in three
ways:
- compiling context into BO model code (HarBO);
- putting domain insight into the prompt for offline design (Yin et al.);
- writing a design spec from the description (BBOWP, Óptima).

None of the three revises the design from the run's data, and none tests wrong knowledge.
Wrong knowledge has been tested only where it enters as a prior term on a fixed optimizer,
or as context for an agent that proposes points.

| Channel | Papers | Revised from the run's data? | Wrong knowledge tested? |
|---|---|---|---|
| Context for an agent that proposes points | LLAMBO, AgenticBBO's information study, Sara's natural-language prior, HERA's metadata | Implicitly | AgenticBBO: wrong support scores 0.682, against 0.685 with no prior and 0.872 when correct (4 runs). HERA: removing metadata hurts most tasks and helps a few |
| A prior term on a fixed optimizer | πBO, BOPrO, ColaBO, DynaBO, HypBO, CoExBO, LGBO, HapBO (2611.25100), AWCD (KRICT, JCIM 2026; seen only in a press release) | Decay, gate or test | Yes, by design |
| A design spec, not code | BBOWP-Bench (search space, optimizer), Agentic Optimization (MOEA settings), La Agente Óptima (search space), ChemBOMAS, TagBO (2610.14626; relational priors over categories) | Óptima widens the space; the others don't | No |
| Context compiled into BO code | HarBO: latent space, pseudo-data, prior mean, kernel | Only when the outside context changes | Context removed, never corrupted |
| Domain insight in the prompt for offline design | Yin et al., photonics LLaMEA (2503.19742); AutoSG (retrieved literature); wireless kernels (2610.31192) | No: selected over ~100 full runs | Not on purpose, but on the solar-cell task prompts without the insight did better |
| LLM-written models fitted to data (model discovery, not optimization) | LLM-SR (2404.18400), SGA (2405.09783), BMD (2610.25747), the physical SDL testbed (2611.11690; the agent writes analysis code and fits Hill models) | Yes | No |
| White-box contrast: text to model and solver | OptiMUS, ORLM, Chain-of-Experts, "Formalize, Don't Optimize" (2605.12421) | — | The last finds that search "optimizations" the LLM adds, such as unverified bounds, hurt correctness |

### 2.5 What this leaves

The first two are done, and the evidence on proposing points is against it. The third is done
in two halves: OnDesign writes code at every step, and HERA decides from a menu block by
block. What is open there is the combination: whole optimizers written per block from the
agent's own analysis. The fourth is the most open. No paper has an LLM write knowledge into
an optimizer during the run, revise it from the data, and measure what wrong knowledge
costs. Claim 2 (§1) is therefore the stronger claim. Claim 1 now has to be shown against
OnDesign-style and HERA-style arms (§7, E2 and E3).

## 3. The design space

Four questions place every method: when the LLM is called, what it produces, whether
adaptation is online and per instance, and how knowledge enters.

| Family | LLM called | LLM produces | Online, per instance, from run data? | Knowledge enters as | Examples |
|---|---|---|---|---|---|
| Direct proposers | every evaluation | points | yes (history in context) | prompt context | OPRO, LLAMBO (sampler), AgentHPO, Zhang et al. 2023, Coscientist, Frontier-LLM batch optimizers (2609.03177) |
| Per-point coding agents | every evaluation (persistent session) | one point per round; may write analysis code | yes | prompt context (anonymous, semantic, prior) | **AgenticBBO-Bench** (2610.12183), Greedy (2603.27415), AgentHPOBench (2607.29626) |
| LLM as surrogate or filter | every iteration | predictions; accept or reject | yes | text representations | LLAMBO, BO-ICL, LLINBO, LGBO, Reasoning BO, BORA |
| Online configurators of a fixed engine | every iteration or action | acquisition, kernel, bounds, objectives (Sara also commits every point) | yes | natural-language prior picks the opening | **Sara + lenz** (2608.00316), CAKE, LMABO, AutoEP, STaSBO (2611.19214) |
| Online component designers | every evaluation or generation (~4 calls each) | code for one slot of a fixed skeleton: acquisition function or offspring operator | yes, from a state report built on fixed observation types | none | **OnDesign** (2609.25325), LLM4EO (2511.16485, on stagnation) |
| Block-level strategy agents | once per block (agent sets the length) | a choice, configuration or restart from a fixed menu of methods | yes, from the engine's structural diagnostics | metadata informs the opening and the hypothesis | **HERA** (2609.34281), NextEval (2610.36553) |
| Steering a classical optimizer | ~30% of trials | override of CMA-ES's proposal | yes | implicit | Centaur (2603.24647) |
| Compiling context into BO model code | when external context changes | latent space, pseudo-data, GP mean and kernel | no: rewrites follow new context, not run data | the main purpose | **HarBO** (2609.36788) |
| Offline LLM algorithm design | thousands of times, before deployment | whole optimizer or component | no: fixed at deployment | rarely | LLaMEA(-BO, -HPO), FunSearch, EoH, ReEvo, FunBO, EvolCAF, AlphaEvolve, Code-to-Harness, AgenticBBO "developed" |
| One-shot selection from text | once | an optimizer from a pool | no | description | BBOWP-Bench (2608.02612), LLaMoCo, AutoSG |
| Classical selectors and switchers | — | rule or trained policy over a fixed portfolio | online (dynAS, per-run selection, DAC) or before run (ELA, NGOpt) | — | Kerschke & Trautmann; Vermetten et al.; Kostovska et al.; DAC; NGOpt/ABBO; Optuna AutoSampler; GP-Hedge; ABO |
| Knowledge as a prior in BO | — | — | — | prior over x*, regions, preferences | πBO, BOPrO, ColaBO, DynaBO, HypBO, PriorBand, CoExBO |
| **This work** | **once per block** (5–15 calls for 60–1500 evaluations; agent picks block length) | **a whole optimizer, written for this instance, or a list of points** | **yes: designed from scripted diagnoses of this run's data, run without the LLM, redesigned next block** | **a design decision (space, model, transform, region), revisited each block** | — |

The last row's combination is what is new: a whole optimizer, written per block, per
instance, from the run's own data, with few LLM calls. Each piece of it exists somewhere
on its own. The two nearest rows split it: OnDesign writes code but one slot at every
step, and HERA works in blocks but from a menu.

## 4. The closest work, and how it differs

### 4.1 AgenticBBO-Bench (Chen et al., Nanjing, arXiv 2610.12183, 8 Oct 2026)

**What it is.** A Codex agent in an isolated, persistent workspace that "can write code and
build its own task-specific analyses or optimization tools." It is evaluated on 77 tasks
(BBOB, Bayesmark HPO, DBTune, BBOPlace, GuacaMol) with 25–200 new evaluations. Code:
[lamda-bbo/agentic-bbo](https://github.com/lamda-bbo/agentic-bbo).

**How it differs.** The agent submits one candidate per round, so the LLM is called once
per evaluation. Two ablations sit near our design, and both differ from it:
- **Handoff.** After 16 (BBOB) or 8 (HPO) agent evaluations, a fixed TuRBO, GP or local
  search takes over. That scores 0.570 / 0.524 / 0.533, against 0.569 for the fully online
  agent. The handoff is single, at a fixed point, to a fixed optimizer.
- **Developed optimizers.** A `strategy.py` that starts from GP-EI, is revised 6 times
  on development tasks, then frozen.
  They score 0.501 against 0.451 for a fixed GP, and transfer unevenly (one session went
  from 0.607 in development to 0.279 held out).

**Why it matters for us.** Their handoff result is the strongest outside evidence for our
granularity. An agent's decisions plus a numerical optimizer matched the agent proposing
every point. Their information study is the closest knowledge experiment:
- task semantics raise the score from 0.465 to 0.595;
- full domain priors give 0.569 (they help some tasks and hurt others);
- a controlled wrong support with correct geometry scores 0.682, against 0.685 with no
  prior, so the gain vanishes without hurting.

They use only 4 runs per condition.

**Status here.** Their code runs on our six BBOB tasks (`benchmark/agentic_bbo/`), and
the head-to-head is pending.

### 4.2 OnDesign (Z. Zhang, Y. Li, X. Wu, L. Feng, K. C. Tan; arXiv 2609.25325, 21 Sep 2026)

**What it is.** It names and formalizes "online LLM-based algorithm design": the algorithm
is "a state-dependent decision variable", and LLM agents synthesize a new one at each stage
of the target run, with no offline stage. Each stage works like this:
- a State Analyst writes a report from the run's observations, guided by a written
  guideline;
- two Proposers with competing priorities each suggest a design;
- an Arbiter writes the code;
- every 10 stages a Refiner rewrites the guideline from the gains each version earned.

It is evaluated on noiseless BBOB and CEC suites at 10–30-D, for BO (2D+1 Sobol points then
100 evaluations) and for continuous and mixed-variable evolutionary search (5000
evaluations), with DeepSeek-V4 and 10 runs.

**How it differs:**
- **One slot, fixed skeleton.** In BO the code is an acquisition function mapping the
  incumbent and the GP's μ and σ to a utility. The GP (Matérn), its fitting and the
  acquisition maximizer are fixed. In the EAs the code is the offspring operator, and
  selection is fixed. It cannot change the model, the transform, the region or the
  optimizer family.
- **Every step.** It redesigns at every BO evaluation (100 times per run) or every
  generation. By our count that is about 400 LLM calls per 100-evaluation BO run. It
  reports no cost.
- **Fixed observations, short memory.** The analyst interprets fixed types of observation
  (progress, distribution, model, coverage, budget) and writes no analysis code. The
  design history keeps past designs and their gains, not past states.
- **No knowledge, no noise.** No task semantics, no priors, no noisy tasks.
- **Baselines.** It beats LogEI, LogPI, UCB, JES, SETUP-BO, FunBO, and offline EoH, MEoH
  and ReEvo designs. BO has no CMA-ES or TuRBO baseline.

**Why it matters.** It is now the paper a reviewer will name first. It shows that writing
code during the run works, and it takes the word "online". We must show that designing the
whole optimizer per block beats redesigning one slot at every step, at a fraction of the
calls (E3).

### 4.3 HERA (Gao, Xue, Tan, Chen, Qian; Nanjing; arXiv 2609.34281, 28 Sep 2026)

**What it is.** An agent for high-dimensional BO (60–300-D, 100 evaluations), from the same
group as AgenticBBO. Each decision it:
- keeps a working hypothesis about the structure (sparse, low-rank subspace, additive,
  locally regular);
- reads structural diagnostics from its engine, PRISM: variable relevance, subspace,
  interaction grouping, geometry, how credible the surrogate is;
- picks, configures or restarts one of five strategies (vanilla BO, LassoBO, ALEBO-style,
  Add-GP-UCB, TuRBO);
- sets the block length (1–50 evaluations).

PRISM then runs the block without the LLM. After one optional initial point drawn from the
task's semantics, the agent never proposes a point itself.

**How it differs.** It is our architecture with a menu in place of code. The agent acts only
through four typed tools, "not through a shell or a free-form CLI". The diagnostics are fixed
and computed by the engine, and it writes no analysis or optimizer code. Its authors say it
is "bounded by the diagnostics and numerical strategies exposed by PRISM."

**Why it matters for us:**
- **Granularity.** Deciding after every evaluation took about 10× the inference with no
  consistent gain. That is outside support for blocks.
- **Diagnostics.** Removing the structural diagnostics changed which strategies it used,
  but not the final result on most tasks. Diagnostics alone don't make the gain, which
  sharpens the question for our scripted analyses.
- **Metadata.** Removing task metadata hurt most tasks and slightly helped a few.
- **Our nearest menu arm.** E2(a) is now "HERA-style": our agent restricted to choosing
  from a fixed portfolio, block by block.

### 4.4 Sara + lenz (Brunzema et al., Meta, arXiv 2608.00316, Jul–Aug 2026)

**What it is.** An agent drives a BoTorch backend through a command-line tool. Before each
expensive evaluation it may inspect the surrogate, and it can revise the configuration
mid-run: model class, acquisition, active region (bounds), objectives and constraints. A
natural-language prior picks the opening.

**How it differs.** The agent stays in the loop at every evaluation and commits each point
itself, and the engine is always GP-BO. It reconfigures that engine but never writes
another one. Its bash-only ablation (Appendix D.1) is the exception: there the agent built
its own GP and a full BO loop in bash during the run. That ablation converged less reliably
on coupled synthetic functions. That ablation was comparable or faster on reaction yields and LCBench
*(summarized, not read verbatim)*, which is an argument our critics will cite.

**Knowledge.** No test with wrong priors. It warns about benchmark memorization: the agent
named Ackley in every run.

### 4.5 HarBO (Yu et al., HKUST-GZ / UCL, arXiv 2609.36788, 29 Sep 2026)

**What it is.** The LLM compiles task context into BO artefacts: a latent space,
pseudo-initial data, the GP prior mean and kernel, and per-step noise. The artefacts are
"reusable until the epistemic context changes", which is the closest anyone comes to our
"write once, run without the LLM".

**How it differs:**
- A rewrite is triggered by new external knowledge (literature, prior records), not by a
  diagnosis of the run's data. The pseudo-data "are not observations collected during the
  campaign."
- The engine is always GP-UCB, and the numerical parts belong to the harness.

**Why it matters.** It is the strongest prior art for knowledge entering through optimizer
design. But it treats knowledge as fixed until new context arrives, not as a hypothesis
that the data test. It reports that a generic coding harness produced "generic BO
programs" on unfamiliar tasks. Our traces should show we don't (§7, E2).

### 4.6 Online configurators: CAKE (NeurIPS 2025), LMABO (2602.07904), AutoEP (ICLR 2026)

These configure one component online from summaries of the run's data:
- **CAKE** evolves GP kernels in a +/× grammar, with about 5–6 LLM calls per iteration.
- **LMABO** picks the acquisition from 12, at about $0.01 per run.
- **AutoEP** sets metaheuristic hyperparameters from landscape features.

None switches optimizer family, and all call the LLM every iteration.

### 4.7 Centaur (Ferreira et al., arXiv 2603.24647, Mar–Apr 2026)

The study's comparison tuned 14 hyperparameters of a 50M-parameter GPT. In that fixed
space, classical methods beat pure-LLM optimizers: TPE 0.9768, SMAC 0.9778 and CMA-ES
0.9785, against 0.9814 for the best agent. LLMs "struggle to track optimization state
across trials." Centaur gives CMA-ES's state to the LLM on about 30% of trials and is best
(0.9739 with Claude Opus 4.6). It concludes that LLMs are "a complement to classical
optimizers, not a replacement".

This supports our design: our optimizers hold the state, and the LLM decides what they
should be. But here the optimizer is always CMA-ES.

### 4.8 Offline LLM algorithm design (LLaMEA, LLaMEA-BO, FunBO, EvolCAF, Code-to-Harness, BLADE)

These search over optimizer programs by running them many times on a training
distribution, then deploy one fixed program. The design cost is the gap:
- **LLaMEA:** about 2.16M evaluations to score one candidate on BBOB-5D, 9.7×10⁹ in total.
- **LLaMEA-BO:** about 3×10⁵ per run *(our arithmetic)*.
- **Code-to-Harness:** thousands of practice evaluations on 8-D quadratics, distilled into
  a 197-word text harness that is frozen at test.

Our setting has one problem and 60–1500 evaluations, so offline design is not available.
The landscape-aware LLaMEA (2602.04529) comes closest to per-instance design. It spends
150·D real samples on ELA and designs offline on GP proxies matched to them.

### 4.9 Classical adaptive selection

The strongest classical argument against us is that every piece of "look at the data and
switch optimizers" exists without an LLM:
- **Per-run selection with warm starts and no extra evaluations:** Kostovska et al. 2022;
  Vermetten et al. 2023.
- **Switch-point prediction:** Schröder et al. 2022. One switch beats the best static
  algorithm on 48/120 instances, and the warm start is "crucial".
- **Online portfolios inside BO:** GP-Hedge, Entropy Search Portfolio, and ABO's model
  search over a kernel grammar.
- **Hand-written wizards:** NGOpt/ABBO, which chains solvers (CMA→Powell); Optuna
  AutoSampler (GP below 250 trials, then a warm-started CMA-ES).
- **Learned in-run policies:** DAC, RL-DAS.
- **Statistical global-to-local handoffs:** BLOSSOM.

The dynamic-selection literature also finds the gains of switching noisy and hard to
realize.

What still separates us is four things:
- **Action space:** the agent can write an optimizer no portfolio contains.
- **Analysis space:** it can run any diagnostic, not a fixed feature vector.
- **No offline training:** trained selectors show transfer gaps; Kostovska's selector, for
  example, drops on Nevergrad's YABBOB.
- **Warm start in its own code.**

Each must be shown, not asserted (§7, E2).

Two corrections to the old plan (`docs/plan/02`, since deleted):
- arXiv 2509.25592 is a survey (Kimiaei & Kungurtsev 2025), not ABBO. ABBO is Meunier et
  al., arXiv 2010.04542, shipped as NGOpt8.
- The Polymorphic Metaheuristic Framework (2505.13808) is an LLM/RAG selector over seven
  metaheuristics, tested on one CEC function. It is closer prior art than the plan
  assumed, but weak.

### 4.10 Knowledge in BO

The channels by which knowledge enters, and how each handles wrong knowledge:

| Channel | Methods | Handling wrong knowledge |
|---|---|---|
| Prior over x* | πBO, BOPrO, ColaBO, AuxBO, PriorBand | decay over iterations, or a Bayesian reweighting |
| Priors with explicit rejection tests | DynaBO (2511.02570), LLINBO-Justify, CALIPER, AWCD | gates and tests |
| Hypothesis regions as soft constraints | HypBO (IJCAI 2024) | a bandit that deselects regions that stop improving |
| Guaranteed no-harm preferences | CoExBO | converges to vanilla BO |
| Descriptors and features | Gryffin; FABO (Chem. Sci. 2025) | Gryffin's dynamic mode learns a descriptor transform; FABO reselects features every cycle |
| LLM agents that design the search space | La Agente Óptima (2609.04564), Sara, ChemBOMAS | not tested with wrong knowledge |

**What none of them do.** Nearly all of these layer knowledge on an unchanged optimizer,
and robustness is designed in advance as decay, a gate or a bound. The agents that design
from knowledge never test it against wrong knowledge. A cautionary case is "When Less is
More" (2511.16230): expert features made BO fail until humans removed them after the fact.
That is exactly the diagnosis our agent is meant to make itself, from the data.

## 5. Which version of the story is defensible

| Version | Defensible? | Why |
|---|---|---|
| "An agent that optimizes black boxes" | No | AgenticBBO, Sara, AgentHPO, LLAMBO, Greedy |
| "An agent that writes code while optimizing" | No | AgenticBBO's agent writes analysis and tools; HarBO writes BO model code; Sara's bash ablation writes loops |
| "An agent that switches optimizers from data" | No | HERA and NextEval do it block by block with an LLM; classical per-run switching exists; PMF uses an LLM selector |
| "An LLM that rewrites the optimizer during the run" / "online algorithm design" | No | OnDesign (one slot, every step), LLM4EO (operators, on stagnation) |
| "Domain knowledge helps" | No | πBO onwards; AgenticBBO's information study; Sara; HERA's metadata; ChemBOMAS |
| **"The LLM designs the whole optimizer per block, per instance, from its own analysis of the run's data"** | **Yes, if shown** | OnDesign writes one slot at every step from a fixed state report; HERA works per block but from a menu (§2.3) |
| **"Knowledge enters through the design and is revised when the data contradict it"** | **Yes, if shown; the most open** | HarBO, Yin et al., Óptima and BBOWP design from knowledge but never revise it from data or test wrong knowledge (§2.4) |

## 6. What we have now

| Evidence | Where | What it shows | Weak spot |
|---|---|---|---|
| Six BBOB tasks, each built on one method's failure mode; Opus high, 5–6 seeds | Figure 2, `clean_runs/opus_high` | Best or tied on three tasks (ill-conditioned noisy −4.0 vs CMA-ES −2.8; plateaus; few-evals 10-D −8.0 vs COBYLA −6.1), close on noise-dominated (−3.2 vs Shiwa −3.3); lowest mean regret ratio (1.46 vs Bandit 3.09) | Loses clearly on ill-conditioned (−0.6 vs CMA-ES −6.6, bimodal over seeds) and unstructured 2-D (0.0 vs GP-BO −2.4) |
| Counterfactual replay of each decision | Figures 3 and 4b, `aobench.counterfactual` | What each decision bought, on the same noise draws | One campaign each; noisy tasks need many draws |
| Grey vs black box on real discovery pools | Figure 4, `benchmark/graybox/` | Variable descriptions speed up reaching a top-1% candidate on four tasks | Run in collaborators' repository; 2–3 seeds; final regret saturates; no wrong-knowledge condition |
| Cost | `clean_runs/*/README.md` | $0.8–3.8 per Opus campaign, 4–16 calls for 60–1500 evaluations | No same-model per-point agent to compare against yet |

## 7. Experiments the niche needs

Ranked by how much each one decides the paper.

**E1. Granularity: the head-to-head with a per-point agent (claim 1).**
- *Arms:* AgenticBBO-Bench's agent and ours, with the same model, budgets and seeds, on our
  six tasks and a subset of theirs (BBOB plus Bayesmark HPO).
- *Report:* score, LLM calls, tokens, dollars and wall time.
- *Prediction:* we match or beat it at budgets of 100 or more and on high-precision tasks,
  with 10–100× fewer calls.
- *Status:* adapter done; their agent needs Docker and a model endpoint.

**E2. Writing code vs choosing from a menu (claim 1).** Three arms isolate what writing the
optimizer adds:
- *(a)* Our agent, restricted to choosing, configuring and restarting from a fixed
  portfolio block by block, with the same diagnostics. This is HERA's design, and an LLM
  selector as in PMF and BBOWP.
- *(b)* Classical selectors: NGOpt, Optuna AutoSampler, the bandit (already a baseline), and
  a trained per-run switcher with warm start (Kostovska/Vermetten style; pflacco).
- *(c)* A virtual-best switch oracle.
- *Report also:* cases where the written optimizer is outside every portfolio and wins,
  read from the traces.

**E3. Online redesign from data vs a design fixed up front (claim 1).**
- *(a)* One-shot design from the problem statement only (BBOWP-like).
- *(b)* Design frozen after block 1.
- *(c)* No diagnostic scripts allowed: the agent sees a fixed state report instead.
- *(d)* OnDesign-style: redesign only the acquisition function or the operator, at every
  evaluation, inside a fixed skeleton. Count the calls of each arm.
- Together these say whether diagnosis and redesign, not the first choice, carry the
  result, and whether the whole optimizer per block beats one slot per step.

**E4. Knowledge channels (claim 2).**
- *Conditions:* the same task under none, semantic, correct, partly wrong and misleading
  knowledge. Kinds of misleading knowledge: a decoy active subset, a reversed trend, a
  wrong optimum region, a false claim of low dimension.
- *Competitors:* πBO, DynaBO and HypBO given the same knowledge as a prior; AgenticBBO's
  prompt-only agent; our agent told to use knowledge only as a πBO prior.
- *Report:* the gain from correct knowledge, the cost of misleading knowledge (mean and
  worst case over at least 10 seeds), and the block at which the agent drops the
  knowledge, read from its code.

**E5. Attribution.** Counterfactual replay on more campaigns and many noise draws, to show
that the decisions themselves cause the gains.

**E6. Robustness, reported as both mean and worst case.**
- *Already have:* the failure-mode suite.
- *Add:* AgenticBBO's BBOB set as an outside suite we did not design.

## 8. Risks a reviewer will raise

- **Memorization.** BBOB functions and famous HPO datasets are in pretraining data. Sara's
  agent named Ackley in every run. Our tasks withhold identity and use shifted, rotated
  instances, but we should test it, e.g. by asking the agent to name the function.
- **Evaluations spent on analysis.** Replicates and probes count against the budget, as
  ELA's samples do in Kerschke & Trautmann. We already charge them, and should say so.
- **The two losses.** Ill-conditioned and unstructured 2-D show the agent can commit to
  the wrong design. A good paper explains these from the traces rather than hiding them.
- **Cost.** Report it next to every score, against the per-point agent, with the same
  model.
- **Concurrency.** AgenticBBO (Oct 2026), HERA (Sep 2026), OnDesign (Sep 2026), HarBO
  (Sep 2026), Code-to-Harness (Sep 2026) and Sara (Aug 2026) are all recent. If this
  work's history in its seed repository predates them, say it is concurrent.
- **"This is OnDesign plus HERA."** The likeliest summary rejection. Answer it with E2 and
  E3, and with the two things neither has: noisy tasks and knowledge.

## 9. References

**LLMs and agents in the loop:**
- OPRO, Yang et al., ICLR 2024 — https://arxiv.org/abs/2309.03409
- Zhang et al., "Using LLMs for HPO", 2023 — https://arxiv.org/abs/2312.04528
- LLAMBO, Liu et al., ICLR 2024 — https://arxiv.org/abs/2402.03921
- AgentHPO, Liu et al., CPAL 2025 — https://arxiv.org/abs/2402.01881
- SLLMBO — https://arxiv.org/abs/2410.20302
- Centaur, Ferreira et al. 2026 — https://arxiv.org/abs/2603.24647
- Greedy Is a Strong Default, Li 2026 — https://arxiv.org/abs/2603.27415
- AgentHPOBench, Huai et al. 2026 — https://arxiv.org/abs/2607.29626
- AgenticBBO-Bench, Chen et al. 2026 — https://arxiv.org/abs/2610.12183
- Sara + lenz, Brunzema et al. 2026 — https://arxiv.org/abs/2608.00316
- BBOWP-Bench, NeurIPS 2026 — https://arxiv.org/abs/2608.02612
- LMABO — https://arxiv.org/abs/2602.07904
- CAKE, NeurIPS 2025 — https://arxiv.org/abs/2509.17998
- BORA — https://arxiv.org/abs/2501.16224
- Reasoning BO — https://arxiv.org/abs/2505.12833
- LLINBO — https://arxiv.org/abs/2505.14756
- LGBO, ICLR 2026 — https://arxiv.org/abs/2605.17976
- HarBO, Yu et al. 2026 — https://arxiv.org/abs/2609.36788
- ChemBOMAS — https://arxiv.org/abs/2509.08736
- BO-ICL — https://arxiv.org/abs/2304.05341
- Coscientist, Nature 2023 — https://arxiv.org/abs/2304.05332
- Frontier LLMs are effective batch optimizers — https://arxiv.org/abs/2609.03177
- Exploring the True Potential of LLMs for optimization — https://arxiv.org/abs/2404.06290
- AutoEP, ICLR 2026 — https://arxiv.org/abs/2509.23189

**LLM algorithm design:**
- EoH — https://arxiv.org/abs/2401.02051
- ReEvo — https://arxiv.org/abs/2402.01145
- AlphaEvolve — https://arxiv.org/abs/2506.13131
- LLaMEA — https://arxiv.org/abs/2405.20132
- LLaMEA-HPO — https://arxiv.org/abs/2410.16309
- LLaMEA-BO — https://arxiv.org/abs/2505.21034
- BLADE — https://arxiv.org/abs/2504.20183
- Code Evolution Graphs — https://arxiv.org/abs/2503.16668
- FunBO — https://arxiv.org/abs/2406.04824
- EvolCAF — https://arxiv.org/abs/2404.16906
- DesignX — https://arxiv.org/abs/2505.17866 *(reinforcement learning, not an LLM; §2.2)*
- LLaMoCo — https://arxiv.org/abs/2403.01131
- Landscape-aware LLaMEA — https://arxiv.org/abs/2602.04529
- AutoSG — https://arxiv.org/abs/2605.25658
- EvoStage — https://arxiv.org/abs/2603.07970
- DyACE — https://arxiv.org/abs/2603.13344
- EvoX — https://arxiv.org/abs/2602.23413
- ARBO — https://arxiv.org/abs/2609.32394 *(a proposer, not a designer; §2.2)*
- Code-to-Harness — https://arxiv.org/abs/2609.09468
- Lean agentic design — https://arxiv.org/abs/2610.35595
- FunSearch, Nature 2023 *(not read: paywalled)*

**Classical adaptive selection:**
- Kerschke & Trautmann 2019 — https://arxiv.org/abs/1711.08921
- dynAS — https://arxiv.org/abs/2006.06586
- Schröder et al. 2022 — https://arxiv.org/abs/2204.06539
- Kostovska et al. 2022 — https://arxiv.org/abs/2204.09483
- Vermetten et al. 2023 — https://arxiv.org/abs/2302.09075
- RL-DAS — https://arxiv.org/abs/2403.02131
- DAC survey — https://arxiv.org/abs/2205.13881
- Shiwa — https://arxiv.org/abs/2004.14014
- ABBO/NGOpt — https://arxiv.org/abs/2010.04542
- HEBO — https://arxiv.org/abs/2012.03826
- GP-Hedge — https://arxiv.org/abs/1009.5419
- ESP — https://arxiv.org/abs/1406.4625
- ABO, NeurIPS 2018
- BOOST — https://arxiv.org/abs/2508.02332
- TuRBO — https://arxiv.org/abs/1910.01739
- BLOSSOM — https://arxiv.org/abs/1805.08610
- OptFormer — https://arxiv.org/abs/2205.13320
- MetaBBO survey — https://arxiv.org/abs/2411.00625
- Greedy restart schedules — https://arxiv.org/abs/2504.11440
- Sequential portfolios — https://arxiv.org/abs/2601.16896
- PMF — https://arxiv.org/abs/2505.13808
- Kimiaei & Kungurtsev survey — https://arxiv.org/abs/2509.25592

**Knowledge in BO:**
- πBO — https://arxiv.org/abs/2204.11051
- BOPrO — https://arxiv.org/abs/2006.14608
- PriorBand — https://arxiv.org/abs/2306.12370
- ColaBO — https://arxiv.org/abs/2311.14645
- DynaBO — https://arxiv.org/abs/2511.02570
- HypBO — https://arxiv.org/abs/2308.11787
- CoExBO — https://arxiv.org/abs/2310.17273
- Savage & del Rio Chanona — https://arxiv.org/abs/2404.10949
- "When Less is More" — https://arxiv.org/abs/2511.16230
- Patel et al. — https://arxiv.org/abs/2504.08874
- CALIPER — https://arxiv.org/abs/2606.01730
- AuxBO — https://arxiv.org/abs/2609.19437
- Gryffin — https://arxiv.org/abs/2003.12127
- FABO, Chem. Sci. 2025 — PMC11851078
- Composite-function BO, ICML 2019 — proceedings.mlr.press/v97/astudillo19a
- La Agente Óptima — https://arxiv.org/abs/2609.04564
- PABLO — https://arxiv.org/abs/2601.22382
- Ara — https://arxiv.org/abs/2603.05188
- AutoElicit, ICML 2025 *(unverified)*
- PhysBO, NeurIPS 2026 *(abstract only)*

**Added in the second search (2026-11-30):**
- Changing the optimizer during the run:
  - OnDesign, Z. Zhang et al. 2026 — https://arxiv.org/abs/2609.25325
  - HERA, Gao et al. 2026 — https://arxiv.org/abs/2609.34281
  - LLM4EO, Liao et al. 2025 — https://arxiv.org/abs/2511.16485
  - NextEval, S. Chen et al. 2026 — https://arxiv.org/abs/2610.36553
  - STaSBO, Yoon & Li 2026 — https://arxiv.org/abs/2611.19214
  - LLM-SAEA, Xie et al. 2025 — https://arxiv.org/abs/2507.02892
  - Agentic-MatriBO, Zeng et al. 2026 — https://arxiv.org/abs/2610.17832
  - LLMDE, Chai et al. 2026 — https://arxiv.org/abs/2609.16846 *(unverified)*
  - AMM (no LLM) — https://arxiv.org/abs/2611.06879 *(unverified)*
  - InstSpecHH — https://arxiv.org/abs/2506.00490
  - TTT-Discover — https://arxiv.org/abs/2601.16175
- Evidence on LLMs proposing points:
  - Redko et al., "Prior Knowledge or Search?" 2026 — https://arxiv.org/abs/2605.19782
  - Y. Zhang et al., survey with experiment, 2025–26 — https://arxiv.org/abs/2509.08269
  - Rodrigues, "When Is an LLM Worth It for HPO?" 2026 — https://arxiv.org/abs/2606.21641
  - Rychert et al., LLAMBO reproduction, 2025 — https://arxiv.org/abs/2511.18891
  - X. Zhang et al., trajectory analysis, 2026 — https://arxiv.org/abs/2604.19440
  - J. Chen et al., "Visible but Not Avoided" 2026 — https://arxiv.org/abs/2610.15738
  - EvoLLM, Lange et al. 2024 — https://arxiv.org/abs/2402.18381
  - LEO — https://arxiv.org/abs/2403.02054
  - MOEA/D-LLM — https://arxiv.org/abs/2310.12541
- Designing the optimizer before the run:
  - LLaMEA-SAGE, van Stein et al. 2026 — https://arxiv.org/abs/2601.21511
  - LLaMEA for multi-objective BO, Laskaris et al. 2026 — https://arxiv.org/abs/2607.08791
  - HADA, Yu et al. 2026 — https://arxiv.org/abs/2609.35328
  - Willemsen et al., auto-tuning optimizers, 2025 — https://arxiv.org/abs/2510.17899
  - Oved et al., "Evolution or Illusion?" 2026 — https://arxiv.org/abs/2609.19799
  - Agentic Optimization, Mashak et al. 2026 — https://arxiv.org/abs/2611.31275
- Knowledge built into the optimizer:
  - Yin et al., photonics LLaMEA, 2025 — https://arxiv.org/abs/2503.19742
  - HapBO, Giroux et al. 2026 — https://arxiv.org/abs/2611.25100
  - TagBO, Yuan et al. 2026 — https://arxiv.org/abs/2610.14626
  - Wireless digital-twin kernels, Sun et al. 2026 — https://arxiv.org/abs/2610.31192
  - BMD, Yuh et al. 2026 — https://arxiv.org/abs/2610.25747
  - Physical SDL testbed, Qin et al. 2026 — https://arxiv.org/abs/2611.11690
  - LLM-SR, ICLR 2025 — https://arxiv.org/abs/2404.18400
  - SGA, ICML 2024 — https://arxiv.org/abs/2405.09783
  - OptiMUS — https://arxiv.org/abs/2402.10172
  - ORLM — https://arxiv.org/abs/2405.17743
  - "Formalize, Don't Optimize", Wang et al. 2026 — https://arxiv.org/abs/2605.12421
  - AWCD (KRICT), JCIM 2026, DOI 10.1021/acs.jcim.6c00976 *(seen only in a press release)*
