# Contextual Bandit E-Commerce Simulation

A configurable, end-to-end simulation of a **Contextual Bandit** deployed in an e-commerce setting, powered by [Vowpal Wabbit](https://vowpalwabbit.org/). Synthetic users browse a Markov-chain session model, receive product-category recommendations chosen by the bandit, and generate binary click rewards. The bandit learns online from every interaction.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Components](#components)
  - [config/scenario.yaml](#configscenarioyaml)
  - [simulator/user\_generator.py](#simulatoruser_generatorpy)
  - [simulator/session\_simulator.py](#simulatorsession_simulatorpy)
  - [simulator/reward\_model.py](#simulatorreward_modelpy)
  - [simulator/event\_generator.py](#simulatorevent_generatorpy)
  - [bandit/action\_space.py](#banditaction_spacepy)
  - [bandit/vw\_client.py](#banditvw_clientpy)
  - [pipeline/context\_builder.py](#pipelinecontext_builderpy)
  - [pipeline/training\_logger.py](#pipelinetraining_loggerpy)
  - [evaluation/metrics.py](#evaluationmetricspy)
  - [run\_simulation.py](#run_simulationpy)
- [Evaluation Metrics](#evaluation-metrics)
- [Exploration Strategies](#exploration-strategies)
- [Results](#results)
- [Quick Start](#quick-start)
- [Configuration Reference](#configuration-reference)

---

## Overview

```
User context (segment, device, location, session state)
        │
        ▼
  VW cb_explore_adf  ──►  chosen action (product category)
        │
        ▼
  Reward model (affinity matrix + Bernoulli noise)
        │
        ▼
  Online learning (cost = −reward fed back to VW)
        │
        ▼
  Metrics: CTR · cumulative reward · pseudo-regret
```

The simulation runs `num_users × sessions_per_user` episodes. At each **decision point** (category or product page) the bandit selects a recommendation, observes a binary click reward, and immediately updates its weights — full online learning with no offline batch phase.

---

## Project Structure

```
bandits_deployment/
├── config/
│   └── scenario.yaml           ← single source of truth for all parameters
├── simulator/
│   ├── user_generator.py       ← synthetic user population
│   ├── session_simulator.py    ← Markov-chain browsing sessions
│   ├── event_generator.py      ← structured event emission
│   └── reward_model.py         ← affinity matrix + Bernoulli reward
├── bandit/
│   ├── action_space.py         ← action catalogue & VW feature strings
│   └── vw_client.py            ← Vowpal Wabbit CB-ADF wrapper
├── pipeline/
│   ├── context_builder.py      ← shared context → VW format
│   └── training_logger.py      ← optional VW dataset logger
├── evaluation/
│   └── metrics.py              ← CTR, regret, per-action stats
├── docs/
│   ├── convergence_plot.png    ← single-strategy convergence
│   └── strategy_comparison.png ← ε-greedy vs Cover vs Softmax
├── run_simulation.py           ← CLI entry point
└── pyproject.toml
```

---

## Components

### `config/scenario.yaml`

Single source of truth for every tunable parameter. Sections:

| Section | What it controls |
|---|---|
| `simulation` | Number of users, sessions per user, session-length distribution |
| `user_segments` | Segment weights, device/location priors, purchase propensity |
| `product_catalog` | Category names, item counts, price distributions |
| `actions` | Recommendation actions (one per category) |
| `reward_model` | Affinity matrix, Gaussian noise std |
| `bandit` | Exploration strategy and hyperparameters, VW loss function |
| `session` | Markov transition probabilities, decision states |
| `output` | File paths, VW log toggle |

Config is validated at startup: segment weights must sum to 1.0, the number of actions must match `bandit.num_actions`, and affinity matrix keys must cover all segments and action ids.

---

### `simulator/user_generator.py`

Generates a synthetic population of frozen `User` dataclass instances.

**`User`** fields: `user_id`, `segment`, `device`, `location`, `purchase_propensity`, `vw_feature_str`

**`UserGenerator.generate_population(n)`** samples each user's segment from the configured weight vector, then samples `device` and `location` from that segment's conditional distributions. The resulting `vw_feature_str` is pre-rendered as:

```
|user segment=tech_shoppers device=mobile location=urban
```

Three segments are defined out of the box:

| Segment | Weight | Purchase propensity | Strongest affinity |
|---|---|---|---|
| `tech_shoppers` | 30% | 0.25 | electronics (0.65) |
| `bargain_hunters` | 40% | 0.15 | clothing (0.40) |
| `casual_browsers` | 30% | 0.05 | books (0.22) |

---

### `simulator/session_simulator.py`

Simulates a single browsing session as a discrete-time **Markov chain** over six page states.

**States and transitions (default config):**

```
home ──0.65──► category ──0.60──► product ──0.25──► cart ──0.45──► purchase
 │               │   │              │   │              │
 └──0.35──►exit  └───┘ (back/exit)  └───┘ (back/exit)  └──0.25──►exit
```

**`SessionState`** tracks: `current_page`, `pages_viewed`, `products_viewed`, `cart_size`, `purchased`, and a list of raw `events`.

Session length is clamped-Poisson (default mean=6, min=2, max=15). Decision points — the pages where the bandit is invoked — are `category` and `product`.

---

### `simulator/reward_model.py`

Implements the ground-truth reward distribution used to evaluate chosen actions.

**Affinity matrix** (excerpt):

| Action | tech_shoppers | bargain_hunters | casual_browsers |
|---|---|---|---|
| recommend_electronics | **0.65** | 0.20 | 0.10 |
| recommend_clothing | 0.10 | **0.40** | 0.18 |
| recommend_home | 0.15 | 0.35 | 0.12 |
| recommend_books | 0.20 | 0.30 | **0.22** |
| recommend_sports | 0.12 | 0.25 | 0.08 |

`sample_reward(segment, action_id)` adds `N(0, 0.02)` noise to the affinity probability and draws a `Bernoulli` — the binary click signal. `expected_reward()` returns the noiseless affinity for oracle/regret calculations.

---

### `simulator/event_generator.py`

Emits structured event dictionaries with a `uuid4` event id and UTC ISO-8601 timestamp. Three event types:

| Method | Event type | Key fields |
|---|---|---|
| `emit_session_start` | `session_start` | segment, device, location |
| `emit_recommendation_shown` | `recommendation_shown` | action_id, action_prob, current_page |
| `emit_reward` | `reward` | action_id, reward |

All events carry `session_id` and `user_id` for join-ability.

---

### `bandit/action_space.py`

Manages the catalogue of available recommendation actions.

**`Action`** (frozen dataclass): `index` (0-based), `action_id`, `category`, `display_name`, `vw_feature_str`

`ActionSpace` validates that the number of configured actions matches `bandit.num_actions` and provides O(1) lookups by index and by action id. Each action's VW feature string is pre-rendered:

```
|action category=electronics
```

---

### `bandit/vw_client.py`

Thin wrapper around `vowpalwabbit.Workspace` using the **CB-ADF** (Contextual Bandit with Action-Dependent Features) multiline format.

**Prediction** (`predict(shared_context) → (index, prob)`):
1. Builds a multiline example: one shared context line + one unlabelled feature line per action.
2. Calls `vw.predict()`, receives a PMF over all actions.
3. Returns the argmax action index and its probability.

**Learning** (`learn(shared_context, action_index, probability, reward)`):
1. Converts reward to cost: `cost = −reward`.
2. Builds a labelled multiline example: only the chosen action line carries the `cost:prob` label; all other action lines are unlabelled.
3. Calls `vw.learn()` for a single online update.

**VW args by strategy:**

| Strategy | VW flags |
|---|---|
| `epsilon_greedy` | `--cb_explore_adf --epsilon E --cb_type ips` |
| `softmax` | `--cb_explore_adf --softmax --lambda L --cb_type ips` |
| `cover` | `--cb_explore_adf --cover C --cb_type ips` |

---

### `pipeline/context_builder.py`

Converts a `(User, SessionState)` pair into a VW-formatted shared context string.

Numeric features are **bucketed into categorical indicators** to avoid scale sensitivity:

| Feature | Buckets |
|---|---|
| `pages_viewed` | `0`, `1`, `2`, `3`, `4`, `5plus` |
| `cart_size` | `0`, `1`, `2`, `3plus` |
| `current_page` | raw state name |

Output format:
```
shared |user segment=bargain_hunters device=mobile location=urban |session pages_viewed=2 cart_size=0 current_page=category
```

---

### `pipeline/training_logger.py`

Optionally writes every CB-ADF training example to a text file (`vw_training.log`) as a valid offline VW dataset. Enabled via `output.log_vw_data: true` in config.

The log is replayable for offline analysis:
```bash
vw --cb_explore_adf -d vw_training.log --quiet
```

File handle is flushed every 1,000 examples to balance throughput and durability.

---

### `evaluation/metrics.py`

`MetricsTracker` accumulates all performance statistics during the simulation.

See [Evaluation Metrics](#evaluation-metrics) for full details.

---

### `run_simulation.py`

CLI entry point. Wires all components together and runs the main loop.

```
usage: run_simulation.py [-h] [--config PATH] [--episodes N] [--seed INT] [--output PATH]
```

| Flag | Default | Description |
|---|---|---|
| `--config` | `config/scenario.yaml` | YAML config path |
| `--episodes N` | `num_users × sessions_per_user` | Override total episodes |
| `--seed INT` | from config | Override random seed |
| `--output PATH` | from config | Override results JSON path |

**Main loop (simplified):**
```python
for user in users:
    for session_idx in range(sessions_per_user):
        session_state = session_sim.simulate(user, session_idx)
        for event in session_state.events:
            if not session_sim.is_decision_point(event["page"]):
                continue
            shared_ctx = ctx_builder.build_shared_context(user, session_state)
            action_index, prob = vw.predict(shared_ctx)
            reward = reward_model.sample_reward(user.segment, action.action_id)
            vw.learn(shared_ctx, action_index, prob, reward)
            metrics.update(step, user.segment, action.action_id, reward)
```

Outputs three files: `simulation_results.json`, `metrics_per_step.csv`, `vw_training.log`.

---

## Evaluation Metrics

All metrics are computed in `evaluation/metrics.py` and exported to `metrics_per_step.csv`.

### Click-Through Rate (CTR)

Binary reward averaged over a rolling 100-step window:

$$\text{CTR}_{t} = \frac{1}{\min(t,100)} \sum_{i=t-99}^{t} r_i$$

Tracks whether the bandit is increasingly selecting actions that users click. Rising CTR is the primary convergence signal.

### Cumulative Reward

Running total of binary rewards across all decision steps:

$$R_T = \sum_{t=1}^{T} r_t$$

### Cumulative Pseudo-Regret

Measures the total opportunity cost of the bandit's choices versus the oracle (best action in hindsight per segment, using noiseless affinities):

$$\text{CumRegret}_T = \sum_{t=1}^{T} \left[ \mu^*(\sigma_t) - \mu(\sigma_t, a_t) \right]$$

Where:
- $\mu^*(\sigma_t) = \max_{a} \text{affinity}(\sigma_t, a)$ — oracle expected reward for the user's segment
- $\mu(\sigma_t, a_t)$ — expected reward of the chosen action
- $\sigma_t$ — user segment at step $t$

Lower regret growth rate indicates the bandit is learning to choose near-optimal actions. A diminishing slope in regret over time is the convergence criterion.

### Average Regret per Step

$$\bar{\delta} = \frac{\text{CumRegret}_T}{T}$$

Summarises overall policy quality as a single number regardless of run length.

### Per-Action Statistics

For each action: total selection count, total reward, and empirical CTR. Used to diagnose under- or over-exploration of specific actions.

### Oracle Total Reward

The theoretical maximum reward achievable by always selecting the best action for each user's segment (noiseless). Used as the upper bound for assessing how close the bandit gets to optimal:

$$R^*_T = \sum_{t=1}^{T} \mu^*(\sigma_t)$$

---

## Exploration Strategies

Three strategies are supported via `bandit.exploration.strategy` in config:

### Epsilon-Greedy (`epsilon_greedy`)
With probability `ε` selects a uniformly random action; otherwise exploits the current best estimate. Simple, fast to converge in the exploitation phase, but incurs constant linear regret due to the fixed exploration floor.

### Cover (`cover`)
Trains an ensemble of `cover_size` policies with diversity-promoting regularisation. Each policy is incentivised to explore regions not covered by the others. Achieves lower total regret than ε-greedy over the full run by spreading exploration more efficiently.

### Softmax (`softmax`)
Selects actions proportionally to `exp(score / λ)`. Lower `λ` concentrates probability on the highest-scoring action (more exploitation); higher `λ` spreads probability more uniformly (more exploration). With the default `λ=0.5` this strategy over-exploits early noisy estimates and underperforms.

---

## Results

### Single-run Convergence (ε-greedy, seed=42)

![Convergence plot](docs/convergence_plot.png)

- **Rolling CTR** rises from ~22% to ~31% over 7,225 decision steps.
- **Cumulative regret** grows at a roughly constant slope — expected for ε-greedy with fixed ε.
- **Action shares** shift over time as the model learns segment-conditional preferences.

### Strategy Comparison (seed=42, 500 users × 10 sessions)

![Strategy comparison](docs/strategy_comparison.png)

| Strategy | Overall CTR | Last-500 CTR | Cum Regret | Total Reward |
|---|---|---|---|---|
| **Cover (size=5)** | **26.2%** | 24.6% | **1153.7** | **1897** |
| ε-greedy (ε=0.15) | 25.8% | **31.0%** | 1186.2 | 1862 |
| Softmax (λ=0.5) | 24.2% | 21.1% | 1306.0 | 1745 |

- **Cover** achieves the highest total reward and lowest cumulative regret over the full run.
- **ε-greedy** converges fastest in the final phase, reaching the highest late-run CTR.
- **Softmax** (λ=0.5) underperforms — the temperature over-concentrates on noisy early estimates before enough signal is collected.

### Softmax λ Sweep

![Softmax lambda comparison](docs/softmax_lambda_comparison.png)

| Strategy | Overall CTR | Last-500 CTR | Cum Regret | Total Reward |
|---|---|---|---|---|
| **Cover (size=5)** | **26.2%** | 24.6% | **1154** | **1897** |
| ε-greedy (ε=0.15) | 25.8% | **31.0%** | 1186 | 1862 |
| Softmax **λ=5.0** | 24.7% | 23.4% | 1259 | 1791 |
| Softmax λ=0.5 | 24.2% | 21.1% | 1306 | 1745 |
| Softmax λ=1.0 | 23.4% | 26.5% | 1337 | 1695 |
| Softmax λ=10.0 | 22.1% | 18.0% | 1448 | 1597 |

- **λ=5.0 is the sweet spot** — best CTR and regret among all softmax variants.
- Too low (λ=0.5) over-exploits noisy early estimates; too high (λ=10.0) explores so uniformly it barely learns.
- Even the best softmax (λ=5.0) trails Cover and ε-greedy, suggesting IPS-weighted updates interact better with discrete epsilon/cover exploration than with temperature scaling.

---

## Quick Start

```bash
# Install dependencies
uv sync

# Smoke test (fast, 50 episodes)
uv run python run_simulation.py --episodes 50 --seed 0 --output /tmp/smoke.json

# Full run (default config)
uv run python run_simulation.py --seed 42 --output simulation_results.json

# Run with cover strategy
# Edit config/scenario.yaml: bandit.exploration.strategy: cover
uv run python run_simulation.py --seed 42 --output simulation_results_cover.json
```

---

## Configuration Reference

Key parameters most likely to be tuned:

| Path | Default | Effect |
|---|---|---|
| `simulation.num_users` | 500 | Scale of the simulation |
| `simulation.sessions_per_user` | 10 | Episodes per user |
| `simulation.seed` | 42 | Reproducibility |
| `bandit.exploration.strategy` | `epsilon_greedy` | `epsilon_greedy` / `softmax` / `cover` |
| `bandit.exploration.epsilon` | 0.15 | ε-greedy exploration rate |
| `bandit.exploration.lambda` | 0.5 | Softmax temperature |
| `bandit.exploration.cover_size` | 5 | Cover ensemble size |
| `bandit.learning_rate` | 0.1 | VW online learning rate |
| `reward_model.noise_std` | 0.02 | Reward noise standard deviation |
| `session.transitions` | (see config) | Markov transition probabilities |
| `output.log_vw_data` | `true` | Write replayable VW training log |
