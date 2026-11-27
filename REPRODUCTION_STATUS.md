# D-HELM OPF Reproduction Status

## Project

Independent reproduction of the paper's D-HELM-based physics-informed deep reinforcement learning approach for optimal power flow.

## Reproduction Approach

The implementation is being developed from the mathematical and methodological information available in the paper.

The project is intentionally separating:

1. Information explicitly specified by the paper.
2. Information derived from the paper's equations and algorithm.
3. Implementation choices required to reproduce the method.
4. Parameters or system details that depend on the electronic companion or author-provided code.

This distinction is maintained so that assumptions are not presented as exact author implementation details.

---

## Notation

Variable names in the code follow the paper's equation symbols. `NOTATION.md` lists every paper symbol with its Python spelling (for example α → `alpha`, λ → `lam`, \|v_i\|^sp → `v_sp`, Y^sh → `Y_sh`).

## Current Progress

### 1. Repository and project structure

**Status: Complete**

The project repository and Python package structure have been created.

### 2. IEEE 5-bus power-system model

**Status: Complete**

The IEEE 5-bus network has been implemented using pandapower.

Validated network characteristics:

* Buses: 5
* Loads: 3
* Generators: 3
* Lines: 6
* Ybus dimension: 5 × 5

A conventional AC power-flow calculation has also been successfully executed.

### 3. HELM physics infrastructure

**Status: NumPy reference solver and differentiable PyTorch D-HELM both complete and validated.**

Implemented following the paper's equations:

* No-load germ V₀ = 1, W₀ = 1, Q₀ = 0 (paper, after Eq. 11).
* Inverse-voltage recursion, Eq. (11).
* Coefficient matrix A with the Y^tr / Y^sh split, Eq. (12).
* R_n and U_n vectors for PQ, PV and slack buses, Eq. (13).
* Termination on the Eq. (14a)–(14c) mismatches, with Algorithm 1's settings ε = 10⁻⁵ and n_max = 30.

Validation (`scripts/test_helm_random_vs_pandapower.py`): 200 random scenarios varying the slack and PV setpoints (0.95–1.05 p.u.), demand and wind.

* With a tight tolerance, the solver matches pandapower to 7×10⁻¹¹.
* With the paper's tolerance, 200/200 scenarios converge using 4–6 terms, with a maximum voltage error of 9×10⁻⁷.

This NumPy solver is the reference implementation. The differentiable D-HELM is validated against it.

#### Differentiable D-HELM (`helm/differentiable.py`)

The differentiable version follows Sec. 3.2.2 and Eq. (17) of the paper:

* `DHelmNetwork` precomputes the constant network data once: Ybus, the Y^tr / Y^sh split, A with its LU factors, and the incidence matrices.
* The linear assignment (state, normalized action) → (P, Q, |v|_sp) is differentiable, so gradients start from the policy output.
* The batched recursion uses real arithmetic and needs one `lu_solve` per series order for the whole minibatch.
* The Eq. (14) stopping test is applied outside the autograd graph. The loop stops once every sample in the batch has converged. The gradient is exactly that of the resulting N-term series.

Reproduction choices:

* float64 inside the solver.
* The ∇U_n expression in the paper's appendix (A.13) shows only R(V)·R(V) terms, while Eq. (13) uses Re(V*V). Autograd differentiates Eq. (13) as written, and gradcheck verifies it.

Validation (`scripts/test_dhelm_differentiable.py`):

* Torch matches NumPy at the same number of terms to 2×10⁻¹⁶.
* With adaptive stopping, the solution matches pandapower to 1.5×10⁻⁷.
* 500/500 random samples over the full action range converge within n_max.
* `torch.autograd.gradcheck` passes with respect to both action and state.
* The autograd Jacobian of |v|, slack P and PV/slack Q with respect to the action matches pandapower finite differences to 7×10⁻¹¹ (relative).
* Forward plus backward for a minibatch of 32 takes about 10 ms on CPU.

### 4. Operating-condition uncertainty

**Status: Partially complete**

The uncertainty model currently represents the paper's stated structure for the IEEE 5-bus case:

* 3 demand active-power variables.
* 3 demand reactive-power variables.
* 2 wind-power variables.
* Total uncertainty dimension: 8.

The documented uncertainty ranges currently implemented are:

* Demand scaling: [0.60, 1.10]
* Wind scaling: [0.40, 1.00]

Demand uncertainty has been tested and verified to correctly modify the pandapower load values.

The resulting uncertainty-state vector has also been tested and verified to have dimension 8.

### 5. Wind-bus configuration

**Status: Reproduction assumption**

The paper specifies two wind buses for the 5-bus case but does not give their placement or ratings. The placement and ratings would be in the electronic companion, which is not publicly available.

The reproduction assumes:

* Wind buses: 1 and 4 (zero-based pandapower indices).
* Rated capacity: 100 MW per wind unit.

Both values are configurable in `UncertaintyConfig`. Results that depend on them should not be read as an exact reproduction of the paper's renewable setup.

Each wind unit is a pandapower `sgen` with `type="WP"` and `controllable=False`. That tag separates wind units from the conventional controllable `sgen` units, such as the 170 MW unit at bus 0.

### 6. Action space (5-bus)

**Status: Complete. The mapping is derived from Table 1 and the case data, not assumed.**

Table 1 defines the policy output as |B_v ∪ B_s| + |G / G_s| = 4 + 4 = 8. `action_config_from_network()` reads the mapping directly from the network:

* Voltage actions are bus 0, 2, 4 (PV) and bus 3 (slack), each limited to [0.9, 1.1] p.u. by the bus limits.
* Generator P actions are gen0@bus0 (0–40 MW), sgen0@bus0 (0–170 MW), gen1@bus2 (0–520 MW) and gen2@bus4 (0–600 MW).
* The slack unit, ext_grid@bus3 (0–200 MW), is not an action. Its P and Q are critic outputs.
* Costs come from `net.poly_cost`: 14, 15, 30, 10 $/MWh for the four units and 40 $/MWh for the slack.

Two further checks support this mapping:

* The paper's HELM output dimension, 2(|B| + |G| + |L|) = 2(5 + 5 + 6) = 32, matches five generating units.
* The paper's L6 current limit of 0.6 kA matches `line.max_i_ka` for line 5 (bus 3–4).

The ordering of the four generator actions (by bus, then `gen` before `sgen`) is a reproduction convention, because the paper does not list one.

The action vector follows Eq. (4): a = [p_g of G_ns, |v| of B_vs], generator powers first. Runs trained before this change used voltages first; their checkpoints have no `p_first` entry and load with the old layout (`p_first=False`).

Validation: `scripts/test_action_config.py` and `scripts/test_action_decoder.py`. The decoder test also confirms that HELM matches pandapower (max error 5×10⁻¹¹) over 50 random actions with random uncertainty.

### 7. Physics-driven critic (`models/dhelm_critic.py`)

**Status: Complete and validated.**

`DHELMCritic` takes the batched D-HELM solution and computes the critic quantities, all differentiable with respect to the action and the state:

* Slack P, Eq. (15).
* PQ-bus voltages, Eq. (16a).
* Slack P limits with optional ramping, Eq. (16b).
* Unit Q at the voltage buses, Eq. (16c).
* Sending- and receiving-end line currents, Eqs. (16d)–(16e).
* The violation vector z, Eq. (6).
* The reward r, Eq. (5).

PV and slack voltages are not constraints, because they are actions bounded by Eq. (18). The Lagrangian of Eqs. (19)–(20) is left to the training algorithm.

For the 5-bus case there are 10 constraints: v[bus1], p_slack, q at buses 0, 2, 3 and 4, and i_from / i_to for line 0 (1.004 kA) and line 5 (0.602 kA).

Reproduction choices and interpretations:

* **Q limits are per bus (Eq. 16c literally).** A bus limit is the sum of the limits of the controllable units on it. Bus 0 (gen0 ±30 and sgen0 ±127.5) therefore has ±157.5 MVAr. This also matches how pandapower's OPF treats a controllable sgen.
* **η_n = 1 / (x̄_n − x̲_n)** is our reading of Table 1's "η = (Z_max − Z_min)⁻¹". For line currents the bounds of Eqs. (16d)–(16e) are −i … i, so η = 1 / (2 i_max).
* **w_r = 1 / f_max** is our reading of Table 1's "w_r = cost1max". Here f_max = Σ f_g(P̄_g) over all units, slack included, which is 32,710 $/h. With w₀ = 2 the reward lies roughly in [1, 2].
* **Ramping (Eq. 3, 16b) is on in the paper protocol** (Section 10). The paper states ramp limits but gives no rates, and the case data has none, so R_u = R_d = 30% of P_max per step is our choice (`RampConfig`). Non-slack units are ramp-limited through the action mapping (the Eq. 18 window is the Eq. 3 window), the slack through the 16b penalty. With `ramp=None` the code reproduces the earlier no-ramp runs bit for bit.
* **Lines with no rating have no current constraint.** In case5, lines 1–4 have pandapower's placeholder max_i_ka = 99,999 kA, which comes from MATPOWER rateA = 0.

Validation (`scripts/test_dhelm_critic.py`), on 100 random samples over the full action range:

* Slack P, unit Q per bus, PQ voltage, line currents and cost all match pandapower's `res_*` tables, to 1×10⁻⁸ MW/MVAr or better.
* z and r match an independent NumPy computation that reads the limits directly from the network tables (3×10⁻¹¹).
* Every one of the 10 constraints is violated in at least one sample, so each branch of Eq. (6) is exercised.
* The ramping constraint gives the expected violation.
* gradcheck passes for r and z with respect to both action and state.

### 8. Policy and constrained policy optimization

**Status: Implemented and validated. It learns a feasible policy, but is not yet at the paper's claimed optimality within 500 steps.**

Components:

* `models/policy.py`: a deterministic policy, LSTM(64) → Dense 64 → Dense 64 (SELU), with a tanh output (Eq. 18).
* `environment/state_sampler.py`: draws states in the paper's ranges and keeps the states-only replay buffer (Fig. 2b), stored in episode order so it can return windows of consecutive states.
* `algorithms/dhelm_cpo.py`: the loss −mean(r) + Σ λₙ mean(zₙ) (Eq. 19, A.1) and the λ update (Eq. 20), with λ⁽⁰⁾ = 10, Adam at lr 1e-3 and minibatch 32 (Table 1). There is no critic training and no target network, because gradients flow through the exact D-HELM critic.
* `algorithms/case5_setup.py`: builds the full 5-bus agent in one call.
* `scripts/train_dhelm_case5.py`: writes `metrics.csv`, `policy.pt` and `training.png` to `results/runs/<name>/` (git-ignored).
* `scripts/evaluate_vs_opf.py`: compares the policy with pandapower's AC OPF on 100 held-out states.

Reproduction choices:

* **Policy input = 8 states + the previous normalized P actions of the 4 non-slack units**, giving 12 inputs. The Table 1 symbol is unreadable. |G/G_s| fits the 5- and 30-bus columns, while the 118- and 300-bus columns are one larger. Our derived *output* sizes match Table 1 for all four systems.
* **The LSTM runs autoregressively over a window of L consecutive states**, feeding back its own previous generator action. That action is 0 at the start of a window. Episodes are 25 steps long, inferred from "20 episodes (≤ 500 steps)".
* **States are scaled to [-1, 1]** with the sampling ranges before entering the network.
* **η_λ = 1.0 and λ_max = 1000.** The paper gives neither. As written, Eq. (20) never decreases λ.

Matching the OPF reference to the paper's problem. Two adjustments are needed, both found during this step:

1. **Unrated lines must be unconstrained in the OPF.** pandapower turns max_i_ka = 99,999 into ~4×10⁷ MVA limits. The interior-point multipliers then blow up and `runopp` converges on only 28/100 states with high wind at bus 4. With those lines unconstrained it converges on 100/100, and the costs on the previously converging states are unchanged (0.02 $/h).
2. **The slack voltage must be free.** pandapower's OPF holds the ext_grid at its setpoint (1.0 p.u.). In the paper the slack voltage is an action (B_s in Eq. 4). For evaluation the ext_grid is therefore replaced by an equivalent slack `gen`, which the OPF sets to about 1.095 p.u. That lowers the mean OPF cost from 9,518 to 8,541 $/h. Against the fixed-slack OPF, a trained policy appeared to beat the "optimum" on more than half the states.

Line limits already match: pandapower's OPF uses current magnitude (`OPF_FLOW_LIM = 2`), as in Eqs. (16d)–(16e). Each OPF solution passed through the critic reproduces its own cost to 0.02 $/h, with Σz ≤ 5×10⁻⁷.

Results on 100 held-out states, against the matched OPF (mean 8,541 $/h):

| Run | Steps | Feasible | Mean gap | Median gap |
|---|---|---|---|---|
| L = 1 | 500 | 97% | +31.5% | +33.9% |
| L = 5 | 500 | 94% | +22.8% | +23.1% |
| L = 1, batch 160 | 500 | 94% | +24.6% | +27.1% |
| L = 1 | 2,500 | 100% | +12.4% | +10.3% |

Timing: the policy plus critic takes about 9 ms for all 100 states, against about 800 ms per state for the OPF.

Observations:

* **Violations collapse within about 100 steps, then the cost falls slowly.** At 500 steps the policy is feasible but not near-optimal, whereas the paper reports convergence within 500 steps. The cost is still falling at 2,500 steps.
* **L = 5 does about as well as L = 1 with a batch of 160.** Its advantage comes from seeing 5× more states per update, not from LSTM memory. That is expected, since states are i.i.d. and ramping is off.
* **λ barely moves (10 → 11.4)**, because z ≈ 0 after the first ~100 steps.
* **The number of D-HELM terms N rises from 5 to 9 during training**, as the policy moves toward more heavily loaded, cheaper operating points.

Validation (`scripts/test_policy_training.py`):

* Shapes and the 12-input layout are correct.
* The autoregressive feedback works as intended.
* Buffer windows are consecutive states.
* Gradients reach all 28,808 parameters through the critic.
* The Eq. (20) update and clipping are correct.
* A 60-step smoke run lowers the loss.

### 9. Multi-seed evaluation and refinement (R1 / R2)

**Status: Complete. Results are reported over 5 seeds against a cached, matched OPF reference.**

> **These runs are extensions, not the paper protocol:** 2,500–5,000 steps, window 1, no ramping, voltage-first action layout. The paper-protocol results are in Section 10.

Components:

* **Best checkpoint** (`scripts/train_dhelm_case5.py`). Among the validation evaluations (256 states, seed 10000 + seed, never trained on), it is the one with the lowest validation cost that has ≥ 99% feasible states. If none qualifies, the lowest validation loss is used instead. The output files are `policy_best.pt` and `summary.json`.
* **Optional cosine learning-rate decay** (`--lr-schedule cosine`, decaying to 10% of the initial rate). The default is constant, as in the paper.
* **Cached OPF reference** (`utils/opf_reference.py`). The matched OPF (unrated lines unconstrained, slack voltage free; see Section 8) is solved once for the 100 test states (seed 20000) and stored in `results/opf_reference/`. It is reused only if the states match exactly.
* **Shared evaluation** (`utils/evaluation.py`). This is used by `scripts/evaluate_vs_opf.py` (`--checkpoint best|last`, `--refine none|r1|r2`, `--refine-K K`) and by `scripts/run_seeds.py`, so both report identical numbers.
* **Refinement** (`algorithms/refine.py`). Gradient steps on each state's action through the critic, on J = −r + Σ λₙ zₙ with the trained λ. The policy weights are untouched. The variable is the pre-tanh action, so actions stay in bounds. Each state keeps its best iterate: feasible beats infeasible, then lower cost, then lower violation. The starting action counts as a candidate, and iterates where D-HELM did not converge are rejected, so refinement never makes a state worse. Defaults: Adam, lr 0.03.
  * **R1, paper-faithful (Remark 5).** Only states that fail the feasibility test are refined, and each stops as soon as it is feasible. Feasible states are returned unchanged.
  * **R2, our extension.** Every state is refined for K steps, which lowers the cost as well. The policy becomes a warm start for a first-order OPF solve through the critic.
* **Runners.** `scripts/run_seeds.py` trains N seeds and evaluates the last checkpoint, the best checkpoint, best + R1, and best + R2 at K = 5, 20, 50 and 200. `scripts/compare_experiments.py` prints experiments side by side.

Results: 5 seeds (0–4), 100 test states, mean ± std over seeds. The OPF reference averages 8,541 $/h. Every OPF solution passed through the critic reproduces its cost to 5×10⁻³ $/h, with Σz ≤ 5×10⁻⁷.

Optimality gap against the OPF:

| Variant | 2,500 steps | 2,500 steps, cosine LR | 5,000 steps |
|---|---|---|---|
| last checkpoint | +6.77% ± 3.16 | +9.32% ± 1.87 | +3.52% ± 0.48 |
| best checkpoint | +5.44% ± 0.74 | +9.34% ± 2.01 | +3.44% ± 0.27 |
| best + R1 (K = 20) | +5.50% ± 0.74 | +9.39% ± 2.02 | +3.51% ± 0.25 |
| best + R2 (K = 5) | +4.06% ± 0.45 | +8.27% ± 1.76 | +2.64% ± 0.13 |
| best + R2 (K = 50) | +3.59% ± 0.34 | +7.48% ± 1.64 | +2.41% ± 0.10 |
| best + R2 (K = 200) | +2.53% ± 0.23 | +5.98% ± 1.38 | **+1.78% ± 0.09** |

Feasible test states:

| Variant | 2,500 steps | 2,500 steps, cosine LR | 5,000 steps |
|---|---|---|---|
| last checkpoint | 93.4% | 98.4% | 89.2% |
| best checkpoint | 98.8% | 98.8% | 98.4% |
| best + R1 / R2 | 100% | 100% | 100%¹ |

¹ R2 at K = 5 reaches 99.8%: one state was not yet fixed within 5 steps.

Time per state on CPU, for the 5,000-step run:

* Policy alone: about 0.1 ms.
* Policy + R1: about 1 ms.
* Policy + R2: about 5 ms at K = 20 and about 44 ms at K = 200.
* pandapower OPF: 300–800 ms, depending on the machine.

Findings:

* **Seed noise is large in the last checkpoint.** Its std over seeds is 3.2 percentage points at 2,500 steps. Selecting the best checkpoint by validation cuts this more than 4×, to 0.7, and raises feasibility. All comparisons therefore use the best checkpoint.
* **Training length is the main lever.** The gap shrinks from 5.4% to 3.4% when training doubles from 2,500 to 5,000 steps. The paper reports near-optimal policies within 500 steps, which is not reproduced here.
* **Cosine LR decay hurts** (+9.3% against +5.4%). The policy is under-trained rather than oscillating, so decaying the step size slows the descent. Constant LR (the paper's setting) is kept.
* **R1 reproduces the paper's claim.** A few gradient steps on the infeasible states give 100% feasibility on every seed, with a negligible effect on cost (+0.06 points). R1 touches only the 1–2% of states the best checkpoint leaves infeasible.
* **R2 is the improvement.** It brings the 5,000-step policy to +1.8% ± 0.1 at 100% feasibility, while still running 7–18× faster than the OPF.
* **Why R2 stalls.** In many states the optimum lies on the action bounds (gen2 at 600 MW, other units at 0, voltages at 1.1 p.u.) and on the slack's 0 MW lower limit. The remaining improving direction runs *along* that limit, shifting power between units at roughly 5 $/MWh saving, while the penalty kink is about 60× steeper. Penalty-gradient steps therefore zig-zag across the boundary and progress slowly.
* **Things that did not help R2:** larger λ, projected gradient steps in action space, and a decaying step size.

### 10. Paper protocol: 500 steps, full-episode LSTM, ramping (25-step episodes)

**Status: Run over 5 seeds on two machines (means agree within 0.15 points). Superseded as the reference protocol by Section 11, which corrects the episode length, the Remark 5 settings and the evaluation after a closer reading of the paper's Section 4. Kept because it is a valid 500-step learning test.**

Settings, all from the paper unless marked:

* 20 episodes × 25 steps = 500 updates, Adam lr 1e-3 constant, minibatch 32, λ⁽⁰⁾ = 10 (Table 1).
* The LSTM runs over the whole 25-step episode (window 25), step by step, with the previous p_g of G_ns as its extra input.
* Eq. (4) action order: p_g first, then |v|.
* Ramping (Eq. 3) on for every unit, slack included. **Our choice: R_u = R_d = 30% of P_max per step**, because the paper names ramp limits but gives no rates. Non-slack units are limited through the Eq. (18) window, the slack through 16b. There is no ramp at t = 0.
* Primary result: the last (trained) checkpoint. The best checkpoint is shown for reference only.
* Test set: 1,000 held-out states (40 episodes, seed 20000).

**OPF reference with ramping** (`utils/opf_reference.py`). Each test episode is solved as a sequence of OPFs. At t > 0 every unit's limits become the Eq. (3) window around the OPF's own previous dispatch. Results are cached per ramp fraction, episode length and slack-voltage mode. Two versions are reported:

* **Slack voltage free** (the paper's problem, since B_s is an action): 993/1,000 converged, mean 9,058 $/h.
* **Slack voltage fixed** at its setpoint (pandapower's default): 986/1,000 converged, mean 10,032 $/h.

The non-converged steps are cases where the ramp window cannot reach the net demand (checked at tighter ramps: reachable generation is below load minus wind). Passed through the ramp-aware critic, the OPF solutions reproduce their cost to 0.02 $/h, with Σz ≤ 1.1×10⁻⁶.

Results, 5 seeds, mean ± std over seeds:

| Variant | Gap vs OPF (slack V free) | Gap vs OPF (slack V fixed) | Feasible | ms/state |
|---|---|---|---|---|
| trained policy (last) | +40.7% ± 28.8 | +27.1% ± 26.2 | 91.9% ± 2.5 | 0.2 |
| + R1, K = 20 (paper, Remark 5) | +41.1% ± 28.8 | +27.4% ± 26.2 | 99.3% ± 0.4 | 5 |
| + R2, K = 5 | +32.3% ± 29.0 | +19.4% ± 26.3 | 93.8% ± 3.4 | 3 |
| + R2, K = 20 | +29.7% ± 29.4 | +17.0% ± 26.7 | 93.9% ± 3.5 | 11 |
| + R2, K = 50 | +29.5% ± 29.4 | +16.9% ± 26.8 | 97.5% ± 1.5 | 29 |
| + R2, K = 200 | +25.5% ± 27.8 | +13.3% ± 25.3 | 99.5% ± 0.3 | 123 |
| best checkpoint (reference) | +44.0% ± 26.6 | +30.0% ± 24.2 | 93.9% ± 3.0 | 0.2 |

Per seed (slack V free), trained policy → + R2 K = 200: seed 0 +28.3 → +13.3%, seed 1 +33.7 → +15.6%, seed 2 +90.3 → +74.3%, seed 3 +15.3 → +4.6%, seed 4 +36.1 → +19.7%.

Ramp binding (steps t > 0 with at least one unit within 1 MW of a ramp edge tighter than its static limit):

* OPF reference: 55% of steps (slack V free), 32% (fixed). It binds mostly on the two small cheap units at bus 0, gen0 (12 MW/step) and sgen0 (51 MW/step).
* Trained policy: 3.5% of steps.

Findings:

* **After 500 steps the trained policy is +41% above the matched OPF**, against +3.5% after 5,000 steps without ramping (Section 9). Note (Section 11): the paper does not report a 5-bus optimality gap at 500 steps; its "20 episodes" statement refers to the Fig. 5 learning curves.
* **Seed variance is very large** (std 29 points). Seed 2 stalls at +90%; seed 3 reaches +15%.
* **R1 reproduces Remark 5**: feasibility rises from 92% to 99.3% at essentially unchanged cost.
* **R2 helps but cannot rescue an under-trained policy**: −15 points at K = 200, at about 120 ms per state.
* **The policy rarely uses the ramp limits the OPF uses** (3.5% against 55% of steps). Cheap units are not pushed to their ramp edges, which accounts for part of the gap.
* The fixed-slack-voltage OPF is a weaker optimum (+11% cost), so gaps against it look smaller. It is shown for comparison only; the slack-voltage-free OPF is the paper's problem.

Reproducing the earlier runs: `--window 1 --ramp-frac 0 --voltage-first --episodes 200` (see the docstrings of `scripts/train_dhelm_case5.py` and `scripts/run_seeds.py`).

### Departures and choices (summary)

Choices where the paper names something without a number, or is unreadable:

* Ramp rate 30% of P_max per step (Eq. 3).
* Episode length 24 (Section 11), from the 24-sample profiles and "20 episodes (≤ 500 steps)"; Section 10 used 25.
* The norm in the feasibility test ‖ηZ‖ ≤ 10⁻⁴ (Euclidean), and R1 acting on the actions (Remark 5) rather than the policy weights (Sec. 4.4).
* Policy input "+4" = the previous p_g of G_ns (Table 1 symbol unreadable).
* η_n = 1/(x̄ − x̲), w_r = 1/f_max, η_λ = 1, λ_max = 1,000 (Section 7–8).
* Wind farms: 5-bus buses 1 and 4 (2 × 100 MW); 30-bus buses 6, 7, 11, 20 (4 × 9.46 MW); 118-bus seven, 300-bus ten largest-load PQ buses. Same rule for all: load buses, total rating 20% of nominal load (Sections 12-13).
* Policy input for 118/300-bus: Table 1's +54 / +69 followed literally (previous slack output added, normalized and clipped to [-1, 1]); 5/30-bus use the non-slack outputs only, as their Table 1 columns give.
* Action order inside the p_g and |v| blocks: by bus, `gen` before `sgen`.

Matching the OPF reference to the paper's problem (not a change to the method): unrated lines unconstrained, slack voltage free, sequential OPF with the same ramp windows.

Extensions, reported separately from the reproduction: R2 refinement, longer training (2,500 / 5,000 steps), cosine LR, best-checkpoint selection, single-step windows without ramping.

### 11. What the paper reports for the 5-bus system, and the corrected protocol

A section-by-section reading of the paper's Section 4 (2026-10-30) shows what each 5-bus result is based on:

| Paper result | What it is | Training | Evaluation |
|---|---|---|---|
| "takes only 20 episodes (≤ 500 steps) to converge" (Sec. 4.2) | Fig. 5: reward, cost and violation learning curves, 5 seeds | 20 episodes | the curves themselves |
| Table 2 (5-bus: reward 42.4 ± 0.66, cost 3.74 × 10⁵ $) | deterministic evaluation of the trained agents | "1000 … episodes for the 5-bus" system | 100 random profiles × 24 samples = 2,400 samples |
| Fig. 10 | policy vs a nonlinear solver, 144 points | – | 78.5% of solutions with zero violations (Q2 limit); solver fails on some points |
| Table 3 (optimality gap vs PP solver) | **30-, 118- and 300-bus only** | – | 1,000 profiles × 24; feasible if ‖ηZ‖ ≤ 10⁻⁴; "Enhanced" = Remark 5 with < 4 gradient steps |

So there is no reported 5-bus optimality gap to match. The comparable quantities are the Fig. 5 curves (after ~20 episodes) and Table 2 (after 1,000 episodes).

Corrections to the protocol, all taken from the paper:

* **Episode length 24** (was 25). The evaluation profiles have 24 samples, and 20 × 24 = 480 fits "≤ 500 steps". The LSTM runs over the whole 24-step episode.
* **Remark 5 refinement (R1): K = 3** (Table 3: "< 4 gradient steps"; was 20).
* **Feasibility test ‖ηZ‖ ≤ 10⁻⁴** (Sec. 4.4; z already includes η). It is used in R1 and in the reported feasibility. The stricter Σz ≤ 10⁻⁶ used before is still reported as `feasible_strict`.
* **Evaluation as in Table 2:** 100 test profiles × 24 samples, with the reward (Eq. 5) and the cost summed per profile, next to the gap against the matched sequential OPF.
* **Two training lengths:** 20 episodes (Fig. 5) and 1,000 episodes (Table 2 agents).

Our choices within these, where the paper is silent or inconsistent:

* **The norm in ‖ηZ‖** is not named; we use the Euclidean norm.
* **What R1 changes.** Remark 5 says the control actions are adjusted "without modifying all policy parameters"; Sec. 4.4 says "the parameters of the learned policy are updated for only the operational point". We follow Remark 5 (actions). The R1 step size (Adam, 0.03 in pre-tanh space) is ours.
* **Profiles are independent samples** of the uncertainty ranges. The paper's profile generator and its wind buses are in an electronic companion ([38]) that is not available online (the 2024 paper's companion link is dead; checked 2026-10-30).
* **Reward-scale check.** Working back from Table 2 (reward per 24-sample profile and cost per profile) gives 1/w_r within a factor of 1.0–2.6 of our f_max on all four systems, across three orders of magnitude, so our reading of w_r is the right scale. An exact match is not possible from Table 2 alone (its reward may include the violation terms).

Commands (defaults are this protocol):

```
python scripts/run_seeds.py --name paper_fig5
python scripts/run_seeds.py --name paper_table2 --episodes 1000 --eval-every 50
```

Results, 5 seeds, mean ± std over seeds, 2,400 test states (100 profiles × 24), against the matched sequential OPF with the slack voltage free (2,383/2,400 steps solved, mean 9,073 $/h; 84 of the 100 profiles fully solved, used for the per-profile OPF numbers). Runs made on the user's machine (2026-10-30 to 11-02).

| Variant | 20 episodes (480 steps, Fig. 5) | | | 1,000 episodes (Table 2 agents) | | |
|---|---|---|---|---|---|---|
| | Gap vs OPF | Feasible | Reward / profile | Gap vs OPF | Feasible | Reward / profile |
| trained policy (last) | +33.9% ± 14.5 | 90.6% | 39.25 ± 0.88 | **+2.90% ± 0.89** | 97.2% ± 1.4 | 41.14 ± 0.05 |
| + R1, K = 3 (paper, Remark 5) | +34.4% ± 14.5 | 98.0% | 39.22 | **+2.93% ± 0.88** | **99.4% ± 0.2** | 41.14 |
| + R2, K = 5 | +24.7% ± 11.9 | 94.3% | 39.80 | +0.92% ± 0.36 | 99.2% | 41.26 |
| + R2, K = 200 | +17.6% ± 10.2 | 99.4% | 40.23 | **+0.37% ± 0.31** | 99.3% | 41.29 |
| best checkpoint (reference) | +44.9% ± 28.5 | 93.3% | 38.58 | +3.32% ± 0.49 | 98.9% | 41.12 |
| OPF reference | – | – | 41.33 | – | – | 41.33 |

Time per state: policy 0.1–0.2 ms, + R1 0.6 ms, + R2 1 ms (K = 5) to 30 ms (K = 200), on the user's machine. Ramp limits bind in 13% of policy steps after 1,000 episodes (3% after 20; OPF reference 55%).

Findings:

* **With the paper's Table 2 training length the policy is near-optimal:** +2.9% above the matched AC-OPF, 97% feasible, with a small spread over seeds (± 0.9). With R1 (3 steps) it is 99.4% feasible at the same cost. The paper's comparable figures (Table 3, 30-bus) are +3.1% learned and +0.6% enhanced against the PP solver, at 99.9% / 100% feasible.
* **20 episodes are not enough here.** After 480 steps the policy is feasible-leaning (91%) but +34% above the OPF with a large seed spread. The paper's "converges in 20 episodes" is read from its Fig. 5 curves; our curves flatten early as well, but the cost keeps improving long after (see `training.png` of each run).
* **R1 behaves as the paper describes:** it fixes feasibility (97.2 → 99.4%) without changing cost. It does not reach the paper's 100%; about 0.6% of states remain infeasible after 3 steps.
* **The paper's "Enhanced" column lowers cost** (30-bus: 1.372 → 1.339 × 10⁴ $, +3.1% → +0.6%), which a feasibility-only refinement (R1) cannot do. That behaviour matches R2 at small K (here +2.9% → +0.9% at K = 5, 1 ms per state), and Sec. 4.4's wording ("parameters … updated for only the operational point") also suggests the refinement optimizes the full objective. So the paper's Enhanced step is probably closer to our R2 at K ≤ 3 than to R1. This is our reading; Remark 5 itself only mentions infeasible states.
* **Absolute reward and cost are not comparable with Table 2.** Our OPF optimum is 2.18 × 10⁵ $ per 24-sample profile against the paper's policy at 3.74 × 10⁵ $, yet the paper's reward (42.4) is higher than our OPF's (41.33). This points to a different load/wind setup (the missing companion data) and a reward scale about half of ours (1/w_r ≈ 2 f_max). Our policy's reward is 99.5% of the OPF reward.

### 12. IEEE 30-bus system

**Status: Implemented, validated and run over 5 seeds (20 and 2,000 episodes).**

The code now builds the agent for any test system in `environment/cases.py` (`algorithms/setup.py`, `make_agent(case)`); `--case case30` selects the 30-bus system in the training and evaluation scripts. The 5-bus results are unchanged (regression check bit-identical).

From the paper (Table 1, Sec. 4):

* **Network: pandapower `case30`** (MATPOWER case30). Table 1's 20 × 2 demand uncertainties and HELM output 2(|B| + |G| + |L|) = 2(30 + 6 + 41) = 154 match it; `case_ieee30` has 21 loads. 6 units (5 gen + ext_grid), 41 lines, no transformers; real line ratings (0.07–0.56 kA) and voltage limits 0.95–1.1 p.u. (slack 0.95–1.05) from the case data.
* **Dimensions:** state 20 × 2 + 4 = 44, policy input 44 + 5, policy output 6 + 5 (5 p_g, 6 |v|), 113 constraints in z (24 PQ voltages, slack P, 6 bus Q, 41 × 2 line currents).
* **Learning:** LSTM 64 → 64 → 64, SELU, minibatch 64, lr 1e-3 (Table 1); 2,000 episodes for the Table 2 agents (Sec. 4.2).
* **Targets (Table 3, 1,000 profiles × 24, PP solver):** PP 1.331 × 10⁴ $/day at 97.26% feasible; learned 1.372 × 10⁴ $ (+3.1%), 99.91%; enhanced 1.339 × 10⁴ $ (+0.6%), 100%.

Our choices:

* **Wind farms (companion data unavailable).** Rule, applied to both systems: farms at load buses, total rated wind = 20% of the nominal total active load, split equally. 30-bus: the four largest-load PQ buses, 0-based 6, 7, 11, 20 (MATPOWER 7, 8, 12, 21), 4 × 9.46 MW. (5-bus: buses 1 and 4, 2 × 100 MW, the same 20%.)
* **Ramping** as for 5-bus: 30% of P_max per step.
* **OPF references:** slack voltage free (matched to the policy's actions) and fixed (pandapower's default, likely closer to the paper's "PP with its default settings"); both reported.

Calibration note: with loads uniform in 60–110% and **no** wind, our 30-bus OPF averages 473 $/h, below the paper's PP average of 554.6 $/h (1.331 × 10⁴ $/day). The paper's operating points are therefore more heavily loaded than independent uniform samples, as for 5-bus (Section 11). Absolute costs are not comparable; the gap against the OPF and the feasibility are.

Numerical note: line 12 (bus 8 to bus 10) feeds a dead-end bus with no load and no generator and has no charging, so its current is physically zero. On some CPUs it is computed as exactly 0.0, where the gradient of √(re² + im²) is NaN; this made every policy gradient NaN at the first step on the user's machine (AVX2, torch 2.14.1+cpu). All magnitudes now go through `complex_abs`, which equals `torch.sqrt` bit for bit except at exactly 0, where its gradient is 0; training also stops with an error on any non-finite gradient.

Validation (`scripts/test_case30.py`): Table 1 dimensions; critic vs pandapower on 30 random states and actions (slack P and unit Q to 10⁻⁸ MW/MVAr, voltages and currents to 10⁻¹⁰, all 113 z entries to 10⁻⁷); gradcheck; the sequential ramp-limited OPF reference (OPF@critic cost error 10⁻³ $/h, Σz 10⁻⁷); a short training run.

Commands:

```
python scripts/run_seeds.py --case case30 --name c30_fig6
python scripts/run_seeds.py --case case30 --name c30_table2 --episodes 2000 --eval-every 100
```

Results, 5 seeds, mean ± std over seeds, 2,400 test states (100 profiles × 24), against the matched sequential OPF with the slack voltage free (2,390/2,400 steps solved, mean 372.2 $/h; 90 of the 100 profiles fully solved). Runs made on the user's machine (2026-11-06 to 11-16).

| Variant | 20 episodes (480 steps, Fig. 6) | | 2,000 episodes (Table 2 agents) | |
|---|---|---|---|---|
| | Gap vs OPF | Feasible | Gap vs OPF | Feasible |
| trained policy (last) | +1.58% ± 0.72 | 94.8% ± 1.4 | **+0.01% ± 0.00** | **99.0% ± 0.2** |
| + R1, K = 3 (paper, Remark 5) | +1.59% ± 0.68 | 98.1% ± 0.4 | +0.01% | 99.2% ± 0.1 |
| + R2, K = 5 | +0.32% ± 0.07 | 97.9% | +0.01% | 99.2% |
| + R2, K = 200 | +0.03% ± 0.00 | 99.5% | +0.01% | 99.6% |
| best checkpoint (reference) | +1.63% ± 0.75 | 94.9% | +0.01% | 98.9% |

Paper, Table 3 (30-bus, 1,000 profiles × 24, against the PP solver): learned +3.1% at 99.91% feasible; enhanced +0.6% at 100%.

Findings:

* **After 2,000 episodes the policy matches the OPF cost** (+0.01%, all five seeds) at 99.0% feasibility; R1 raises it to 99.2%, R2 at K = 200 to 99.6%. Per profile the reward is 40.69 against the OPF's 40.70.
* **After 20 episodes the cost is already within +1.6%**, consistent with the paper's Fig. 6 ("2 episodes to converge to a suitable zone"); feasibility is still 95% and rises with longer training, as the paper describes (about 300 episodes to remove violations).
* **Remaining infeasible states:** about 1% after training, 0.4–0.8% after refinement, against the paper's 99.91% (learned) and 100% (enhanced). Part of this is states with no feasible point under the ramp limits: 10 of 2,400 test steps (0.4%) have no OPF solution either.
* **Our gap is smaller than the paper's (+0.01% against +3.1%), but the problems differ.** Our 30-bus OPF costs 8,931 $ per 24-sample profile against the paper's 13,310 $, so our system is more lightly loaded (uniform 60–110% loads plus 20% wind, Section 12 calibration note). Fewer binding limits make the optimum easier to reach. This is not evidence that the reproduction beats the paper; the comparable statement is that the learned policy is near-optimal and about 99% feasible on both systems.
* **R2 adds little after full training** (the policy is already at the optimum); its value is in short training (20 episodes: +1.6% → +0.3% at K = 5, under 1 ms per state).

Time per state on the user's machine (shared with other jobs): policy 0.2 ms, + R1 1.6 ms, + R2 3 ms (K = 5) to 108 ms (K = 200).

### 13. IEEE 118- and 300-bus systems

**Status: 118-bus implemented, validated and run (5 seeds × 20 episodes, 3 seeds × 3,000 episodes, GPU). 300-bus blocked: the paper's HELM settings do not converge on it (see below).**

From the paper (Table 1, Sec. 4):

| | 118-bus | 300-bus |
|---|---|---|
| Network | pandapower `case118` | pandapower `case300` |
| Uncertainties | 99 × 2 + 7 = 205 | 193 × 2 + 10 = 396 |
| Policy input | 205 + 54 | 396 + 69 |
| Policy output (|v| + p_g) | 54 + 53 | 69 + 68 |
| HELM output 2(|B| + |G| + |L|) | 2(118 + 54 + 173) = 690, lines only | 2(300 + 77 + 283) = 1320: the 8 fixed sgens count as units, lines only |
| Minibatch / lr | 128 / 5 × 10⁻⁴ | 128 / 5 × 10⁻⁴ |
| Policy layers | LSTM 128 → 128 → 128 | LSTM 256 → 256 → 256 |
| Table 2 training | 3,000 episodes | 8,000 episodes |
| Seeds | 5 for the Fig. 7 curves; Table 2 does not say | same |

Implementation notes:

* **Policy input followed row by row.** Table 1's extra inputs are +4 / +5 (|G / G_s|) for 5- / 30-bus but +54 / +69 (|G|) for 118- / 300-bus; one footnote defines both, so one pair of rows is a typo. Following the numbers, the 118/300 policies also receive the previous slack output, normalized by its static range and clipped to [-1, 1] (our choice). The 5/30-bus setup is unchanged.
* **Slack angle.** `case118` has its slack at 30°. Without phase shifters this is only an angle reference, so the D-HELM moves it to 0° (magnitudes, powers, currents and costs unchanged).
* **Transformers.** Only lines carry the (16d)-(16e) current limits, matching Table 1's HELM output count; transformer rows of the branch matrices are skipped.
* **Wind (our choice, same rule as 5/30-bus):** load buses, 20% of the nominal load in total. 118-bus: the seven largest-load PQ buses (0-based 10, 44, 59, 74, 77, 81, 87), 7 × 121.2 MW. 300-bus: the ten largest-load PQ buses, 10 × 477.0 MW.
* **GPU training.** `--device cuda` runs the D-HELM, critic and policy on the GPU (evaluation stays on the CPU). On the user's RTX 4070 one 118-bus training step (24 × batch 128) takes 2.8 s against 17.0 s on the shared CPU: about 2.3 days per seed for 3,000 episodes. Table 2 is run with 3 seeds (the paper does not state the number for Table 2).

Validation (`scripts/test_case118.py`): Table 1 dimensions; critic vs pandapower on random states and actions (slack P and unit Q to 10⁻⁸, voltages and currents to 10⁻¹¹, all 465 z entries to 10⁻¹⁰); gradcheck; the previous-slack input; the sequential OPF reference; and, where CUDA is available, critic GPU = CPU and a GPU training step. 5/30-bus training is bit-identical to before these changes.

**300-bus: HELM does not converge with the paper's settings.** With n_max = 30 (Table 1), plain HELM does not converge at the network's own nominal operating point (it needs 41 terms there), and for our sampled operating points it does not converge at all, even with 60 terms and with or without wind. At the starting policy the mid-range dispatch (15,140 MW) is far below the load (about 20,000 MW at 85%), leaving a large import on the single slack bus. The paper itself notes (Sec. 5.1, point 2) that "random initialization of policy parameters may cause learning divergence in large-scale power systems" and recommends imitation learning from a small set of OPF solutions, narrower uncertainty ranges, or strategies to escape divergence early in training. Which of these the authors used for their 300-bus results is not stated.

Commands (118-bus):

```
python scripts/run_seeds.py --case case118 --device cuda --name c118_fig7
python scripts/run_seeds.py --case case118 --device cuda --name c118_table2 --episodes 3000 --eval-every 200 --seeds 0 1 2
```

The Table 2 seeds were trained in parallel on the GPU (`train_dhelm_case5.py --case case118 --device cuda --episodes 3000 --eval-every 200`), about 40 h each with three runs sharing the RTX 4070; evaluation ran on the CPU.

**118-bus results** (2,400 test states = 100 profiles × 24, against the matched sequential OPF with the slack voltage free: 2,400/2,400 solved, mean 83,413 $/h; mean ± std over seeds):

| Variant | 20 episodes (5 seeds) | | 3,000 episodes (3 seeds, Table 2 agents) | |
|---|---|---|---|---|
| | Gap vs OPF | Feasible | Gap vs OPF | Feasible |
| trained policy (last) | +26.0% ± 2.8 | 35.3% | **+1.40% ± 1.20** | **99.9% ± 0.1** |
| + R1, K = 3 (paper, Remark 5) | +25.6% | 37.7% | +1.40% | 99.9% |
| + R2, K = 5 | +25.3% | 41.5% | +1.38% | 99.9% |
| + R2, K = 50 | +22.9% | 100% | +1.22% | 100% |
| + R2, K = 200 | +19.8% ± 1.5 | 100% | +1.12% ± 0.71 | 100% |
| best checkpoint (reference) | +26.0% | 35.4% | +0.38% ± 0.07 | 100% |

Per seed after 3,000 episodes (last): +0.82%, +0.59%, +2.77%; seed 2's final iterate is above its own best checkpoint (+0.33%), a late fluctuation of the constant-learning-rate training.

Paper, Table 3 (118-bus, 1,000 profiles × 24, against the PP solver): PP 2.882 × 10⁶ $/day at 100%; learned 2.904 × 10⁶ $ (+0.8%) at 99.12%; enhanced 2.891 × 10⁶ $ (+0.3%) at 100%.

Findings:

* **The 118-bus reproduction matches the paper.** After 3,000 episodes the learned policy is +1.4% above the OPF (+0.6% and +0.8% for two of the three seeds) at 99.9% feasibility, against the paper's +0.8% at 99.12%.
* **20 episodes are far from enough on 118-bus** (+26%, 35% feasible); with 107 actions and 465 constraints the policy needs most of the 3,000 episodes.
* **Refinement:** R1 (3 steps) and R2 at small K change little once the policy is trained; R2 at K ≥ 20 reaches 100% feasibility, matching the paper's enhanced column, while the cost gap stays about +1.1-1.2%. After 20 episodes R2 at K = 50 already gives 100% feasibility, but cannot fix a +23% cost gap.
* **Last vs best checkpoint:** the best checkpoint (+0.38%) is closer to the paper's enhanced value than the last iterate; the reported reproduction result is the last iterate, as everywhere else.
* **Lighter loading than the paper again:** our OPF costs 2.00 × 10⁶ $ per 24-sample profile against the paper's 2.88 × 10⁶ $ (as for 5- and 30-bus), so absolute costs are not comparable; gaps and feasibility are.

### 14. Baseline agents: DDPG, SAC, PPO (MBPO pending)

**Status: Implemented and tested; runs pending.**

From the paper (Sec. 4.1-4.2):

* **Algorithms:** DDPG, PPO, SAC ("improved": entropy maximization, auto-tuned temperature, two critics and two target critics, prioritized replay) and MBPO (the method of the authors' 2024 paper [23]: an HELM-based environment with SAC). MBPO is a separate step.
* **Software:** a gymnasium environment with HELM power flow; agents from Tianshou. We use **Tianshou 0.5.1** (2023), the last release for Python 3.10 and the one matching the paper's time frame (`pip install -e .[baselines]`).
* **Actors:** "The policy network of all test cases is designed as in Table 1": the same LSTM(h) → h → h (SELU) network as the proposed method. SAC's sigma comes from "an additional network with the same structure as the actor"; PPO uses Tianshou's state-independent learnable sigma (not stated in the paper).
* **Critics:** two Q networks on (state, action), ReLU, hidden 64/64 (5-bus), 128/64 (30-bus), 256/256/128 (118-bus; printed "256/265/128"), 512/128/128 (300-bus); PPO's V network uses the same sizes. Learning rate 10⁻⁴, target smoothing τ = 10⁻³; minibatch per Table 1.
* **Training / evaluation:** 1,000 / 2,000 / 3,000 episodes; Fig. 7 curves over 5 seeds; deterministic evaluation ("disabling random noise in DDPG and using the mean value of action distributions") on 100 profiles × 24.

Implementation (`src/dhelm_opf/baselines/`, `scripts/train_baseline.py`, `scripts/run_baselines.py`):

* **Environment** (`baselines/env.py`): one episode = one 24-step profile with the Eq. (3) ramp limits; the observation is the Table 1 policy input (normalized state + previous dispatch, plus the previous slack output for 118/300-bus); the power flow, cost and violations come from the same validated critic the proposed method uses (no gradients). Observation / action sizes equal Table 1 (12/8, 49/11, 259/107).
* **Reward (our choice):** Eq. (5) − ρ Σz with a fixed ρ = 10 (= λ⁽⁰⁾). The paper gives no penalty weight, and notes that adaptive penalties make the replay buffer unstable for off-policy agents.
* **Recurrence:** Tianshou's convention. While collecting, the actor steps one observation and carries its LSTM state; in training it receives stacked windows of the episode so far (stack_num = 24, padded with the episode's first observation).
* **Other choices (Tianshou defaults or Tianshou's own examples):** γ = 0.99; DDPG Gaussian noise σ = 0.1; SAC target entropy −|A|, temperature lr 3 × 10⁻⁴, prioritized replay α = 0.6, β = 0.4; PPO clip 0.2, GAE λ = 0.95, value coefficient 0.5, entropy coefficient 0.01, 8 episodes per update × 10 passes, reward normalization and gradient clipping at 0.5 (Tianshou's PPO examples), and a tanh-bounded mean (Tianshou's `ActorProb` default); off-policy: one gradient update per environment step after 10 random warm-up episodes.
* **PPO stability fixes (failures found while running, and what fixed them):**
    1. *5-bus, first run:* with an unbounded mean PPO pushed it far outside the clipped action range (|μ| ≈ 8 within 80 updates) until the probability ratios overflowed to NaN. Fixed with the tanh-bounded mean, reward normalization and gradient clipping above.
    2. *30-bus, seed 0 (user's run):* NaN weights again. Logging inside the update showed the cause: within one update the 11-dimensional policy sometimes moved so far that log(π_new/π_old) reached 45–82. At 45.6 the clip loss was 5 × 10¹⁷ and the gradient norm infinite; past about 88, exp() overflows in float32 and gradient clipping turns inf into NaN. Fixed by clamping the log-ratio to ±20 before exp() (`StablePPOPolicy`). exp(20) ≈ 5 × 10⁸ is far outside the clip range [0.8, 1.2], so normal updates are unchanged and only the overflow is removed. Our departure from Tianshou (not in the paper); a test checks that plain PPO produces NaN weights on a ratio of e¹⁰⁰⁰ and the clamped version does not.
* **Training-log correction:** Tianshou's `buffer[idx]` stacks `info` into the same 24-step windows as the observations (padded with the episode's first step). The training logs averaged cost, violation and feasibility over those windows, which biased them toward step 0 (and made the logged Eq. (5) sum about 24× too large). The logs now read the 24 real steps. Episode returns were not affected, nor was any evaluation result; only the cost and feasibility panels of `learning_curves.png` from runs made before this fix are biased.
* **Evaluation** (`baselines/evaluate.py`): the same 2,400 test states, ramp sequencing and cached OPF reference as the proposed method, so gaps and feasibility compare directly. Reported per profile: the penalized reward (Eq. 5 − 10 Σz, the quantity the agents maximize, comparable in spirit to Table 2) and the Eq. (5) reward.

**Follow-up runs (b) and (c): why and what.** The first 118-bus baseline runs (Tianshou settings) learned nothing: 0% feasible and about +105-110% above the OPF, no better than always choosing the middle of the action range (a = 0: 169k $/h, Σz ≈ 11 per step, of which 8.2 are generator Q limits), while the paper's 118-bus baselines are mostly feasible and within +5-12% of the proposed method. The authors' 2024 paper (Sayed et al., IEEE TPWRS 39(1), 2024; the source of the MBPO baseline and of the HELM gymnasium environment) gives two things the 2025 paper does not repeat. Both are now options, run next to the original settings so the difference is visible; the 2025 paper does not say whether its baselines used either.

* **(b) `--settings paper2024`: the 2024 paper's own baseline values** (Sec. IV-C). DDPG: "Ornstein-Uhlenbeck model with a uniform random std. dev. U(0.1, 0.2) and decay rate of 10⁻⁵" (our reading: θ = 0.15 and dt = 1 as in the original DDPG paper, σ drawn from U(0.1, 0.2) at every episode start, σ_t = σ (1 − 10⁻⁵)^t over environment steps). PPO: "clip factor, entropy loss, and smoothing factor of the generalized advantage estimator ... 0.08, 0.1, and 0.7". SAC: no values given ("defaults as in their original papers"), so unchanged.
* **(c) `--q-limits`: generator Q limits enforced by PV → PQ switching** (2024 paper, Sec. IV-E, recommendation 2 and Fig. 12: "Algorithm 1 is called a few times by changing the type of violated PV buses into PQ buses until satisfying the reactive power capacities ... This method is employed for the IEEE 118-Bus system"). Implementation (`baselines/qlimits.py`): the same D-HELM recursion with the switched bus sets and their own Eq. (12) matrix A; all violating PV buses switched per pass at their limit, at most 10 passes, no switching back, the slack bus never switched. Validated against pandapower's `runpp(enforce_q_lims=True)` (max |Δv| 6 × 10⁻⁶ p.u.) and bit-identical to the critic when nothing switches. As the paper asks, "the DCV should contain all variables" (switched buses' |v| limits are added to z) and "the reward value should be augmented with the action deviation term": dev = Σ over switched buses of |v − v^sp| / (v_max − v_min), reward Eq. (5) − ρ (Σz + dev); dev is a penalty, not a constraint, so it does not count against feasibility. **This changes the baselines' power flow, not the proposed method's**: with (c) a baseline's Q limits hold by construction, the realized voltages can differ from its setpoints, and its feasibility refers to the Q-limited operating point. The gap is still measured against the same OPF (which respects Q limits). Labelled as a departure from the 2025 paper's protocol.
* The D-HELM change behind (c) (`DHelmNetwork.solve` / `bus_types`, `DHELMCritic.score`) is a refactor of existing code: critic outputs and gradients are bit-identical to the previous commit on 5/30/118-bus.
* Step cost on 118-bus: 0.013 s (plain) vs 0.061 s (Q limits) per environment step, i.e. about +1 h per training run.

Validation (`scripts/test_baselines.py`): gymnasium env checker; Table 1 sizes; reward and ramp window against the critic; network sizes; recurrent shapes while collecting and training; batched evaluation = stepping the environment.

Cost on a 2-core CPU, per training episode: 30-bus 0.6 / 0.9 / 0.2 s (DDPG / SAC / PPO), 118-bus 2.1 / 3.5 / 0.75 s. At the paper's lengths one seed of all three takes about 25 min (5-bus), 1 h (30-bus) and 5 h (118-bus), so 5 seeds are used throughout.

Commands:

```
python scripts/run_baselines.py --case case5   --name bl_case5
python scripts/run_baselines.py --case case30  --name bl_case30
python scripts/run_baselines.py --case case118 --name bl_case118

# (b) 2024-paper settings (DDPG and PPO; SAC is unchanged)
python scripts/run_baselines.py --case case5   --name bl24_case5   --settings paper2024 --algos ddpg ppo
python scripts/run_baselines.py --case case30  --name bl24_case30  --settings paper2024 --algos ddpg ppo
python scripts/run_baselines.py --case case118 --name bl24_case118 --settings paper2024 --algos ddpg ppo
# (c) Q limits enforced (118-bus, Tianshou settings)
python scripts/run_baselines.py --case case118 --name blq_case118 --q-limits
```

### 15. Remaining work

* A constrained refinement using the critic's exact Jacobians (SQP or augmented Lagrangian) to remove R2's boundary crawl.
* Training-side improvements toward the paper's 500-step claim (Section 10 shows the gap and the large seed variance), such as learning rate and network size. Since the optimum often lies at action bounds, the tanh parametrization (Eq. 18) is worth examining.
* The physics-informed extensions planned for this project.
* Baselines: SAC, PPO and DDPG (Tianshou, gymnasium environment) and MBPO.
* The 30-, 118- and 300-bus systems.

---

## Validation Policy

Each major component will be tested independently before being incorporated into the final training pipeline.

The intended validation sequence is:

1. Validate IEEE 5-bus network.
2. Validate uncertainty representation.
3. Validate demand uncertainty propagation.
4. Validate HELM power-flow solution against conventional AC power flow.
5. Validate D-HELM-derived physics quantities.
6. Integrate the physics model with the DRL architecture.
7. Train and evaluate the reproduction.
8. Compare reproduced results with the paper's reported results.

---

## Reproduction Limitations

The reproduction is being developed without relying on an available author implementation.

Where information required by the paper is unavailable from the publicly accessible material, the corresponding parameter is kept explicit and configurable rather than silently guessed.

Such cases will be identified in this document and in the relevant source-code documentation.

---

## Current Reproduction State

The following are complete and validated:

* The IEEE 5-bus network and the uncertainty-state representation.
* The NumPy HELM reference solver, which matches pandapower.
* The action space derived from the network.
* The differentiable, batched PyTorch D-HELM, with its forward pass and gradients both verified.
* The physics-driven critic: Eqs. (15), (16), (6) and (5), checked against pandapower and verified with gradcheck.
* The policy and the Lagrangian training (Eqs. 18–20), plus an evaluation against an OPF reference matched to the paper's problem.
* The multi-seed evaluation, and the R1 (paper, Remark 5) and R2 (extension) refinements (Section 9).

Results, over 5 seeds against the matched OPF:

* **Reproduction (paper protocol, Section 11):** 1,000 episodes × 24 steps, full-episode LSTM, ramping at 30% of P_max. The trained policy is +2.9% ± 0.9 above the matched AC-OPF and 97.2% feasible; with the paper's Remark 5 refinement (3 steps) it is 99.4% feasible at the same cost. After only 20 episodes it is +34% ± 15.
* **Improvement (R2) under the paper protocol:** +0.92% at K = 5 (1 ms per state) and +0.37% ± 0.31 at K = 200 (30 ms per state), 99.3% feasible.
* **Extended training (Section 9, not the paper's settings):** 5,000 steps without ramping, +3.5% (R1) and +1.8% ± 0.1 (R2, K = 200).

Next targets are listed in Section 15.
