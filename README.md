# SafeGraph-CAV

SafeGraph-CAV is a lightweight Python/PyTorch research framework for secure
longitudinal vehicle platooning under noisy and adversarial V2V communication.
It is designed for controlled comparative experiments, not high-fidelity
vehicle simulation.

## Research Objective

The repository tests whether a physics-regularized graph trust model can improve
closed-loop platoon safety and stability over raw CACC, sensor-only ACC,
chi-square reliability weighting, and message-residual trust.

The neural model is not a passive attack classifier. Its output is an
intermediate control interface:

```text
V2V messages at time t
  -> dynamic communication graph
  -> edge trust estimator
  -> W_t in [0, 1]^(N x N)
  -> trust-weighted predecessor state
  -> CACC command
  -> vehicle dynamics at t + dt
```

For follower `i`, the simulator computes:

```text
x_trust_i(t) =
    sum_j w_ij(t) x_msg_j(t)
    / (sum_j w_ij(t) + eps)

u_i(t) = CACC(x_i(t), x_trust_i(t))
```

`W_t` is saved in `trust_scores.npz` at every timestep using the convention
`W_t[i, j] = w_ij` for receiver `i` and sender `j`. The resulting
`trusted_predecessor_states` are saved in `trajectories.npz`. For all non-oracle
methods, online control uses only messages, communication metadata, state
history, and noisy local sensing. Attack labels are used only for training,
offline trust metrics, and the explicitly named oracle upper bound.

## Installation

```bash
pip install -r requirements.txt
```

The code uses plain PyTorch and does not require PyTorch Geometric, MATLAB,
Simulink, SUMO, ROS, or an external vehicle simulator.

## Methods

- `raw_cacc`: uniform trust over received/held V2V messages
- `no_v2v_acc`: local sensor-only ACC fallback
- `chi2_cacc`: chi-square V2V/sensor consistency reliability
- `residual_trust_cacc`: finite-difference kinematic residual trust
- `gnn_trust_cacc`: learned edge trust
- `safegraph_cacc`: learned edge trust trained with physics regularization
- `shielded_safegraph_cacc`: SafeGraph plus transparent runtime safety checks
- `oracle_trust_cacc`: label-based upper bound, not a fair deployable baseline

## Attacks

The channel supports position, velocity, and acceleration FDI; replay; delay;
packet loss; spoofing; collusion; smooth kinematically plausible stealth
messages; and seeded mixed attacks. The simulator keeps true physical state,
corrupted V2V state, and noisy local sensor estimates separate.

## Quick Start

```bash
python scripts/run_single.py \
  --method raw_cacc \
  --attack none \
  --seed 0 \
  --config configs/base.yaml \
  --output results/sanity
```

```bash
python scripts/run_baselines.py \
  --methods raw_cacc no_v2v_acc chi2_cacc residual_trust_cacc \
  --attacks none fdi_position replay delay packet_loss \
  --seeds 0 1 2 \
  --output results/baselines
```

## Train SafeGraph

```bash
python training/train_safegraph.py \
  --config configs/base.yaml \
  --epochs 20 \
  --output checkpoints/safegraph.pt
```

Training uses edge cleanliness as the supervised target and adds a physics
penalty that discourages high trust on messages with large kinematic residuals.
Collusion and stealth are intentionally omitted from the default training set
so they can be used as harder generalization tests.

## Main Comparison

```bash
python scripts/run_all.py \
  --config configs/base.yaml \
  --methods raw_cacc no_v2v_acc chi2_cacc residual_trust_cacc gnn_trust_cacc safegraph_cacc shielded_safegraph_cacc oracle_trust_cacc \
  --attacks none fdi_position fdi_velocity fdi_acceleration replay delay packet_loss collusion stealth mixed \
  --seeds 0 1 2 3 4 \
  --checkpoint checkpoints/safegraph.pt \
  --output results/main
```

## Ablation, Aggregation, and Plots

```bash
python scripts/run_ablation.py \
  --config configs/base.yaml \
  --seeds 0 1 2 3 4 \
  --checkpoint checkpoints/safegraph.pt \
  --output results/ablation

python evaluation/aggregate_results.py \
  --results_dir results/main \
  --out_csv results/main/summary.csv \
  --out_latex results/main/summary_latex.tex

python evaluation/plots.py \
  --results_dir results/main \
  --out_dir results/main/figures
```

## Outputs

Each run directory contains:

- `config_used.yaml`: exact reproducibility snapshot
- `metrics.json` and `metrics.csv`: scalar results
- `trajectories.npz`: time, vehicle states, controls, shield activations
- `trust_scores.npz`: `W_t`, clean-edge labels, and edge masks
- `figures/`: trajectory and trust visualizations for single runs

Aggregated CSVs report control quality, safety, empirical string stability,
trust quality, calibration, shield use, and runtime. Primary interpretation
should focus on closed-loop spacing error, minimum gap/TTC, unsafe violations,
collisions, and disturbance amplification. Detection scores are secondary.

## Metrics

Control metrics include RMS/max spacing error, velocity error, acceleration,
jerk, and input energy. Safety metrics include minimum gap, unsafe-gap and TTC
violations, collisions, and crash penetration. Empirical string stability is
reported through per-vehicle maximum errors and disturbance amplification.
Trust metrics include BCE, MSE, precision, recall, F1, ROC-AUC, false trust,
false alarm, and calibration error. Neural inference time is measured per step.

## Google Colab

Clone or upload the repository, install `requirements.txt`, and run the same
commands above from the repository root. CPU execution is supported; a GPU is
optional for training.

## Tests

```bash
pytest tests/
```

## Known Limitations

- The model is a simple discrete-time longitudinal platoon, not a validated
  vehicle dynamics or radio propagation simulator.
- String stability is evaluated empirically; no formal proof is claimed.
- The safety shield is intentionally simple and is not a formal control barrier
  function.
- Learned performance depends on synthetic scenario coverage and may not
  transfer to real V2V data without retraining and validation.
- The same checkpoint architecture is used by the GNN and SafeGraph controller
  interfaces; ablation claims require separately trained checkpoints with the
  corresponding loss settings.

The framework does not hardcode improvements. Cases where SafeGraph loses to a
strong chi-square baseline remain visible in the saved results.
