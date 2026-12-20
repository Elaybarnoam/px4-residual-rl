# Residual reinforcement learning for PX4

**Recurrent acceleration feedforward for quadrotor position holding under wind disturbances**

[Quick start](#quick-start) · [Python API](#python-api) · [Methods](#control-design) · [Results](#experimental-results) · [Reproduction](#reproducing-the-experiments) · [Data](#data-and-provenance) · [Citation](#citation)

## Abstract

How much can a learned controller improve position holding when PX4 already compensates for wind? We study a three-axis correction added to the velocity PID output through PX4's existing MAVLink interface. A gated recurrent unit (GRU) observes position error, velocity and the previous correction at a nominal 20 Hz. We train it with recurrent proximal policy optimization (PPO) in PX4's Simulation in Hardware (SIH) simulator running on a desktop. PX4 retains state estimation, stabilization and motor allocation.

In four stress scenarios, the V2 residual reduced mean position root mean square error (RMSE) from **53.6 to 47.5 cm** relative to stock PX4. In a separate three-seed comparison, enforcing horizontal symmetry reduced mean RMSE by **0.97 cm** relative to matched training without symmetry. Most of that difference came from one seed. Across all 32 evaluation flights, **none** met the requirement of staying within 25 cm for 95% of the flight.

![Measured 3D position error during a wind reversal. Stock PX4 peaks at 2.10 m and V2 peaks at 1.84 m.](docs/reversal.png)

*At 15 s the north wind component changes from +4.5 to −4.5 m/s. The aircraft has already tilted to oppose the first wind. That thrust can briefly reinforce the new disturbance.* [Plotted samples](docs/data/reversal.csv) · [Flight metrics](docs/data/advanced.csv)

## Quick start

Run these commands from a checkout. The first command requires only Python 3.11 or newer. It validates the archived flight groups, integrates the two reversal traces and prints both RMSE tables.

```bash
python3 -m src.evaluation.reproduce
```

Expected means are 53.6 and 47.5 cm for stock PX4 and V2, then 46.96 and 45.99 cm for V3-A and V3-B. To regenerate the illustration, install Matplotlib and append `--figure results/reversal.png`.

| Goal | Requirements | Start here |
| --- | --- | --- |
| Check published results | Python and this checkout | Command above |
| Use a policy in Python | Python and the [package dependencies](pyproject.toml) | `python -m pip install .` and [Python API](#python-api) |
| Train or evaluate in SIH | Python environment and PX4 build tools | Steps 1–3 below |

The reference environment uses Apple Silicon, zsh and Micromamba. Installing the Python package alone does not build PX4 or download trained weights.

### 1. Create the Python environment

```bash
micromamba create -p "$PWD/.env" -f environment.yml
eval "$(micromamba shell hook --shell zsh)"
micromamba activate "$PWD/.env"
python -m pip install --no-deps .
python -m unittest discover -s tests -v
```

In a new terminal, repeat the shell hook and activation commands. The [environment file](environment.yml) pins the Python, NumPy, PyTorch, Gymnasium and pymavlink versions used here.

### 2. Build PX4 once

Install the [PX4 macOS build prerequisites](https://docs.px4.io/main/en/dev_setup/dev_env_mac). Keep the firmware checkout in a path without spaces. Skip this block if the same revision is already built and linked.

```bash
PX4_DIR="$HOME/.local/share/px4-controlling/PX4-Autopilot"
git clone https://github.com/PX4/PX4-Autopilot.git "$PX4_DIR"
git -C "$PX4_DIR" checkout 5e6c9a650aff1c8992cd6328a201c24dd2121334
git -C "$PX4_DIR" submodule update --init --recursive
make -C "$PX4_DIR" px4_sitl_sih
mkdir -p third_party
ln -s "$PX4_DIR" third_party/PX4-Autopilot
```

### 3. Fly, train and compare

Run the commands sequentially. The bridge needs localhost UDP ports 14540 for offboard commands and 19410 for ground truth. Each flight starts a fresh PX4 instance and waits for stable hover.

```bash
python -m src.evaluation.main --scenario hover
python -m src.train.main --episodes 20 --episode-seconds 30 \
    --structured-feedback --output checkpoints/demo
python -m src.evaluation.main --scenario gust --repeats 3
python -m src.evaluation.main --scenario gust --repeats 3 \
    --checkpoint checkpoints/demo/latest.pt
```

Omitting the checkpoint selects stock PX4. Compare the two timestamped result directories under `results/px4_baseline/` and `results/px4_residual/`. Each contains flight logs, plots, per-flight `summary.csv` and aggregate `scenario_summary.csv`. The demo trains a fresh policy. The reported experiments use the [longer schedule](#reproducing-the-experiments).

## Python API

After installing the package, the following example exercises both controller interfaces without starting PX4. The random model demonstrates tensor shapes only. For a trained policy, replace its construction with `PX4Residual.from_checkpoint("checkpoints/demo/latest.pt")`.

```python
import numpy as np
from px4_residual_rl.controllers import PX4Baseline, PX4Residual
from px4_residual_rl.models import GRUActorCritic

model = GRUActorCritic(observation_dim=9, structured_feedback=True)
policy = PX4Residual(model.eval(), max_acceleration=1.0)
observation = np.zeros(9, dtype=np.float32)
policy.reset()
action = policy.predict(observation)
assert action.shape == (3,) and np.all(np.abs(action) <= 1.0)
assert np.all(PX4Baseline().predict(observation) == 0)
```

| Call | Contract |
| --- | --- |
| `PX4Residual.from_checkpoint(path)` | Load a trusted project checkpoint on CPU, restoring architecture flags and action scale. |
| `policy.reset()` | Clear recurrent memory once at the start of each flight. Use one instance per independent vehicle. |
| `policy.predict(observation)` | Advance memory by one step. Supply one flat NED observation. Receive three float32 acceleration corrections in m/s². |
| `Environment.reset()` | Start a local SIH instance, take off and return the initial Gymnasium observation and info. |
| `Environment.step(action)` | Stream the command and return observation, reward, termination, truncation and info. Close the environment in a `finally` block. |

Import `Environment` from `px4_residual_rl.environment`. Pass `px4_path` explicitly when using an installed package outside the source tree. The installed commands `px4-residual-train` and `px4-residual-eval` accept `--px4-path`. The examples below use checkout modules so edits take effect immediately.

## Control design

### What must stay fixed?

The reference is a point 3 m above the takeoff origin. Coordinates are local North, East, Down (NED), so the target offset is $[0,0,-3]$ m. A successful hold stays within a sphere of radius 0.25 m for at least 95% of a completed flight.

Two errors matter. The controller sees $\mathbf p^*-\hat{\mathbf p}$, where the estimate comes from PX4's extended Kalman filter. The evaluator measures $\mathbf p^*-\mathbf p_{\rm true}$ using simulator ground truth. An estimator can report a small tracking error while the aircraft is physically displaced. The [coordinate conversion](src/environment/coordinates.py) projects SIH latitude, longitude and altitude into a local frame relative to the preflight origin.

### Where the correction enters

```mermaid
flowchart TD
    T[Position target] --> P[Position P]
    P -->|Velocity setpoint| V[Velocity PID]
    V -->|PX4 acceleration| S((+))
    T --> O[Position error, velocity, previous residual]
    O --> G[GRU actor]
    G -->|Bounded acceleration| S
    G -->|One step delay| O
    S --> F[Thrust vector and attitude setpoint]
    F -->|Attitude| A[Attitude and rate loops]
    F -->|Collective thrust| C[Control allocation]
    A -->|Torque| C
    C --> M[Motors and SIH dynamics]
    M --> E[Sensors and state estimation]
    E --> P
    E --> V
    E --> O
    E --> A
```

The EKF estimates how the vehicle is moving. The position controller computes how it should move. For one axis, with zero velocity feedforward and before saturation, [the pinned PX4 implementation](https://github.com/PX4/PX4-Autopilot/blob/5e6c9a650aff1c8992cd6328a201c24dd2121334/src/modules/mc_pos_control/PositionControl/PositionControl.cpp#L130-L155) gives

$$
v^* = K_{p,\mathrm{pos}}(p^*-\hat p), \qquad
a_{\mathrm{PID}} = K_{p,v}(v^*-\hat v)+I_v-K_{d,v}\dot{\hat v}.
$$

Here $I_v$ is the velocity integrator state. PX4 limits velocity, tilt and thrust and applies anti-windup. For example, if the target is west and the desired east velocity is −1 m/s while the vehicle is moving at −3 m/s, the proportional velocity term requests acceleration **east** to brake. Position error alone cannot determine the correction.

The [bridge](src/environment/px4_bridge.py) sends `SET_POSITION_TARGET_LOCAL_NED` with a fixed position, zero velocity feedforward, yaw zero and a three-axis acceleration term. The [offboard interface](https://docs.px4.io/main/en/flight_modes/offboard) lets PX4 sum the correction with its velocity controller output.

$$
\mathbf a^* = \mathbf a_{\mathrm{PID}} + \mathbf u_t, \qquad
\mathbf u_t = a_{\max}\tanh(\mathbf z_t).
$$

The default $a_{\max}$ is 1 m/s² **per axis**. This bounds the learned contribution. Total acceleration also depends on PX4, actuator limits and disturbances. The [baseline](src/controllers.py) sends $\mathbf u_t=\mathbf 0$ throughout the flight.

### Why learn this residual?

In steady wind the vehicle can have zero velocity and zero net acceleration while generating a substantial horizontal thrust. The velocity integrator can already compensate for persistent wind. The experiment asks whether recent motion helps the controller compensate sooner when wind changes.

| Design choice | Consequence |
| --- | --- |
| Adjust the velocity target | Changes the error the velocity PID tries to eliminate. The experiment aims to preserve PX4's requested return speed. |
| **Add acceleration feedforward** | Expresses the correction in the same frame and units as the disturbance response. PX4 still maps acceleration to thrust and attitude. |
| Command motors directly | Would require the policy to handle stabilization and actuator coordination already provided by PX4. |
| Train on expert action labels | Requires a target correction for each history. The simulator provides outcomes, but no unique optimal residual. |

The action is the correction itself. Its effects persist through velocity, position and PX4's integrator. A correction that reduces drift now can cause overshoot later. This motivates the long-horizon objective in [residual RL](https://arxiv.org/abs/1812.03201). The choice of intervention point is an engineering hypothesis. The experiments below do not compare every possible interface.

## Policy architecture

The standard observation is nine floating-point values, grouped into three NED vectors.

$$
\mathbf o_t = [\mathbf p^*-\hat{\mathbf p}_t,\ \hat{\mathbf v}_t,\ \mathbf u_{t-1}].
$$

The actor receives neither simulator wind nor true position. It also has no independent measurement of the baseline acceleration. Two identical observations can follow different wind histories. A [GRU](https://arxiv.org/abs/1406.1078) can use the sequence of estimated velocities and previous corrections to distinguish them. Whether memory improves over a feedforward policy remains an open ablation.

| [Network](src/models/gru_actor_critic.py) | Dimensions | Role |
| --- | --- | --- |
| Encoder | 9 → 64 → 64, SiLU | Embed the current observation |
| Shared GRU | 64 → 128 | Carry context between control steps, reset each flight |
| Actor | 128 → 64 → 3 | Predict a Gaussian mean with a separate learned log standard deviation per axis |
| Critic | 128 → 64 → 1 | Estimate expected discounted return from the history |
| Structured feedback | Four learned gains | Share horizontal position and velocity gains across North and East, use separate Down gains |

The nine-input model with structured feedback has **96,075 trainable parameters**, including the critic. The optional feedback path gives PPO a direct way to tune a linear response around hover. In the equation below $g_p$ and $g_v$ expand the shared gains over the three axes. The factor 4 is a fixed implementation scale.

$$
\boldsymbol\mu_t=f_\theta(h_t)+4\big[g_p\odot(\mathbf p^*-\hat{\mathbf p}_t)-g_v\odot\hat{\mathbf v}_t\big].
$$

Fresh training initializes the final actor layer and feedback gains to zero. The initial deterministic residual is zero, while sampled actions still explore. Training draws $\mathbf z_t$ from the Gaussian. Evaluation uses $\mathbf z_t=\boldsymbol\mu_t$. The controller discards the critic output, although the shared forward pass still computes it.

<details>
<summary>Experimental 15-input observation</summary>

The `--acceleration-observation` flag appends the filtered combined acceleration setpoint and the difference between filtered velocity-derived acceleration and that setpoint. The combined command already includes the residual. With structured feedback enabled, an additional pair of gains multiplies the innovation. This variant is separate from the nine-input comparisons below.

</details>

### V3-B and horizontal symmetry

A diagnostic feeds zero position error and velocity for 60 steps while returning each predicted residual as the next previous action. V3-A retained horizontal corrections of 0.251, 0.200 and 0.256 m/s² across seeds 42–44. This is a synthetic input test, not a measured hover drift.

V3-B processes two histories with shared weights and independent GRU states. Let $R=\mathrm{diag}(-1,-1,1)$ rotate every NED triplet in history $H$ by 180° about Down. Before applying tanh, the model combines its predictions as

$$
\mu_B(H)=\tfrac12[\mu(H)+R\mu(RH)], \qquad
V_B(H)=\tfrac12[V(H)+V(RH)].
$$

Because $R^2=I$, rotating the history rotates the mean and leaves the value unchanged. At horizontal rest the opposing horizontal terms cancel. The [tests](tests/test_v3.py) verify this property across recurrent steps. The construction doubles the recurrent histories, shares parameters and enforces only this particular rotation. It does not guarantee improved flight performance.

## Learning from flight

### Reward

After each action, the simulator supplies true position error $e$, true velocity $v$ and an armed/offboard termination flag $d$. The [per-step cost](src/environment/reward.py) is

$$
c_t=4\lVert e\rVert^2+0.5\lVert v\rVert^2+0.02\lVert u_t\rVert^2+0.05\lVert u_t-u_{t-1}\rVert^2
$$

$$
r_t=-c_t-w_d\max(0,\lVert e\rVert-0.25)^2-25d.
$$

Position and velocity penalize drift and movement. The action terms discourage large or rapidly changing corrections. The extra penalty increases the cost of excursions beyond the evaluation radius. It uses $w_d=0$ in the first training phase and 4 in V2 and V3. The reported runs multiply rewards by 0.05 for optimization and log the unscaled reward. A high reward and a successful hold are different criteria.

### How the critic changes the actor update

The [rollout buffer](src/train/rollout_buffer.py) stores the sampled latent action, log probability, value and scaled reward $r'_t$. With $m_t=0$ for a true termination and 1 otherwise, [generalized advantage estimation](https://arxiv.org/abs/1506.02438) runs backward through each flight.

$$
\delta_t=r'_t+\gamma m_t V_{t+1}-V_t,\qquad
A_t=\delta_t+\gamma\lambda m_t A_{t+1}.
$$

A time limit bootstraps from the final observation. A disarm or loss of offboard mode stops the bootstrap. The value target is the original $A_t+V_t$. The actor uses advantages normalized over valid steps and held fixed during the update.

For the probability ratio $\rho_t=\pi_\theta(u_t\mid H_t)/\pi_{\rm old}(u_t\mid H_t)$, [PPO](https://arxiv.org/abs/1707.06347) maximizes the clipped surrogate

$$
L_{\pi}=\mathbb E_t\left[\min\left(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right].
$$

The [trainer](src/train/recurrent_ppo.py) stores the sampled latent action $z$ so it can compute the transformed log probability without inverting tanh. For independent axes the change of variables gives

$$
\log\pi(u\mid H)=\sum_i\left[\log\mathcal N(z_i;\mu_i,\sigma_i^2)-\log a_{\max}-\log(1-\tanh^2 z_i)\right].
$$

The Jacobian cancels in the PPO ratio for a fixed transform and sampled action. It still matters for the entropy estimate. The optimizer minimizes $-L_\pi+0.5L_V-0.001\mathcal H$, where $L_V$ is value MSE and $\mathcal H$ is sampled action entropy. The critic changes the weighting of actor updates through the advantage. Its own loss also updates the shared encoder and GRU. Actor gradients do not pass through the stored advantage calculation.

| Setting | V3 value |
| --- | --- |
| Optimizer | Adam, learning rate 0.0003, gradient norm cap 0.5 |
| Discount and GAE | 0.99 and 0.95 |
| PPO clipping and target KL | 0.2 and 0.03 |
| Update | Up to 8 epochs over 8 complete flights, final batch of 4 |
| Rollout | 400 requested steps per flight at 20 Hz with 4× requested SIH speed |

Optimization starts after SIH closes, so replaying sequences cannot interrupt setpoint streaming. Each flight starts from a fresh hidden state. Padded steps are masked. The simulator runs asynchronously, so 400 steps may cover a different amount of simulated time across flights.

## Experimental results

### Protocol

The [standard suite](src/evaluation/scenarios.py) consists of five 30-second flights covering calm hover, 1 and 3 m/s north winds, a two-second gust and a direction change. The table below uses the separate **advanced** development suite. The disturbance clock starts after takeoff and stabilization.

| Scenario | Duration | Applied disturbance |
| --- | ---: | --- |
| Diagonal wind | 35 s | North and east components of 3.2 m/s each from 5 to 25 s |
| Wind reversal | 35 s | North component +4.5 m/s at 5 s, −4.5 m/s at 15 s, calm at 25 s |
| Rapid gusts | 35 s | Nine vector changes between 5 and 24 s, including two calm intervals |
| Mass and wind | 40 s | Mass increases from 1 to 1.2 kg at 5 s, diagonal wind begins at 10 s, both reset at 25 s |

The mass test changes only SIH mass. Inertia and center of gravity stay fixed. The evaluator integrates squared 3D error over SIH timestamps using the trapezoidal rule. This weights irregularly spaced samples by the time they represent.

$$
\mathrm{RMSE}_p=\sqrt{\frac{1}{T}\int_0^T\lVert\mathbf p_{\rm true}(t)-\mathbf p^*\rVert_2^2\,dt}.
$$

[Metrics](src/evaluation/metrics.py) also include peak distance, RMS speed, time within tolerance and recovery. Recovery starts at the end of the disturbance and measures time to the first entry within 25 cm sustained for at least two seconds. A blank recovery time means that no qualifying recovery was observed or the scenario has no recovery event.

### Stock PX4 vs V2

| Position RMSE | Stock PX4 | PX4 + V2 |
| --- | ---: | ---: |
| Diagonal wind | 47.3 cm | 42.1 cm |
| Wind reversal | 77.2 cm | 69.6 cm |
| Rapid gusts | 57.4 cm | 53.4 cm |
| Mass and wind | 32.6 cm | 25.0 cm |
| **Equal-weight mean** | **53.6 cm** | **47.5 cm** |

The relative reduction is **11.4%**, computed from unrounded scenario means. Mean peak distance fell from 1.317 to 1.159 m and mean RMS speed from 0.325 to 0.306 m/s. Mean time within 25 cm increased from 47.0% to 49.1%.

The reversal trace shows why a single score is insufficient. Peak error fell from 2.10 to 1.84 m, yet the fraction within 25 cm fell from 26.7% to 19.2%. Squaring the error gives a large excursion more influence than several smaller misses. If the application requires continuous precision, the tolerance metric deserves its own acceptance criterion.

### Does symmetry help?

Each row compares the two final policies on the same four schedules, with one flight per scenario per policy. A negative difference favors V3-B.

| Training seed | V3-A mean RMSE | V3-B mean RMSE | B − A |
| --- | ---: | ---: | ---: |
| 42 | 48.20 cm | 48.34 cm | +0.14 cm |
| 43 | 44.96 cm | 44.49 cm | -0.48 cm |
| 44 | 47.72 cm | 45.15 cm | -2.57 cm |
| Mean | 46.96 cm | 45.99 cm | -0.97 cm |

Across 24 completed V3 flights, V3-B reduced mean RMSE by 0.97 cm (2.1%) relative to V3-A. Seed 44 accounts for most of the difference. Differences use unrounded scores. Mean peak error fell from 1.13 to 1.08 m, while time within tolerance fell from 47.2% to 46.3%. None of the 24 flights met the 95% hold criterion.

The symmetry constraint removed the synthetic bias by construction. Its effect on tracking is less clear. B changes both the actor and the critic, and each seed has just one flight per scenario. A useful next experiment would keep the critic fixed and repeat the comparison with reversed wind directions.

### Limits of the evidence

- The stock and V2 measurements come from an earlier evaluation session. They provide context for the A/B experiment. All sessions use the same named scenarios, but PX4 sensor randomness and timing vary.
- The original V3 evaluation attempted 24 flights. A fixed step cap cut 22 short and two timed out during startup. The V3 comparison uses completed reruns only. The corrected [evaluator](src/evaluation/main.py) waits for simulated elapsed time and fails on stalled clocks or incomplete coverage. Training retains fixed-length rollouts.
- The three V3 seeds start from one shared V2 checkpoint. They measure fine-tuning variability. The stress suite has informed development, so an independent test suite is still needed.
- A lower simulation RMSE establishes neither closed-loop stability nor suitability for hardware. Comparisons against tuned classical gains, a feedforward network and learned linear feedback alone are still needed to isolate the GRU's contribution.

## Reproducing the experiments

The repository includes [per-flight summaries](docs/data/advanced.csv) and the [reversal trace](docs/data/reversal.csv). Model weights, firmware, raw telemetry and the Python environment stay local. The commands below recreate the training recipe. Exact trajectories can differ across runs.

| Phase | Starting point | Training |
| --- | --- | --- |
| Round 2 | Fresh nine-input GRU with structured feedback | 30 flights, 18 s requested, winds up to 3 m/s |
| V2 | Round 2 weights, fresh optimizer | 24 flights, 4 per update, curriculum up to 4.5 m/s |
| V3-A | V2 weights, fresh optimizer | Balanced training across opposite wind directions |
| V3-B | Same V2 weights | Same schedules as A plus actor symmetry and critic averaging |

<details>
<summary>Train the starting policy and V2, then evaluate both controllers</summary>

```bash
python -m src.train.main --episodes 30 --episode-seconds 18 --speed-factor 4 \
    --structured-feedback --reward-scale .05 --learning-rate .002 \
    --initial-log-std -1.4 --update-epochs 8 --output checkpoints/residual_round2

python -m src.train.main --resume checkpoints/residual_round2/latest.pt \
    --episodes 24 --episodes-per-update 4 --episode-seconds 20 --speed-factor 4 \
    --structured-feedback --curriculum --max-wind 4.5 --reward-scale .05 \
    --deviation-weight 4 --learning-rate .0015 --update-epochs 12 \
    --reset-optimizer --output checkpoints/residual_round4_batched

python -m src.evaluation.main --scenario advanced
python -m src.evaluation.main --scenario advanced --checkpoint checkpoints/residual_round4_batched/latest.pt
```

</details>

### Paired V3 run

```bash
# Start after V2 exists. Run the same command to resume an interrupted experiment.
python -m src.train.v3
```

In a second terminal with the same environment, run `python -m src.train.v3_status` to check matched batches, bias and evaluation coverage. Use a new `--root` if you change the experiment.

The [runner](src/train/v3.py) alternates A and B every eight flights. Each variant completes 300 additional flights per seed (42, 43, 44), giving 1,800 flights and 720,000 training transitions across both variants. [Paired schedules](src/environment/disturbances.py) reverse horizontal wind while preserving mass and timing. The wind ceiling rises from 3.5 to 4.5 m/s after 80 flights and to 6 m/s after 160. The final four flights form a smaller batch.

The recommended comparison uses the final checkpoint of each seed. Each batch directory under `checkpoints/v3/seed_<seed>/<A or B>/<flight count>/` contains the model, optimizer state, training log and configuration. The final directory also contains the advanced evaluation. An evaluation labeled `completed` has valid coverage. Check the separate `success` field for the actual hold requirement.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing PX4 checkout | Verify `third_party/PX4-Autopilot/Makefile` or supply `--px4-path` to the single-run training or evaluation CLI. |
| Startup telemetry timeout | Close competing PX4 or offboard clients. Evaluation allows three startup attempts and records the count. In-flight failures remain in the report. |
| Output directory already exists | Use a fresh training output directory. For single-run continuation pass `--resume` with the original architecture flags and the number of additional episodes. |
| No trained weights | Start with the stock hover command. Run the V2 recipe before launching the paired runner. |

## Data and provenance

The archived [flight table](docs/data/advanced.csv) contains one row per completed flight. Its 32 rows comprise four stock PX4 flights, four V2 flights and 24 V3 flights. The [trace file](docs/data/reversal.csv) contains only elapsed time and scalar displacement for the PX4 and V2 reversal flights. Raw positions, model weights and other trajectories are excluded. Only these two RMSEs can be recomputed from individual samples in the repository. The remaining tables aggregate recorded flight metrics.

| Fields | Meaning |
| --- | --- |
| `model`, `seed`, `scenario` | Unique flight key in this snapshot. Blank seed identifies an earlier single-policy reference run. |
| `run` | UTC timestamp identifying the evaluation directory. Flights in one suite share this identifier. |
| `duration_s`, `time_s` | Measured flight duration and elapsed trace time in SIH seconds, respectively. |
| `position_error_m`, `position_rmse_m`, `max_deviation_m` | Instantaneous Euclidean distance, time-weighted RMS distance and maximum distance, in metres. |
| `velocity_rmse_mps` | RMS speed in metres per second. |
| `time_within_tolerance_fraction`, `success` | Fraction from 0 to 1 within the target sphere and the resulting pass flag. |
| `recovery_time_s` | Seconds to sustained recovery. An empty cell is missing or inapplicable, never zero. |

For a new experiment, record the software and PX4 commits, training configuration, seed, checkpoint identity and all attempted evaluations. Keep failed attempts alongside successful reruns. The [snapshot checker](src/evaluation/reproduce.py) expects the exact design above. Use the [general evaluator](src/evaluation/main.py) for new flights.

## Code map

| Entry point | Responsibility |
| --- | --- |
| [Environment](src/environment/environment.py) · [Simulator](src/environment/simulator.py) · [Bridge](src/environment/px4_bridge.py) | Start SIH, establish hover, stream setpoints and read telemetry |
| [Controllers](src/controllers.py) · [Actor-critic](src/models/gru_actor_critic.py) | Select the baseline or deterministic recurrent policy |
| [Training](src/train/main.py) · [Configuration](src/train/config.py) · [PPO](src/train/recurrent_ppo.py) | Collect trajectories, update parameters and save checkpoints |
| [Evaluation](src/evaluation/main.py) · [Metrics](src/evaluation/metrics.py) | Schedule disturbances, check coverage and summarize ground truth |
| [Tests](tests/) | Verify recurrent symmetry, paired schedules, timeouts and clock behavior |

## Research context

- [PX4 multicopter controller diagrams](https://docs.px4.io/main/en/flight_stack/controller_diagrams) describe the underlying cascaded control loops.
- Johannink et al., [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201), motivate combining a conventional controller with learned corrections.
- Cho et al., [Learning Phrase Representations using RNN Encoder–Decoder](https://arxiv.org/abs/1406.1078), introduce the gated recurrent unit used for history encoding.
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) and [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), describe the advantage estimator and policy objective used here.


## Citation

Use [CITATION.cff](CITATION.cff) for software metadata. Include the Git commit, PX4 revision and scenario set with any reported result. The code and data are maintained in a private repository. Access to the repository is required to retrieve them.
