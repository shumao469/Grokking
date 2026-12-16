# Grokking

The [strategy updates](strategy_updates/README.md) include the fixed-step update-schedule experiment, paired results from cart-pole and Reacher, and scripts for recalculating the cross-task contrasts.

Six training strategies for studying temporal generalization in a simulated robotic state observer. The experiment compares learning curves and paired closed-loop tracking, control effort and tracking-loss outcomes.

## Workflow

~~~mermaid
flowchart LR
  A[Paired simulation scenarios] --> B[Adaptive Kalman + dual context observer]
  B --> C[Training features and targets]
  C --> D[Six strategy arms + continuous baseline]
  D --> E[Validation-based checkpoint selection]
  E --> F[Fresh paired closed-loop evaluation]
  F --> G[Metrics and learning curves]
~~~

## Strategies

| Arm | Training or selection rule |
| --- | --- |
| continuous | Shared baseline with state and local PD-action losses |
| physics | Adds a chronological position–velocity consistency loss |
| mechanism_trigger | Activates the consistency loss when validation age sensitivity reaches the specified threshold |
| validation_trigger | Activates the consistency loss when validation improvement reaches the specified plateau criterion |
| mechanism_select | Selects a continuous-baseline checkpoint using validation error and age sensitivity |
| plasticity | Changes learning rate and weight decay midway through training |
| gated_adaptive | Learns a bounded, feature-conditioned residual gate with the consistency loss |

The experiment trains six arms and derives the checkpoint-selection arm from the continuous baseline. Three model seeds share the scenario protocol. Each evaluated observer controls its own plant trajectory using paired exogenous draws.

## Installation

1. Install Python 3.10 or later.
2. Create and activate a virtual environment.

   Windows PowerShell

   ~~~powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ~~~

   Linux or macOS

   ~~~bash
   python3 -m venv .venv
   source .venv/bin/activate
   ~~~

3. Install the dependencies.

   ~~~bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ~~~

   For a specific CUDA installation, select the matching PyTorch build from [the PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Reproduce the experiment

1. Run the lightweight environment and observer check.

   ~~~bash
   python -B scripts/smoke.py
   ~~~

2. Choose a fresh output directory. The default is runs/six.

   PowerShell

   ~~~powershell
   $env:GROKKING_RUN_DIR = "runs/my_run"
   ~~~

   Bash

   ~~~bash
   export GROKKING_RUN_DIR=runs/my_run
   ~~~

3. Train the strategy arms and run paired evaluation.

   ~~~bash
   python -B grokking_six/run.py
   ~~~

   The runner writes the protocol, checkpoint selections, learning curves and evaluation metrics to the output directory. The full experiment uses 1,600 updates per trained arm and three seeds. CUDA devices are selected automatically when available. Two devices are assigned by seed when the host exposes two or more CUDA devices.

4. Inspect the run.

   ~~~bash
   python -B scripts/summarize.py
   ~~~

   Plot the recorded learning curves.

   ~~~bash
   python -B scripts/plot_curves.py
   ~~~

   The files progress.json and eval_progress.json record stage progress. The file selection.json identifies selected checkpoints. The file evaluation.json contains scene-level outcomes and descriptive paired intervals. Files named curve_ARM_SEED.json contain training, validation and development learning metrics.

5. To evaluate a training run with selected checkpoints, use its output directory and run:

   ~~~bash
   python -B grokking_six/evaluate_six.py
   ~~~

   Evaluation writes its results when the output directory contains the selected checkpoints and is awaiting evaluation. Use a fresh output directory for each full experiment to preserve earlier protocols and results.

## Code map

~~~text
grokking_six/run.py                 strategy training and selection
grokking_six/evaluate_six.py        paired closed-loop evaluation
continuous_correction_aligned/     shared residual model and data collection
linear.py                          plant, sensors and Kalman observers
factorial_events.py                causal feedback simulation
factorial_model.py                 bounded residual observer
memory.py                          recurrent memory components
counterfactual_scan_v1.py           dual-context observer
ood_scan_v1.py                     shifted simulation scenarios
recurrence.py                      recurrent-context scenario generator
trajectory_metrics.py              tracking and control metrics
learning_diagnostic/runs/           supplied base observer checkpoints
scripts/                           environment check, summary and curve plotting
~~~

## Evaluation protocol

The scenarios cover joint process and measurement noise changes, dynamics switching and heavy-tailed measurement noise at 0, 40 and 80 ms delays. Training and validation scene IDs are separated from development evaluation IDs. Checkpoint selection uses validation metrics. The paired summary averages model seeds within each scene before scene-level bootstrap resampling. The reported intervals describe the development comparisons.

The supplied base checkpoints initialize the adaptive Kalman and dual-context observer used to collect training histories. New strategy checkpoints are produced by the training runner. Simulator truth provides training targets and evaluation metrics, while observer inputs use delivered measurements and causal history.
