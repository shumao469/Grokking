# Strategy updates and task comparisons

This folder collects the six approaches in Fig. 1, the follow-up update-schedule experiment, and evaluations on two additional simulated tasks. The original six-strategy runner remains in `grokking_six/`.

## Results and interpretation

The initial screen used three seeds and 12 paired scenarios per condition. Track training records curves and supplies the continuous reference. Physics loss adds a kinematic constraint. Progress trigger activates it using validation age sensitivity. Checkpoint choice selects among checkpoints with similar validation loss. Update schedule changes learning rate and weight decay. Adaptive policy uses a bounded context-conditioned residual gate. The validation-trigger arm is an additional comparator.

The initial update-schedule selections occurred before the schedule changed. The follow-up compared four optimizer settings at update 1,600 on 64 new paired double-integrator scenes. The learning-rate main effect averages the two weight-decay contrasts. At 80 ms the tracking changes were −0.79% (joint noise), −1.45% (dynamics switch) and −1.18% (heavy-tailed noise). Under the dynamics switch, control effort increased by 1.84% at 80 ms.

In a separate double-integrator comparison with common preprocessing, physics loss reduced the squared-control integral by 1.53%, 1.42% and 2.01% at 0, 40 and 80 ms in 192 paired scenes under joint noise. Tracking RMSE increased slightly. Three fixed backbones each had three nested residual fits.

The cart-pole and Reacher extensions use six and three new model seeds respectively. Cart-pole has 96 paired evaluation scenes and Reacher has 48. Both compare physics and learning-rate main effects under joint, dynamics and sensor changes. Calibration uses separate scenes. Effects vary by task and preprocessing. The Reacher training and validation scenarios were reused. All tasks are simulated.

At 80 ms, the following tracking changes summarize the dynamics-switch comparisons. Negative values indicate lower RMSE.

| Task | Physics loss | Learning-rate adjustment |
|---|---:|---:|
| Double integrator | −1.55% | −1.45% |
| Cart-pole | +3.87% | +1.90% |
| Reacher | +1.24% | −0.52% |

The double-integrator physics result in this table compares the physics arm with the continuous baseline. The learning-rate result is a factorial main effect. The cart-pole and Reacher columns use factorial main effects for both factors, with common calibrated settings. Reacher torque is sampled at control steps and multiplied by the step duration. Cart-pole and double-integrator control integrals use their respective force and control units.

## Recompute the comparisons

1. Install the repository requirements with `python -m pip install -r requirements.txt`.
2. From the repository root run `python -B strategy_updates/analyze.py --draws 10000 --out runs/strategy_effects.json` after creating the `runs` directory.
3. Compare the output with `strategy_updates/data/cartpole_analysis.json` and `reacher_analysis.json`. The script uses shared scene and seed resampling; its random draws differ from the original cart-pole analysis. Relative effects use the base-arm mean. Failure differences are proportions.
4. Inspect `data/initial_six.json`, `double_integrator_factorial.json`, `double_integrator_physics.json` and `cartpole_calibration_comparison.json` for the original summaries and interval definitions. The compressed files contain paired rollout metrics used for the cross-task recalculation.

To train and evaluate the double-integrator update schedule again, run `python -B strategy_updates/train_update_schedule.py`. Set `GROKKING_FACTORIAL_DIR` to choose a fresh output directory. The four arms share initialization and minibatch order within each seed. At step 800, the learning-rate and weight-decay factors change independently. All arms are evaluated at step 1,600. The runner uses the shared observer in `continuous_correction_aligned/`.

The task extensions use task-specific simulators and calibration pipelines. The bundled metrics permit statistical reanalysis. Repeating simulator training requires the corresponding simulator and task implementation. Reported intervals describe the sampled scenes and seeds. Zero observed failures do not establish zero failure risk. The experiments assess transfer across specified shifts and do not establish a grokking transition in these robot tasks.
