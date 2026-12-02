# Visual Distractors vs. Robot Manipulation Success

A study in Isaac Sim / Isaac Lab of how **visual distractors** affect an **image-based imitation-learning
policy** on a Franka cube-stacking task.

The policy only sees camera images plus proprioception, never object poses. We add distractor objects that change
the images but not the physics, and we compare success over **paired** episodes: the same initial states in every
condition.

We report three things:
- **Whether** distractors hurt.
- **Which property** of a distractor hurts.
- **How the policy fails**: which milestone it reaches, and how much inference it spends before failing.

![C0–C3 at step 200, same seed](media/grid_seed1000_step200.png)

*Seed 1000 at step 200, with each tile showing the table camera and the wrist camera. Top left is C0 (original), top
right C1 (+2 ordinary), bottom left C2 (+5 ordinary), bottom right C3 (+5 target-similar). Videos are in
[`media/`](media/).*

## Summary

- **Distractors cut success sharply, and more distractors cut it further.** Success falls from 77% with no
  distractors to 47% with 2 ordinary objects and 14% with 5 (150 paired episodes per condition, p < 0.001).
- **Cubes shaped like the targets but in ordinary colours are the most harmful distractor.** They bring success
  down to 5%. Target-like colours on ordinary shapes are no worse than ordinary distractors.
- **The policy does not compute more slowly; it gets lost.** One policy call takes about 6 ms in every condition.
  Failed episodes almost always time out after partial progress, and **69–81% of their inference is spent after
  the last milestone was reached**.
- **The simulator is not deterministic.** Rerunning a seed gives the same outcome in 68–94% of cases, so every
  Task A result is pooled over three independent runs.
- **A second task confirms the main effect but not the shape effect.** On a shorter task (place red on blue),
  five distractors still cut success from 98% to 36–44%, but all distractor types hurt about equally.

## Project phases

| Phase | Question | Status |
|---|---|---|
| 0. Setup | Can we train an image-only policy in Isaac Lab 3.0 on an RTX 5090? | done |
| 1. Main experiment | Do distractors reduce success? Does the number of distractors matter? (C0–C3) | done (3 runs × 50 episodes) |
| 2. Distractor type | For target-similar distractors, does shape or colour matter? (C4, C5: 2×2 ablation) | done (3 runs × 50 episodes) |
| 2b. Failure and effort analysis | Where does the policy fail, and how much inference does it spend before failing? | done (runs 2 and 3, instrumented) |
| 4. Second task | Do distractors affect a different task in the same way? (Task B: place red on blue) | done (50 episodes per condition) |
| 3. Mitigation | Does training with random distractors make the policy robust? | planned, after phase 4 |

Phase 4 was moved ahead of phase 3 after feedback on the midterm report, which asked for results across different
tasks, with and without distractors.

## Performance metrics

| Metric | Definition | Why we use it |
|---|---|---|
| Success rate | Share of episodes in which the simulator's success check fires before the horizon (800 steps for Task A) | Main measure of task performance |
| 95% confidence interval | Wilson score interval of the success rate | Reliable for small samples and rates near 0 or 1 |
| Paired test | Exact McNemar test on episodes with the same run and seed in two conditions | The conditions share initial states, so only the discordant pairs carry information |
| Failure mode | Each failed episode is labelled as timeout or cube drop, together with the last milestone reached (grasp red, stack red, grasp green) | Shows *where* the policy fails, not only *how often* |
| Milestone timing | Step at which each milestone is first reached | Shows whether distractors slow the policy down before it fails |
| Wrong-object approach | First step at which the gripper closes low and near a distractor (heuristic) | Indicates whether the policy confuses a distractor with a target |
| Policy calls | Number of policy calls per successful or failed episode (one call per control step) | Inference workload; it does not depend on the GPU load |
| Inference latency | Time of one policy call (mean and 95th percentile), measured with `torch.cuda.synchronize()` | Cost of one decision; checks whether clutter makes inference slower |
| Unproductive inference | Share of a failed episode's inference spent after its last milestone | Compute spent without progress |
| Run-to-run agreement | Share of seeds with the same outcome in two runs of the same condition | Measures simulator non-determinism |
| Retries | Process launches, restarts after a cube drop, crashes and discarded episodes | Reliability of the evaluation itself |

## Phase 0: setup

| | |
|---|---|
| Task A | `IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor` (Isaac Lab 3.0): stack red on blue, then green on red |
| Policy | robomimic BC-RNN-GMM, ResNet18 + SpatialSoftmax encoders |
| Observations | `table_cam` + `wrist_cam` RGB (200×200), `eef_pos`, `eef_quat`, `gripper_pos` (no object poses) |
| Training data | 1000 demos generated with Isaac Lab Mimic from the official Franka stack teleop dataset |
| Training | 600 epochs planned; interrupted at about epoch 480 |

The checkpoint was selected on C0 with 6 episodes each (`results/checkpoint_selection/`):

| Epoch | 200 | 300 | 400 | 480 |
|---|---|---|---|---|
| C0 success | 0/6 | 3/6 | 1/6 | 5/6 |

Epoch 480 is used throughout.

## Phases 1 and 2: conditions and success rates

All conditions use 5 distractors unless noted. C2–C5 share the same 5 positions and orientations, so they differ
only in shape and/or colour.

| Condition | Distractors | Shape | Colour |
|---|---|---|---|
| C0 | none | – | – |
| C1 | 2 ordinary objects | ordinary | ordinary |
| C2 | 5 ordinary objects | ordinary | ordinary |
| C3 | 5 target-similar cubes | cube, same size as targets | target-like (hue-shifted red/green/blue) |
| C4 | ablation | cube, same size as targets | ordinary |
| C5 | ablation | ordinary | target-like |

**Results.** Each condition has 150 episodes: seeds 1000–1049, each run three times (runs 1–3). Paired
comparisons match the same run and seed.

| Condition | Success | Rate (95% Wilson CI) | Run 1 | Run 2 | Run 3 | vs. C0 (paired, exact McNemar) |
|---|---|---|---|---|---|---|
| C0 | 116/150 | **0.77** (0.70–0.83) | 0.86 | 0.72 | 0.74 | – |
| C1 | 71/150 | **0.47** (0.40–0.55) | 0.46 | 0.50 | 0.46 | 61 lost, 16 gained, p < 0.001 |
| C2 | 21/150 | **0.14** (0.09–0.21) | 0.16 | 0.10 | 0.16 | 97 lost, 2 gained, p < 0.001 |
| C3 | 23/150 | **0.15** (0.10–0.22) | 0.10 | 0.18 | 0.18 | 97 lost, 4 gained, p < 0.001 |
| C4 | 8/150 | **0.05** (0.03–0.10) | 0.00 | 0.06 | 0.10 | 109 lost, 1 gained, p < 0.001 |
| C5 | 24/150 | **0.16** (0.11–0.23) | 0.16 | 0.12 | 0.20 | 97 lost, 5 gained, p < 0.001 |

<img src="media/success_rates.png" width="640">

**Shape × colour ablation (phase 2).** Success rates with 5 distractors:

| | ordinary colours | target-like colours |
|---|---|---|
| **ordinary shapes** | C2: 0.14 | C5: 0.16 |
| **cube shape** | C4: **0.05** | C3: 0.15 |

| Paired comparison | Change | Only first succeeds | Only second succeeds | p |
|---|---|---|---|---|
| C2 vs C4 | shape → cube | 19 | 6 | **0.015** |
| C2 vs C5 | colour → target-like | 12 | 15 | 0.70 |
| C5 vs C3 | shape → cube | 12 | 11 | 1.0 |
| C4 vs C3 | colour → target-like | 7 | 22 | **0.008** |

Interpretation:
- **Target-like colours alone change nothing** (C2 ≈ C5).
- **A target-sized cube hurts the most when its colour is ordinary** (C4). Colouring the same cubes in
  target-like hues brings success back to the level of ordinary distractors (C3). C4 is the lowest condition in
  every run.
- **One possible explanation** is that the policy relies on cube shape to find objects. Ordinary-coloured cubes
  (white, black, yellow, purple, orange) then compete with the targets, while hue-shifted cubes remain easier to
  tell apart from the pure red, green and blue targets. This explanation is not confirmed.

## Phase 2b: how the policy fails, and inference effort

These numbers are from runs 2 and 3 (100 episodes per condition), which log every policy call. They are in
`results/combined/effort.csv`, `failure_timing.csv` and `retries.csv`.

**Failure mode.** "Stuck after" is the last milestone reached before failing. "Wrong object" counts failed
episodes in which the gripper closed over a distractor.

| Condition | Failures | Timeout | Cube dropped | Stuck after stacking red | Stuck after grasping green | Wrong object | First wrong-object approach (mean step) |
|---|---|---|---|---|---|---|---|
| C0 | 27 | 27 | 0 | 9 | 17 | 0 | – |
| C1 | 52 | 46 | 6 | 21 | 27 | 4 | 450 |
| C2 | 87 | 78 | 9 | 29 | 54 | 13 | 388 |
| C3 | 82 | 75 | 7 | 37 | 37 | 26 | 336 |
| C4 | 92 | 87 | 5 | 37 | 46 | 17 | 359 |
| C5 | 84 | 78 | 6 | 32 | 48 | 13 | 358 |

The remaining few failures stopped earlier, at "nothing reached" or "red grasped".

**Milestone timing.** Mean step at which each milestone is first reached, over episodes that reach it:

| Condition | Grasp red | Stack red | Grasp green | Success (end) |
|---|---|---|---|---|
| C0 | 40 | 97 | 182 | 254 |
| C1 | 41 | 106 | 201 | 322 |
| C2 | 44 | 141 | 270 | 391 |
| C3 | 54 | 134 | 300 | 482 |
| C4 | 54 | 133 | 276 | 527 |
| C5 | 46 | 119 | 260 | 407 |

**Inference effort.** Timings use `torch.cuda.synchronize()` around each policy call. The first CUDA call is
excluded by a warm-up pass. The RTX 5090 was shared with other users' jobs during most of runs 2 and 3, so the
absolute latencies are upper bounds: the env-step time rose from about 55 ms to about 100 ms. The call counts and
the shares are not affected.

| Condition | ms per policy call | Policy calls per success | Policy calls per failure | Inference s per failure | Share of failure inference after last milestone |
|---|---|---|---|---|---|
| C0 | 5.6 | 254 | 800 | 4.5 | **0.78** |
| C1 | 6.0 | 322 | 764 | 4.6 | **0.81** |
| C2 | 7.1 | 391 | 783 | 5.6 | **0.69** |
| C3 | 6.8 | 482 | 778 | 5.3 | **0.74** |
| C4 | 6.8 | 527 | 788 | 5.3 | **0.75** |
| C5 | 6.7 | 407 | 775 | 5.2 | **0.74** |

Findings:
- **Clutter does not make a policy call slower.** A call takes 5–7 ms, and one simulation and rendering step
  takes 55–100 ms, so the policy is never the bottleneck.
- **Clutter makes the policy slower to make progress.** Every milestone is reached later. A successful episode
  needs about twice as many policy calls with 5 target-sized cubes (482–527) as without distractors (254).
- **Failures are almost always timeouts after partial progress, not drops.** In runs 2 and 3, 391 of 424 failures
  were timeouts. The robot stacks red, often grasps green, and then stops making progress. About 540–630 policy
  calls, or 69–81% of the inference in a failed episode, are spent after the last milestone.
- **Target-similar cubes cause the most wrong-object approaches.** Twenty-six failed C3 episodes include a grasp
  attempt over a distractor, compared with 13 for ordinary objects (C2). With 5 distractors, the first such
  approach comes at about step 340–390, compared with step 450 with 2 ordinary objects (C1).

**Aborted and retried runs.** These are all evaluation process launches in runs 2 and 3.

| | Run 2 | Run 3 |
|---|---|---|
| Episodes | 300 | 300 |
| Process launches | 25 | 24 |
| Restarts after a real cube drop (by design, see Limitations) | 17 | 16 |
| Crashed launches (segfault, exit 139) | 2 | 1 |
| Episodes discarded as invalid and rerun | 0 | 1 |

Every lost episode was rerun automatically, and the logs are in `results/run{2,3}/eval_*/attempts.csv` and
`events.csv`. Run 1 predates this logging. In run 1, an evaluation bug was found and fixed (see Limitations), and
the affected episodes were rerun.

**Run-to-run agreement.** Share of seeds with the same outcome in two runs of the same condition:

| Runs | C0 | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|---|
| 1 vs 2 | 70% | 80% | 82% | 84% | 94% | 88% |
| 1 vs 3 | 68% | 88% | 80% | 84% | 90% | 88% |
| 2 vs 3 | 78% | 92% | 90% | 92% | 92% | 92% |

## Phase 4: second task

**Task B: place red on blue.** The robot picks up the red cube and places it on the blue cube. This is the first
half of Task A. It uses the same scene, cameras, robot and distractor conditions, so only the task changes: Task B
is shorter (about 100 demo steps instead of 239) and has one placement instead of two.

| | Task A | Task B |
|---|---|---|
| Goal | red on blue, then green on red | red on blue |
| Success check | `cubes_stacked` (3 cubes, released, at rest) | same check without the green cube |
| Demos | 1000 Mimic demos, 239 steps | the same 1000 demos, cut 10 steps after red is released on blue (100–108 steps) |
| Horizon | 800 steps | 335 steps (same horizon-to-demo-length ratio) |
| Policy | BC-RNN-GMM, same config | BC-RNN-GMM, same config, trained separately (500 epochs) |
| Checkpoint selection | C0, seeds 1000–1005 | C0, seeds 2000–2009 (no overlap with the evaluation seeds): epoch 200 0/10, 300–500 10/10, epoch 500 used |
| Evaluation | C0–C5, seeds 1000–1049, 3 runs | C0–C5, seeds 1000–1049, 2 runs (identical, see below) |

The green cube stays in the scene in Task B, where it acts as one more object that the policy has seen during
training.

**Results.** Task B was run twice on an otherwise idle GPU, and the two runs gave the same outcome for all 300
seed–condition pairs (even the step counts matched in 298 of 300 episodes). The second run therefore adds no new
information, and the table counts each seed once (50 episodes per condition). Paired tests compare conditions on
the same seed.

| Condition | Task A success (n=150) | Task B success (n=50) | Task B 95% CI | Task B vs. C0 (exact McNemar) | Share of C0 kept, A / B |
|---|---|---|---|---|---|
| C0 | 0.77 | **0.98** | 0.90–1.00 | – | – |
| C1 | 0.47 | **0.66** | 0.52–0.78 | 16 lost, 0 gained, p < 0.001 | 61% / 67% |
| C2 | 0.14 | **0.36** | 0.24–0.50 | 32 lost, 1 gained, p < 0.001 | 18% / 37% |
| C3 | 0.15 | **0.42** | 0.29–0.56 | 28 lost, 0 gained, p < 0.001 | 20% / 43% |
| C4 | 0.05 | **0.36** | 0.24–0.50 | 31 lost, 0 gained, p < 0.001 | 7% / 37% |
| C5 | 0.16 | **0.44** | 0.31–0.58 | 27 lost, 0 gained, p < 0.001 | 21% / 45% |

<img src="media/success_by_task.png" width="640">

Task B shape × colour ablation (50 pairs each): C2 vs C4 6/6, p = 1.0; C2 vs C5 9/13, p = 0.52; C5 vs C3 11/10,
p = 1.0; C4 vs C3 5/8, p = 0.58. None of the four comparisons is significant.

**Failure mode and effort in Task B** (50 episodes per condition; GPU idle, so the latencies are clean):

| Condition | Failures | Never grasped red | Stuck holding red | Red on blue, not released | Wrong object | Calls per success | ms per call (mean / p95) |
|---|---|---|---|---|---|---|---|
| C0 | 1 | 0 | 1 | 0 | 0 | 106 | 5.0 / 5.9 |
| C1 | 17 | 2 | 12 | 3 | 3 | 110 | 5.0 / 5.9 |
| C2 | 32 | 16 | 12 | 4 | 6 | 131 | 5.0 / 5.9 |
| C3 | 29 | 13 | 13 | 3 | 6 | 142 | 5.0 / 5.9 |
| C4 | 32 | 17 | 14 | 1 | 8 | 142 | 5.0 / 5.9 |
| C5 | 28 | 7 | 16 | 5 | 7 | 121 | 5.1 / 6.1 |

"Never grasped red", "stuck holding red" and "not released" are the last milestone reached; "wrong object" counts
failed episodes in which the gripper closed over a distractor. One C2 failure was a cube drop; all other failures
were timeouts.

Findings:
- **Distractors hurt both tasks, by about the same number of percentage points.** Five distractors remove 54–62
  points of success in Task B and 61–72 points in Task A; two distractors remove about 30 points in both.
- **The shorter task keeps a larger share of its clean performance.** With five distractors Task B keeps 37–45% of
  its C0 success, Task A only 7–21%. A two-stage task has two chances to fail.
- **The shape effect does not transfer.** In Task A, target-sized cubes in ordinary colours (C4) were clearly the
  worst distractor. In Task B all five-distractor conditions are statistically the same (36–44%). Which distractor
  property matters therefore depends on the task (or on the policy trained for it).
- **The failures happen at a different stage.** Task A failures almost always came after the red cube was stacked
  (only 4 of 87 C2 failures stopped before that). In Task B, half of the five-distractor failures never grasp the red
  cube at all (13–17 of 28–32 in C2–C4).
- **Inference cost per call is unchanged by clutter.** With the GPU idle, a policy call takes 5.0 ms in every
  condition (p95 5.9 ms) and a simulation step 50 ms. Clutter only adds calls: a success needs 106 calls in C0 and
  up to 142 with five target-sized cubes (+34%, compared with about +100% in Task A).
- **Determinism depends on conditions we do not control.** Task B runs on an idle GPU were identical, while Task A
  runs on a shared GPU agreed only 68–94% of the time. We have not verified whether GPU sharing is the cause; the
  tasks also differ in length.

## Experimental design details

- **Paired initial states.** Episode *i* uses seed 1000+*i* in every condition, giving the same cube poses and
  joint noise. Cameras, lighting, textures, targets and the horizon (800 steps) are fixed.
- **Purely visual distractors.** Distractors are kinematic and collision-free
  ([`envs/distractors.py`](envs/distractors.py)), so they change the images only.
- **Placement.** Distractors sit in two side bands (x ∈ [0.35, 0.60] m, |y| ∈ [0.15, 0.22] m) next to the cube
  workspace (|y| ≤ 0.10 m), at least 8 cm apart. They are off the manipulation path and never occlude the targets.
  Their layout comes from a separate RNG seeded with the episode seed.
- **Ordinary set.** A yellow cylinder, purple sphere, orange cone, white capsule and black cylinder.
- **Target-similar set.** Target-sized cubes in orange-red, violet, teal, crimson and yellow-green. The targets
  remain the only pure red, blue and green cubes, so the task stays uniquely specified.
- **Ablation sets.** C4 and C5 recombine these shapes and colours slot by slot.
- **Warm-up.** Three no-op steps run after each reset, because camera frames right after a reset are stale in
  Isaac Lab 3.0.
- **Outcome labels.**

  | Label | Meaning |
  |---|---|
  | `success` | The `cubes_stacked` success term fired. |
  | `manipulation_drop` | A cube fell off the table. |
  | `wrong_object` | Heuristic: the gripper commanded closed with the end-effector below 8 cm and within 4 cm (xy) of a distractor. |
  | `timeout_fail_<stage>` | The episode timed out after reaching that stage (Task B: `fail_release_red` = red is on blue but was not released or did not settle). |
- **Per-episode instrumentation (runs 2 and 3, and Task B).**
  - First step of each milestone.
  - Last milestone reached and steps after it.
  - Per-call inference latency: mean, p50, p95 and max.
  - Inference time after the last milestone.
  - Env-step latency and wall time.
  - The process launch the episode ran in.
  - Per-step traces in `traces/*.npz`: latency, stage, and end-effector–distractor distance.

## Repository layout

```
configs/bc_rnn_image.json      robomimic config (Isaac Lab bc_rnn_image_200.json, num_data_workers 4 -> 12)
configs/bc_rnn_image_place_red.json  same config for Task B (500 epochs, own experiment name)
envs/distractors.py            distractor sets (ordinary, similar, shape_only, color_only), placement, reset event
scripts/
  smoke_test.py                launch the env, save camera frames (installation check)
  train.py                     wrapper around Isaac Lab's robomimic train.py (--config selects the config)
  make_place_red_dataset.py    builds the Task B dataset by cutting the Task A demos after red is placed
  eval_distractors.py          paired evaluation of one condition (--task_variant stack | place_red)
  run_eval_resilient.sh        reruns eval_distractors.py until done; logs every launch to attempts.csv
  run_all.sh                   all conditions sequentially (clean timing), then analysis
  run_task_b.sh                Task B pipeline: checkpoint selection, two evaluation runs, pooling
  compare_tasks.py             Task A vs Task B table and figure
  run_when_idle.sh             waits until no other user is on the GPU, then runs run_all.sh
  analyze.py                   per-run analysis (rates, CIs, McNemar, failures, effort, retries)
  combine_runs.py              pooled analysis over repeated runs
  make_media.py                labelled 2x2 comparison videos into media/
results/
  combined/                    Task A main results: runs 1-3 pooled (summary, paired tests, effort, timing, retries)
  run1/                        run 1: C0-C5 x 50 episodes
  run2/, run3/                 runs 2 and 3: C0-C5 x 50 episodes, instrumented (traces/, attempts.csv, events.csv)
  task_b/                      Task B: checkpoint_selection/, run1/, run2/ (identical to run1), combined/
  task_comparison/             Task A vs Task B success per condition
  checkpoint_selection/        C0 success of epochs 100-480
  layout_preview/              first frames of the C2-C5 layouts
media/                         comparison videos (run 1, seeds 1000/1001/1003), success-rate figures
```

Not tracked (see `.gitignore`):
- `data/`: about 21 GB of HDF5 datasets.
- `checkpoints/`: 140 MB each; the trained checkpoints are not released.
- `logs/`.
- Per-episode videos in `results/**/videos/`.

## Reproducing

### 1. Environment

Tested on Ubuntu 24.04, RTX 5090 (32 GB), driver 595.99, CUDA 13.2. The software stack is Isaac Sim 6.2.0 and
Isaac Lab v3.0.0, with Python 3.12, torch 2.11.0+cu130 and robomimic 0.4.0.

> Isaac Sim 5.1 crashed (`librtx.scenedb` segfault) on this Blackwell GPU with the 595 driver, so 6.2 is used.
> Isaac Lab 3.0 changed APIs: launch through `launch_simulation`, headless is the default, the task was renamed, and
> data is accessed through `.torch`. The scripts here target 3.0.

```bash
git clone --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git ~/isaac/IsaacLab
cd ~/isaac/IsaacLab
export UV_PROJECT_ENVIRONMENT=~/isaac/env_isaaclab OMNI_KIT_ACCEPT_EULA=YES
uv sync --extra isaacsim --extra mimic
source ~/isaac/env_isaaclab/bin/activate
export ISAACLAB_PATH=~/isaac/IsaacLab
```

The commands below assume this environment is active and are run from the repository root.

```bash
python scripts/smoke_test.py   # should save camera images and a summary to results/smoke_test/
```

### 2. Data

Download the official Franka stack teleop dataset (10 demos) from NVIDIA:
<https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5>.
Save it as `data/franka_stack_dataset.hdf5`, then:

```bash
M=$ISAACLAB_PATH/scripts/imitation_learning/isaaclab_mimic
python $M/annotate_demos.py --task Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-Mimic-v0 --auto \
    --input_file data/franka_stack_dataset.hdf5 --output_file data/annotated_dataset.hdf5
python $M/generate_dataset.py --num_envs 100 --generation_num_trials 1000 \
    --input_file data/annotated_dataset.hdf5 --output_file data/generated_dataset_1000.hdf5
```

### 3. Training

The trained checkpoints are not released, so the policy has to be trained locally. The run below trains 600
epochs × 500 steps and saves a checkpoint every 20 epochs.

```bash
python scripts/train.py --task IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor --algo bc \
    --dataset data/generated_dataset_1000.hdf5 --log_dir $PWD/checkpoints/bc_rnn_image
```

Task B uses the same demos, cut after the red cube is placed:

```bash
python scripts/make_place_red_dataset.py data/generated_dataset_1000.hdf5 data/place_red_dataset_1000.hdf5
python scripts/train.py --task IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor --algo bc \
    --config configs/bc_rnn_image_place_red.json \
    --dataset data/place_red_dataset_1000.hdf5 --log_dir $PWD/checkpoints/bc_rnn_image
```

### 4. Evaluation

```bash
# preview distractor layouts (no policy)
python scripts/eval_distractors.py --condition C4 --preview --num_episodes 2 --run_name layout_preview

# one condition
python scripts/eval_distractors.py --condition C2 --checkpoint <model_epoch_480.pth> --run_name run2

# all six conditions x 50 episodes, sequentially, then per-run analysis
scripts/run_all.sh <model_epoch_480.pth> run2 50

# pool repeated runs
python scripts/combine_runs.py results/combined results/run1 results/run2 results/run3

# Task B: checkpoint selection, two runs of C0-C5 (horizon 335), pooling
scripts/run_task_b.sh checkpoints/bc_rnn_image/<task>/bc_rnn_image_franka_place_red/<time>
```

## Limitations

- **Single source demo.** Only 1 of the 10 official demos replayed cleanly during annotation on Isaac Sim 6.2. All
  1000 generated demos therefore derive from that one source demo. This likely makes the policy more sensitive to
  distractors than a policy trained on diverse data.
- **One checkpoint.** Training was interrupted at about epoch 480 of 600. The checkpoint was chosen on seeds
  1000–1005, which overlap the evaluation seeds.
- **Non-deterministic physics.** GPU PhysX is not bit-exact. Pairing fixes the initial state but not the
  trajectory, so the same seed agrees across runs only 68–94% of the time. Results are pooled over three runs.
  Pooled pairs are not fully independent, because each seed appears three times.
- **Timing on a shared GPU.** Other users' jobs inflated the absolute latencies in runs 2 and 3. Call counts are
  not affected.
- **Approximate wrong-object label.** `wrong_object` is a geometric heuristic, not a contact check.
- **Evaluation workaround.** After a real cube drop, the simulator could stay in a corrupted state that
  `env.reset()` did not clear, and later episodes "dropped" within 3 steps. The evaluation therefore restarts the
  process after every drop and resumes from `episodes.csv`. Drops within 5 steps are discarded and rerun. All
  runs use this procedure.

## Acknowledgements and licenses

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause) provides the task, the Mimic data-generation
  pipeline and the robomimic training scripts and config.
- [Isaac Sim](https://developer.nvidia.com/isaac/sim) is subject to the NVIDIA Isaac Sim license and EULA.
- The Franka stack teleop dataset is an NVIDIA Isaac Lab asset and is not redistributed here.
- [robomimic](https://github.com/ARISE-Initiative/robomimic) (MIT) provides the BC-RNN-GMM algorithm and the visual
  encoders.
