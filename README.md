# G1 Humanoid Locomotion via Reinforcement Learning

Training a [Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) humanoid to walk using PPO reinforcement learning in MuJoCo.

## Demo

https://github.com/user-attachments/assets/fd6d79d6-0bfc-400b-ba9d-a8aae957fd3f

*Early shuffling → gait development → walking with alternating foot contacts*

## Overview

This project trains a 15-joint humanoid (legs + waist, arms locked) to walk forward using only reward engineering — no motion capture data or reference trajectories. The agent discovers walking from scratch through trial and error.

### Key Techniques

- **Gait Clock**: A periodic signal tells the agent when each foot should be on the ground vs. in the air, enforcing alternating foot contacts
- **Swing Foot Clearance**: Rewards lifting the swing foot 10cm+, forcing knee and hip flexion instead of ankle shuffling
- **Biomechanical Fatigue**: Per-joint exponential moving average of effort penalizes sustained load on any single joint, preventing exploit strategies like one-foot sliding
- **Double-Flight Penalty**: Heavy penalty when both feet leave the ground simultaneously — walking, not bouncing
- **Built-in Position Control**: The G1 model uses kp=500 position-controlled actuators; `ctrl` values are target joint angles, not raw torques

### Results

| Metric | Value |
|---|---|
| Episode survival | 1000/1000 steps |
| Distance per episode | ~6m |
| Average speed | ~0.7 m/s |
| Foot ground contact | ~50% per foot (proper alternation) |
| Hip pitch L/R correlation | -0.55 (alternating swing pattern) |
| Knee L/R correlation | -0.58 (alternating bend pattern) |
| Double-flight time | <5% of steps |

### Reward Structure

| Component | Weight | Purpose |
|---|---|---|
| Forward velocity | 2.0x | Primary objective |
| Gait contact pattern | 2.0x | Correct foot on ground per clock phase |
| Swing foot clearance | 1.5x | Lift feet during swing (forces knee/hip use) |
| Upright posture | 0.5x each | Height + orientation maintenance |
| Double-flight penalty | -3.0 | Both feet airborne = not walking |
| Fatigue penalty | -0.1x | Sustained effort on same joints |
| Lateral velocity penalty | -0.3x | Walk straight |
| Control penalty | -0.005x | Energy efficiency |

## Project Evolution

This wasn't a straight path. Each stage solved a problem that revealed the next one:

1. **Kinematic Recording** — Manually posed the G1 in an all-fours position, recorded joint angles, built a playback pipeline
2. **Pose Holding via RL** — Trained a policy to hold the all-fours pose under gravity. Discovered the model uses built-in position control (ctrl = target angle, not torque)
3. **Standing Balance** — Trained balance with 150N random push perturbations. 100% survival rate
4. **First Walking Attempt** — Pure velocity reward. Agent discovered one-foot ankle shuffling exploit (11m at 2.8 m/s on one leg)
5. **Gait Clock** — Added alternating foot contact requirements. Agent started using both legs but bounced (78% double-flight time)
6. **Fatigue + Clearance + Double-Flight Penalty** — Final reward design. Agent walks with proper alternating gait, foot clearance, and <5% airborne time

## Setup

### Requirements

- Python 3.10+
- MuJoCo (pip install mujoco)
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (for the G1 model)

```bash
pip install mujoco stable-baselines3 gymnasium numpy
```

### File Structure

```
scripts/
  g1_walk_env.py        # Gymnasium environment with gait clock + fatigue
  g1_walk_train.py      # PPO training with conservative hyperparameters
  g1_walk_watch.py      # Visualize trained policy in MuJoCo viewer
  g1_walk_analyze.py    # Gait analysis: joint ROM, foot contacts, symmetry
  g1_balance_env.py     # Standing balance environment (precursor task)
  g1_balance_train.py   # Balance training script
  g1_balance_watch.py   # Balance visualization
videos/
  01_early_shuffle.mp4  # Early training — ankle shuffling
  02_gait_development.mp4  # Mid training — developing leg movement
  03_walking.mp4        # Final — proper walking gait
```

### Training

All scripts run from the `unitree_g1` directory inside mujoco_menagerie:

```bash
cd path/to/mujoco_menagerie/unitree_g1

# Train walking (3M steps, ~80 min on CPU)
python path/to/scripts/g1_walk_train.py

# Watch the trained policy
python path/to/scripts/g1_walk_watch.py

# Analyze gait pattern
python path/to/scripts/g1_walk_analyze.py
```

Training resumes automatically if a saved model exists. Run `g1_walk_train.py` multiple times to continue improving.

### Hyperparameters

Conservative settings that prevent policy instability:

| Parameter | Value | Why |
|---|---|---|
| Learning rate | 1e-4 | Slower, more stable updates |
| Clip range | 0.1 | Prevents large policy jumps |
| Batch size | 256 | Smoother gradient estimates |
| Log std init | -1.5 | Small initial action noise |
| Network | [256, 256] MLP | Standard for continuous control |

## Hardware

Trained on CPU (no GPU required). ~600 FPS, 80 minutes for 3M timesteps.

## Acknowledgments

- [MuJoCo](https://mujoco.org/) physics engine by DeepMind
- [Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) model from MuJoCo Menagerie
- [Stable Baselines3](https://stable-baselines3.readthedocs.io/) PPO implementation
- [Lucky Robots](https://luckyrobots.com/) for inspiration and collaboration
