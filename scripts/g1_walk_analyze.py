# G1 Walk Analyzer - logs joint positions and gait data for analysis
# Run from: C:\Projects\mujoco\mujoco_menagerie\unitree_g1

import sys
import os
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

from g1_walk_env import G1WalkEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

JOINT_NAMES = [
    "L_hip_pitch", "L_hip_roll", "L_hip_yaw",
    "L_knee", "L_ankle_pitch", "L_ankle_roll",
    "R_hip_pitch", "R_hip_roll", "R_hip_yaw",
    "R_knee", "R_ankle_pitch", "R_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch"
]

def main():
    model_path = os.path.join(script_dir, "g1_walk_final.zip")
    norm_path = os.path.join(script_dir, "g1_walk_vecnorm.pkl")

    if not os.path.exists(model_path):
        print("No model found.")
        return

    agent = PPO.load(model_path)
    env = DummyVecEnv([lambda: G1WalkEnv()])
    if os.path.exists(norm_path):
        env = VecNormalize.load(norm_path, env)
        env.training = False
        env.norm_reward = False

    inner = env.envs[0]

    # Run one episode and log everything
    obs = env.reset()
    log = {
        "joint_angles": [],
        "joint_ctrl": [],
        "left_foot_z": [],
        "right_foot_z": [],
        "left_contact": [],
        "right_contact": [],
        "root_height": [],
        "root_x": [],
        "forward_vel": [],
        "gait_phase": [],
    }

    for step in range(inner.max_steps):
        # Record state
        angles = inner._get_active_joint_angles()
        ctrl = inner.data.ctrl[inner.ACTIVE_ACTUATORS].copy()
        left_z = inner.data.xpos[inner.LEFT_ANKLE_BODY][2]
        right_z = inner.data.xpos[inner.RIGHT_ANKLE_BODY][2]
        left_c, right_c = inner._get_foot_contacts()

        log["joint_angles"].append(angles)
        log["joint_ctrl"].append(ctrl)
        log["left_foot_z"].append(left_z)
        log["right_foot_z"].append(right_z)
        log["left_contact"].append(left_c)
        log["right_contact"].append(right_c)
        log["root_height"].append(inner.data.qpos[2])
        log["root_x"].append(inner.data.qpos[0])
        log["forward_vel"].append(inner.data.qvel[0])
        log["gait_phase"].append(inner.phase)

        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        if done[0]:
            break

    n = len(log["root_x"])
    print(f"Episode: {n} steps, distance={log['root_x'][-1]:.2f}m")
    print()

    # Convert to arrays
    angles = np.array(log["joint_angles"])
    ctrl = np.array(log["joint_ctrl"])
    left_z = np.array(log["left_foot_z"])
    right_z = np.array(log["right_foot_z"])
    left_c = np.array(log["left_contact"])
    right_c = np.array(log["right_contact"])
    fwd_vel = np.array(log["forward_vel"])

    # Joint usage analysis
    print("=" * 60)
    print("JOINT RANGE OF MOTION (min to max angle in radians)")
    print("=" * 60)
    for i, name in enumerate(JOINT_NAMES):
        mn = angles[:, i].min()
        mx = angles[:, i].max()
        rng = mx - mn
        mean = angles[:, i].mean()
        bar = "#" * int(rng * 20)
        print(f"  {name:16s}: [{mn:+.3f} to {mx:+.3f}] range={rng:.3f}  {bar}")

    # Foot height analysis
    print()
    print("=" * 60)
    print("FOOT CLEARANCE")
    print("=" * 60)
    standing_z = 0.033
    left_clearance = left_z - standing_z
    right_clearance = right_z - standing_z
    print(f"  Left foot:  max height above standing = {left_clearance.max():.4f}m")
    print(f"  Right foot: max height above standing = {right_clearance.max():.4f}m")
    print(f"  Left foot:  mean height = {left_z.mean():.4f}m (standing={standing_z:.4f}m)")
    print(f"  Right foot: mean height = {right_z.mean():.4f}m (standing={standing_z:.4f}m)")

    # How often is each foot off the ground?
    left_off = np.sum(~np.array(left_c))
    right_off = np.sum(~np.array(right_c))
    print(f"  Left foot off ground:  {left_off}/{n} steps ({100*left_off/n:.1f}%)")
    print(f"  Right foot off ground: {right_off}/{n} steps ({100*right_off/n:.1f}%)")

    # Contact alternation
    print()
    print("=" * 60)
    print("GAIT PATTERN (every 10 steps)")
    print("=" * 60)
    print("  Step | L_foot | R_foot | L_hip_pitch | L_knee | R_hip_pitch | R_knee | Fwd_vel")
    print("  " + "-" * 85)
    for i in range(0, min(n, 300), 10):
        lc = "DOWN" if left_c[i] else " up "
        rc = "DOWN" if right_c[i] else " up "
        lhp = angles[i, 0]
        lk = angles[i, 3]
        rhp = angles[i, 6]
        rk = angles[i, 9]
        v = fwd_vel[i]
        print(f"  {i:4d} |  {lc}  |  {rc}  | {lhp:+.3f}       | {lk:+.3f}  | {rhp:+.3f}       | {rk:+.3f}  | {v:.2f}")

    # Symmetry check: are left and right legs doing similar things?
    print()
    print("=" * 60)
    print("LEFT vs RIGHT SYMMETRY")
    print("=" * 60)
    for l_idx, r_idx, name in [(0,6,"hip_pitch"), (1,7,"hip_roll"), (3,9,"knee"), (4,10,"ankle_pitch")]:
        l_range = angles[:, l_idx].max() - angles[:, l_idx].min()
        r_range = angles[:, r_idx].max() - angles[:, r_idx].min()
        corr = np.corrcoef(angles[:, l_idx], angles[:, r_idx])[0, 1]
        print(f"  {name:14s}: L_range={l_range:.3f}  R_range={r_range:.3f}  correlation={corr:+.3f}")

    # Save log for later
    save_path = os.path.join(script_dir, "gait_log.npz")
    np.savez(save_path, **{k: np.array(v) for k, v in log.items()})
    print(f"\nFull log saved to {save_path}")

    env.close()

if __name__ == "__main__":
    main()
