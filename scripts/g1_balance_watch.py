# G1 Balance Watch - visualize trained balance policy
# Run from: C:\Projects\mujoco\mujoco_menagerie\unitree_g1

import sys
import os
import time
import mujoco
import mujoco.viewer
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

from g1_balance_env import G1BalanceEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def main():
    model_path = os.path.join(script_dir, "g1_balance_final.zip")
    norm_path = os.path.join(script_dir, "g1_balance_vecnorm.pkl")

    if not os.path.exists(model_path):
        ckpt_dir = os.path.join(script_dir, "g1_balance_checkpoints")
        if os.path.exists(ckpt_dir):
            ckpts = sorted([f for f in os.listdir(ckpt_dir) if f.endswith(".zip")])
            if ckpts:
                model_path = os.path.join(ckpt_dir, ckpts[-1])
                print(f"Using checkpoint: {ckpts[-1]}")
        if not os.path.exists(model_path):
            print("No trained model found. Run g1_balance_train.py first.")
            return

    print(f"Loading model: {model_path}")
    agent = PPO.load(model_path)

    env = DummyVecEnv([lambda: G1BalanceEnv()])
    if os.path.exists(norm_path):
        env = VecNormalize.load(norm_path, env)
        env.training = False
        env.norm_reward = False
        print("Loaded normalization stats.")

    inner_env = env.envs[0]

    print("\nWatching balance policy...")
    print("Geoff will get pushed every 100 steps.")
    print("Close the viewer to exit.\n")

    with mujoco.viewer.launch_passive(inner_env.model, inner_env.data) as viewer:
        episode = 0
        while viewer.is_running():
            episode += 1
            obs = env.reset()

            mujoco.mj_forward(inner_env.model, inner_env.data)
            viewer.sync()
            time.sleep(0.5)

            total_reward = 0
            for step in range(inner_env.max_steps):
                if not viewer.is_running():
                    break

                action, _ = agent.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                total_reward += reward[0]

                viewer.sync()
                time.sleep(0.02)

                # Announce pushes
                if inner_env.push_countdown == inner_env.push_duration:
                    mag = np.linalg.norm(inner_env.current_push)
                    print(f"  PUSH! {mag:.0f}N at step {step}")

                if done[0]:
                    break

            height = inner_env.data.qpos[2]
            rp = inner_env._get_root_roll_pitch()
            survived = step + 1 >= inner_env.max_steps
            status = "SURVIVED" if survived else f"FELL at step {step+1}"
            print(f"Ep {episode}: {status}, reward={total_reward:.1f}, "
                  f"height={height:.3f}m, roll={rp[0]:.2f}, pitch={rp[1]:.2f}")

            time.sleep(1.0)

    env.close()
    print("Done.")

if __name__ == "__main__":
    main()
