# G1 Standing Balance Environment v3
# FIXED: ctrl = target joint angle (model has built-in position control)
# No manual PD needed. ctrl=0 = standing.

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

class G1BalanceEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    ACTIVE_ACTUATORS = list(range(15))      # legs + waist
    LOCKED_ACTUATORS = list(range(15, 43))  # arms + hands

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path("scene_with_hands.xml")
        self.data = mujoco.MjData(self.model)

        self.n_qpos = self.model.nq
        self.n_qvel = self.model.nv
        self.n_active = len(self.ACTIVE_ACTUATORS)

        # Joint limits for active actuators
        ctrl_range = self.model.actuator_ctrlrange
        self.joint_low = ctrl_range[self.ACTIVE_ACTUATORS, 0].copy()
        self.joint_high = ctrl_range[self.ACTIVE_ACTUATORS, 1].copy()

        # Map actuators to qpos/qvel indices
        self.active_qpos_indices = []
        self.active_dof_indices = []
        for act_idx in self.ACTIVE_ACTUATORS:
            jnt_id = self.model.actuator_trnid[act_idx][0]
            self.active_qpos_indices.append(self.model.jnt_qposadr[jnt_id])
            self.active_dof_indices.append(self.model.jnt_dofadr[jnt_id])
        self.active_qpos_indices = np.array(self.active_qpos_indices)
        self.active_dof_indices = np.array(self.active_dof_indices)

        # Get keyframe for standing pose and arm defaults
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.standing_height = self.data.qpos[2]

        # Locked arm ctrl values = 0 (their keyframe joint angles are 0 for legs)
        # Arms have non-zero keyframe values, so lock ctrl at those positions
        self.locked_ctrl_defaults = np.zeros(len(self.LOCKED_ACTUATORS))
        for i, act_idx in enumerate(self.LOCKED_ACTUATORS):
            jnt_id = self.model.actuator_trnid[act_idx][0]
            qpos_adr = self.model.jnt_qposadr[jnt_id]
            self.locked_ctrl_defaults[i] = self.data.qpos[qpos_adr]

        # Torso for push forces
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self.torso_id < 0:
            for name in ["torso", "trunk", "pelvis"]:
                self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                if self.torso_id >= 0:
                    break

        self.min_height = 0.5

        print(f"G1 Balance v3: {self.n_active} active joints, ctrl=target angle")
        print(f"Standing height: {self.standing_height:.4f}m")
        print(f"ctrl=0 holds standing (model has kp=500 built in)")

        # Action: target angle offsets from zero (standing)
        # Scaled small so agent makes gentle adjustments
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.n_active,), dtype=np.float32
        )

        # Observation: joint angles(15) + joint vel(15) + height(1) + roll/pitch(2) + ang_vel(3) + lin_vel_xy(2) = 38
        obs_dim = self.n_active + self.n_active + 1 + 2 + 3 + 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,), dtype=np.float32
        )

        self.max_steps = 500
        self.step_count = 0

        # Push config
        self.push_enabled = False  # enable after standing works
        self.push_interval = 100
        self.push_duration = 10
        self.push_force_max = 50.0
        self.current_push = np.zeros(3)
        self.push_countdown = 0

    def _get_active_joint_angles(self):
        return self.data.qpos[self.active_qpos_indices].copy()

    def _get_active_joint_vel(self):
        return self.data.qvel[self.active_dof_indices].copy()

    def _get_root_roll_pitch(self):
        w, x, y, z = self.data.qpos[3:7]
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x**2 + y**2))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        return np.array([roll, pitch])

    def _get_obs(self):
        return np.concatenate([
            self._get_active_joint_angles(),
            self._get_active_joint_vel(),
            [self.data.qpos[2]],
            self._get_root_roll_pitch(),
            self.data.qvel[3:6],
            self.data.qvel[0:2],
        ]).astype(np.float32)

    def _get_reward(self):
        height = self.data.qpos[2]
        height_reward = np.exp(-10.0 * (height - self.standing_height) ** 2)

        roll_pitch = self._get_root_roll_pitch()
        orientation_reward = np.exp(-5.0 * np.sum(roll_pitch ** 2))

        vel_penalty = -0.01 * np.sum(self.data.qvel[:6] ** 2)
        alive = 1.0

        # Penalize deviation from standing (ctrl near 0 = standing)
        ctrl_penalty = -0.05 * np.mean(self.data.ctrl[self.ACTIVE_ACTUATORS] ** 2)

        reward = (2.0 * height_reward
                  + 2.0 * orientation_reward
                  + vel_penalty
                  + alive
                  + ctrl_penalty)
        return float(reward)

    def _apply_push(self):
        if not self.push_enabled or self.torso_id < 0:
            return
        if self.push_countdown <= 0:
            if self.step_count > 0 and self.step_count % self.push_interval == 0:
                angle = self.np_random.uniform(0, 2 * np.pi)
                magnitude = self.np_random.uniform(10.0, self.push_force_max)
                self.current_push = np.array([
                    magnitude * np.cos(angle),
                    magnitude * np.sin(angle),
                    0.0
                ])
                self.push_countdown = self.push_duration
        if self.push_countdown > 0:
            self.data.xfrc_applied[self.torso_id, :3] = self.current_push
            self.push_countdown -= 1
        else:
            self.data.xfrc_applied[self.torso_id, :3] = 0.0

    def _is_terminated(self):
        if self.data.qpos[2] < self.min_height:
            return True
        if np.any(np.isnan(self.data.qpos)):
            return True
        roll_pitch = self._get_root_roll_pitch()
        if np.any(np.abs(roll_pitch) > 1.05):
            return True
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        # Small perturbation
        noise = self.np_random.uniform(-0.02, 0.02, size=self.n_active)
        self.data.qpos[self.active_qpos_indices] += noise

        # ctrl=0 for legs (standing), keyframe values for arms
        self.data.ctrl[self.ACTIVE_ACTUATORS] = 0.0
        self.data.ctrl[self.LOCKED_ACTUATORS] = self.locked_ctrl_defaults

        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.push_countdown = 0
        self.current_push = np.zeros(3)
        return self._get_obs(), {}

    def step(self, action):
        # Agent outputs target angle offsets, scaled to small range
        # action=0 means "hold standing position"
        ctrl_targets = action * 0.3  # max 0.3 rad offset from standing
        ctrl_targets = np.clip(ctrl_targets, self.joint_low, self.joint_high)

        # Set ctrl directly (model's built-in PD does the rest)
        self.data.ctrl[self.ACTIVE_ACTUATORS] = ctrl_targets
        self.data.ctrl[self.LOCKED_ACTUATORS] = self.locked_ctrl_defaults

        self._apply_push()

        for _ in range(4):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs = self._get_obs()
        reward = self._get_reward()
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps

        if terminated and self.data.qpos[2] < self.min_height:
            reward -= 10.0

        return obs, reward, terminated, truncated, {}

    def close(self):
        pass
