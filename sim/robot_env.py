"""LeKiwi + SO-101 MuJoCo Gymnasium 환경 (팔 조작 전용, 베이스는 world에 고정).

씬: assets/scenes/pick_place_scene.xml
관절/액추에이터 6개: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw
"""

from __future__ import annotations

import os

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces

SCENE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets", "scenes", "pick_place_scene.xml",
)

ARM_ACTUATORS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
ARM_JOINTS = ARM_ACTUATORS  # 이름이 1:1로 대응

# 물체 랜덤 스폰 범위 (팔이 닿는 영역, 바닥 위에 정지한 높이)
OBJECT_SPAWN_X = (0.24, 0.32)
OBJECT_SPAWN_Y = (-0.10, 0.10)
OBJECT_REST_Z = -0.083  # 바닥(-0.1) + 큐브 반높이(0.016) 근처

CONTROL_HZ = 20.0


class LekiwiSO101ArmEnv(gym.Env):
    """SO-101 팔 조작 기본 환경. reward/종료 로직은 하위 클래스(tasks.py)에서 정의."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": int(CONTROL_HZ)}

    def __init__(self, render_mode: str | None = None, max_episode_steps: int = 200):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(SCENE_PATH)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self._elapsed_steps = 0

        self.n_substeps = max(1, round(1.0 / CONTROL_HZ / self.model.opt.timestep))

        self._act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_ACTUATORS]
        )
        self._joint_qpos_adr = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS]
        )
        self._joint_dof_adr = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS]
        )
        self.ctrl_low = self.model.actuator_ctrlrange[self._act_ids, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[self._act_ids, 1].copy()

        self._object_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        self._object_joint_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")
        ]
        self._object_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "object")
        self._fixed_jaw_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
        self._moving_jaw_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Moving_Jaw")
        self._bin_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bin_center")

        self._fixed_pad_geoms = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{i}") for i in range(1, 5)
        ]
        self._moving_pad_geoms = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{i}") for i in range(1, 5)
        ]

        self._rest_arm_qpos = np.array([0.0, -1.75, 1.59, 1.13, 0.0, 0.3])
        self._prev_action = np.zeros(6, dtype=np.float32)
        self._renderer: mujoco.Renderer | None = None
        self._viewer = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        obs_dim = self._build_obs().shape[0]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------ utils
    def gripper_center(self) -> np.ndarray:
        return 0.5 * (self.data.xpos[self._fixed_jaw_body] + self.data.xpos[self._moving_jaw_body])

    def object_pos(self) -> np.ndarray:
        return self.data.xpos[self._object_body].copy()

    def object_quat(self) -> np.ndarray:
        return self.data.xquat[self._object_body].copy()

    def bin_center(self) -> np.ndarray:
        return self.data.site_xpos[self._bin_site].copy()

    def is_grasping(self) -> bool:
        """양쪽 조(fixed/moving jaw)가 동시에 물체와 접촉 중이면 그립으로 판단."""
        fixed_touch = False
        moving_touch = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 == self._object_geom or g2 == self._object_geom:
                other = g2 if g1 == self._object_geom else g1
                if other in self._fixed_pad_geoms:
                    fixed_touch = True
                if other in self._moving_pad_geoms:
                    moving_touch = True
        return fixed_touch and moving_touch

    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self._joint_qpos_adr].copy()

    def arm_qvel(self) -> np.ndarray:
        return self.data.qvel[self._joint_dof_adr].copy()

    def gripper_opening(self) -> float:
        return float(self.data.qpos[self._joint_qpos_adr[-1]])

    # -------------------------------------------------------------- gym API
    def _build_obs(self) -> np.ndarray:
        gripper = self.gripper_center()
        obj = self.object_pos()
        rel = obj - gripper
        extra = self._task_obs_extra()
        return np.concatenate(
            [
                self.arm_qpos(),
                self.arm_qvel() * 0.1,
                gripper,
                obj,
                rel,
                self.object_quat(),
                [self.gripper_opening()],
                [1.0 if self.is_grasping() else 0.0],
                self._prev_action,
                extra,
            ]
        ).astype(np.float32)

    def _task_obs_extra(self) -> np.ndarray:
        """하위 클래스가 추가 관찰(예: bin 위치)을 덧붙일 때 override."""
        return np.zeros(0, dtype=np.float32)

    def _sample_object_xy(self) -> tuple[float, float]:
        x = self.np_random.uniform(*OBJECT_SPAWN_X)
        y = self.np_random.uniform(*OBJECT_SPAWN_Y)
        return x, y

    def _reset_object(self, grasped: bool = False):
        x, y = self._sample_object_xy()
        adr = self._object_joint_qpos_adr
        self.data.qpos[adr : adr + 3] = [x, y, OBJECT_REST_Z]
        self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        dof = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")]
        self.data.qvel[dof : dof + 6] = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # 팔을 rest 자세로 시작 (매 에피소드 약간의 노이즈)
        noise = self.np_random.uniform(-0.05, 0.05, size=6)
        start_qpos = np.clip(self._rest_arm_qpos + noise, self.ctrl_low, self.ctrl_high)
        self.data.qpos[self._joint_qpos_adr] = start_qpos
        self.data.ctrl[self._act_ids] = start_qpos

        self._reset_object()
        self._on_reset()

        mujoco.mj_forward(self.model, self.data)
        self._elapsed_steps = 0
        self._prev_action[:] = 0.0
        return self._build_obs(), {}

    def _on_reset(self):
        """하위 클래스 훅 (물체/성공 카운터 등 초기화)."""

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        target = self.ctrl_low + (action + 1.0) * 0.5 * (self.ctrl_high - self.ctrl_low)
        self.data.ctrl[self._act_ids] = target

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self._elapsed_steps += 1
        obs = self._build_obs()
        reward, terminated, info = self._compute_reward_and_done(action)
        truncated = self._elapsed_steps >= self.max_episode_steps
        self._prev_action = action.copy()

        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            terminated = True
            reward = -10.0
            info["diverged"] = True

        return obs, reward, terminated, truncated, info

    def _compute_reward_and_done(self, action: np.ndarray):
        raise NotImplementedError

    # ------------------------------------------------------------- render
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="workspace")
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
