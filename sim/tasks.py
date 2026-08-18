"""2단계 커리큘럼 태스크.

Stage 1 - PickLiftTask : 테이블 위 물체를 집어서 들어올리기
Stage 2 - PickPlaceTask: 들어올린 물체를 통(bin)에 넣기
          (stage1에서 학습한 정책 가중치로 warm-start해서 이어 학습하는 것을 전제로
           reach/grasp/lift shaping을 그대로 포함하고 carry/place 항을 추가한다)
"""

from __future__ import annotations

import numpy as np

from sim.robot_env import LekiwiSO101ArmEnv, OBJECT_REST_Z


class PickLiftTask(LekiwiSO101ArmEnv):
    LIFT_HEIGHT = 0.045
    SUCCESS_HOLD_STEPS = 15
    FAIL_XY_RADIUS = 0.6
    FAIL_Z_DROP = 0.05

    def _on_reset(self):
        self._success_counter = 0

    def _compute_reward_and_done(self, action: np.ndarray):
        gripper = self.gripper_center()
        obj = self.object_pos()
        dist = float(np.linalg.norm(gripper - obj))
        grasping = self.is_grasping()
        height = obj[2] - OBJECT_REST_Z

        reward = 1.0 - np.tanh(4.0 * dist)
        if grasping:
            reward += 2.0
            reward += 10.0 * np.clip(height / self.LIFT_HEIGHT, 0.0, 1.0)
        reward -= 0.01 * float(np.sum(np.square(action)))
        reward -= 0.02 * float(np.sum(np.square(action - self._prev_action)))

        success_now = grasping and height >= self.LIFT_HEIGHT
        self._success_counter = self._success_counter + 1 if success_now else 0

        terminated = False
        info: dict = {}
        if self._success_counter >= self.SUCCESS_HOLD_STEPS:
            reward += 50.0
            terminated = True
            info["success"] = True

        if obj[2] < OBJECT_REST_Z - self.FAIL_Z_DROP or float(np.linalg.norm(obj[:2])) > self.FAIL_XY_RADIUS:
            terminated = True
            info["success"] = False
            reward -= 5.0

        return reward, terminated, info


class PickPlaceTask(LekiwiSO101ArmEnv):
    LIFT_HEIGHT = 0.045
    PLACE_HOLD_STEPS = 15
    BIN_XY_TOL = 0.05
    BIN_Z_TOL = 0.02
    FAIL_XY_RADIUS = 0.6
    FAIL_Z_DROP = 0.05

    def _on_reset(self):
        self._success_counter = 0

    def _task_obs_extra(self) -> np.ndarray:
        return (self.bin_center() - self.object_pos()).astype(np.float32)

    def _compute_reward_and_done(self, action: np.ndarray):
        gripper = self.gripper_center()
        obj = self.object_pos()
        bin_c = self.bin_center()
        dist_grip = float(np.linalg.norm(gripper - obj))
        grasping = self.is_grasping()
        height = obj[2] - OBJECT_REST_Z
        lifted = height >= self.LIFT_HEIGHT

        reward = 1.0 - np.tanh(4.0 * dist_grip)
        if grasping:
            reward += 2.0
            reward += 5.0 * np.clip(height / self.LIFT_HEIGHT, 0.0, 1.0)
            if lifted:
                dist_bin = float(np.linalg.norm(obj[:2] - bin_c[:2]))
                reward += 8.0 * (1.0 - np.tanh(3.0 * dist_bin))
        reward -= 0.01 * float(np.sum(np.square(action)))
        reward -= 0.02 * float(np.sum(np.square(action - self._prev_action)))

        in_bin_xy = float(np.linalg.norm(obj[:2] - bin_c[:2])) < self.BIN_XY_TOL
        in_bin_z = obj[2] < bin_c[2] + self.BIN_Z_TOL
        released = not grasping
        placed = in_bin_xy and in_bin_z and released

        self._success_counter = self._success_counter + 1 if placed else 0
        if placed:
            reward += 3.0

        terminated = False
        info: dict = {}
        if self._success_counter >= self.PLACE_HOLD_STEPS:
            reward += 100.0
            terminated = True
            info["success"] = True

        if obj[2] < OBJECT_REST_Z - self.FAIL_Z_DROP or float(np.linalg.norm(obj[:2])) > self.FAIL_XY_RADIUS:
            terminated = True
            info["success"] = False
            reward -= 5.0

        return reward, terminated, info
