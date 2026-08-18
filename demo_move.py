"""학습 없이 팔 관절을 사인파로 흔들어보는 데모. 뷰어 창이 뜨고 로봇이 스스로 움직인다.

사용:
    python demo_move.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco
import mujoco.viewer
import numpy as np

from sim.robot_env import ARM_ACTUATORS, SCENE_PATH


def main():
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)

    act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_ACTUATORS]
    ctrl_low = model.actuator_ctrlrange[act_ids, 0]
    ctrl_high = model.actuator_ctrlrange[act_ids, 1]
    center = 0.5 * (ctrl_low + ctrl_high)
    amp = 0.4 * (ctrl_high - ctrl_low)
    freq = np.array([0.15, 0.12, 0.18, 0.20, 0.10, 0.30])  # 관절마다 다른 속도로 흔들기
    phase = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t0 = time.time()
        while viewer.is_running():
            t = time.time() - t0
            target = center + amp * np.sin(2 * np.pi * freq * t + phase)
            data.ctrl[act_ids] = target
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)


if __name__ == "__main__":
    main()
