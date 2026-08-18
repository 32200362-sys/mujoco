"""키보드로 팔 + LeKiwi 베이스를 직접 조작(테레옵)하는 스크립트.

주의: 뷰어(그래픽) 창이 아니라 이 스크립트를 실행한 "터미널 창"에 포커스를 두고 키를 눌러야 한다.
MuJoCo 뷰어 창 자체가 문자키 상당수를 렌더링 토글(와이어프레임/그림자 등) 단축키로 쓰고 있어서,
뷰어 창에서 누르면 우리 조작과 뷰어 내장 기능이 동시에 실행되어 충돌한다.

팔 조작키:
    Q / A : Rotation   (베이스 회전 조인트)
    W / S : Pitch       (어깨)
    E / D : Elbow        (팔꿈치)
    R / F : Wrist_Pitch   (손목 피치)
    T / G : Wrist_Roll     (손목 롤)
    Y / H : Jaw              (그리퍼 열기/닫기)
    Space : 팔을 rest 자세로 리셋

베이스 주행 (방향키, 누르고 있으면 계속 움직이고 떼면 서서히 정지):
    Up    : 전진
    Down  : 후진
    Left  : 좌회전
    Right : 우회전

    Esc   : 종료

이 데모에서는 학습용 씬의 "베이스 world 고정(weld)"을 런타임에 꺼서 실제로 주행 가능하게 한다.
(train.py 등 학습 스크립트는 이 파일과 무관하게 항상 weld가 걸린 채로 동작한다)
"""

from __future__ import annotations

import math
import msvcrt
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco
import mujoco.viewer
import numpy as np

from sim.robot_env import ARM_ACTUATORS, SCENE_PATH

ARM_STEP = 0.03  # 키 1번 입력당 팔 관절이 움직이는 각도(rad)
REST_QPOS = np.array([0.0, -1.75, 1.59, 1.13, 0.0, 0.3])

ARM_KEYMAP = {
    "Q": (0, +1), "A": (0, -1),  # Rotation
    "W": (1, +1), "S": (1, -1),  # Pitch
    "E": (2, +1), "D": (2, -1),  # Elbow
    "R": (3, +1), "F": (3, -1),  # Wrist_Pitch
    "T": (4, +1), "G": (4, -1),  # Wrist_Roll
    "Y": (5, +1), "H": (5, -1),  # Jaw
}

# 시뮬레이션으로 실측한 3휠 kiwi-drive 역기구학 (바퀴 위치각, deg)
WHEEL_ANGLES_DEG = {"back": 167.10, "right": -72.90, "left": 47.10}
DRIVE_VX = 2.0    # 전/후진 속도 명령 크기
DRIVE_W = 2.0     # 회전 속도 명령 크기
DRIVE_IDLE_TIMEOUT = 0.15  # 이 시간 동안 방향키 입력이 없으면 서서히 정지
DRIVE_DECAY = 0.85


def wheel_ctrl_from_drive(vx: float, w: float) -> dict[str, float]:
    """실측 검증된 매핑: +vx=전진(+x), +w=반시계 회전(CCW)."""
    cmd = {}
    for name, angle_deg in WHEEL_ANGLES_DEG.items():
        th = math.radians(angle_deg)
        cmd[name] = math.sin(th) * vx - w
    return cmd


def keyboard_loop(arm_target, ctrl_low, ctrl_high, drive_cmd, reset_flag, running):
    while running["go"]:
        if msvcrt.kbhit():
            raw = msvcrt.getch()
            if raw in (b"\x00", b"\xe0"):
                ext = msvcrt.getch()
                code = ext[0]
                now = time.time()
                if code == 72:  # Up
                    drive_cmd["vx"] = DRIVE_VX
                    drive_cmd["t"] = now
                elif code == 80:  # Down
                    drive_cmd["vx"] = -DRIVE_VX
                    drive_cmd["t"] = now
                elif code == 75:  # Left
                    drive_cmd["w"] = DRIVE_W
                    drive_cmd["t"] = now
                elif code == 77:  # Right
                    drive_cmd["w"] = -DRIVE_W
                    drive_cmd["t"] = now
                continue
            if raw == b"\x1b":  # Esc
                running["go"] = False
                break
            try:
                c = raw.decode("utf-8", errors="ignore").upper()
            except UnicodeDecodeError:
                continue
            if c == " ":
                reset_flag["go"] = True
            elif c in ARM_KEYMAP:
                idx, sign = ARM_KEYMAP[c]
                arm_target[idx] = float(
                    np.clip(arm_target[idx] + sign * ARM_STEP, ctrl_low[idx], ctrl_high[idx])
                )
        else:
            time.sleep(0.01)


def main():
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)

    act_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_ACTUATORS]
    )
    joint_qpos_adr = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_ACTUATORS]
    )
    ctrl_low = model.actuator_ctrlrange[act_ids, 0].copy()
    ctrl_high = model.actuator_ctrlrange[act_ids, 1].copy()

    wheel_act = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"base_{name}_wheel")
        for name in ("back", "right", "left")
    }
    base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")

    # 학습용 weld(베이스 world 고정)를 런타임에 비활성화 -> 실제로 주행 가능해짐
    data.eq_active[:] = 0

    arm_target = REST_QPOS.copy()
    drive_cmd = {"vx": 0.0, "w": 0.0, "t": 0.0}
    reset_flag = {"go": False}
    running = {"go": True}

    def apply_start_pose():
        data.qpos[joint_qpos_adr] = REST_QPOS
        data.ctrl[act_ids] = REST_QPOS
        arm_target[:] = REST_QPOS
        mujoco.mj_forward(model, data)

    apply_start_pose()

    print(__doc__)
    print("[teleop] 이 터미널 창을 클릭해서 포커스를 준 다음 키를 누르세요.\n")

    kb_thread = threading.Thread(
        target=keyboard_loop,
        args=(arm_target, ctrl_low, ctrl_high, drive_cmd, reset_flag, running),
        daemon=True,
    )
    kb_thread.start()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # 로봇을 정면에서 따라가는(tracking) 카메라. 각도가 마음에 안 들면
        # 마우스 우클릭 드래그로 언제든 조정 가능(트래킹은 유지됨).
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = base_body
        viewer.cam.azimuth = 0.0
        viewer.cam.elevation = -15.0
        viewer.cam.distance = 1.1

        while viewer.is_running() and running["go"]:
            if reset_flag["go"]:
                apply_start_pose()
                reset_flag["go"] = False

            # 방향키 입력이 잠시 없으면 서서히 정지
            if time.time() - drive_cmd["t"] > DRIVE_IDLE_TIMEOUT:
                drive_cmd["vx"] *= DRIVE_DECAY
                drive_cmd["w"] *= DRIVE_DECAY
                if abs(drive_cmd["vx"]) < 0.02:
                    drive_cmd["vx"] = 0.0
                if abs(drive_cmd["w"]) < 0.02:
                    drive_cmd["w"] = 0.0

            wheel_cmd = wheel_ctrl_from_drive(drive_cmd["vx"], drive_cmd["w"])
            for name, aid in wheel_act.items():
                data.ctrl[aid] = wheel_cmd[name]

            data.ctrl[act_ids] = arm_target
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

    running["go"] = False


if __name__ == "__main__":
    main()
