# LeKiwi + SO-101 MuJoCo 시뮬레이션 / 강화학습

LeKiwi 모바일 베이스 위에 장착된 SO-101(LeRobot 호환) 로봇 팔을 MuJoCo에서 시뮬레이션하고,
Gymnasium + Stable-Baselines3로 2단계 커리큘럼을 학습시킨다.

- **Stage 1 (`lift`)**: 테이블 위 물체를 집어서 들어올리기
- **Stage 2 (`place`)**: 들어올린 물체를 통(bin)에 넣기 — stage 1 정책으로 warm-start해서 이어 학습

이번 학습은 **팔 조작에 집중**한다. LeKiwi 베이스는 `pick_place_scene.xml`에서 `weld` equality로
world에 고정해뒀다 (베이스의 free joint 자체는 남아 있으므로, 추후 이동 학습으로 확장하려면
`assets/scenes/pick_place_scene.xml`의 `<equality><weld .../></equality>`만 제거하면 된다).

## 자산 출처 / 라이선스

`assets/lekiwi_so101/`는 [Ekumen-OS/lekiwi](https://github.com/Ekumen-OS/lekiwi)
(`packages/lekiwi_sim/lekiwi_sim/assets/`, **Apache-2.0**, `LICENSE.md` 동봉)에서 그대로 가져온
LeKiwi 베이스 + SO-101(so_arm100) 팔 결합 MJCF/메시다. 원본은 수정하지 않았고, 우리가 추가한
씬(`assets/scenes/pick_place_scene.xml`)에서 `<include>`로 참조만 한다.

- `lekiwi/lekiwi.xml` — 옴니휠 베이스 (캡슐 지오메트리 + 이방성 마찰로 롤러 물리 근사)
- `so_arm100/so_arm100.xml` — SO-101 팔, 관절 6개(`Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw`),
  전부 position actuator (kp=50)

## 설치

```bash
pip install -r mujoco/requirements.txt
```

Python 3.14 / mujoco 3.11 / gymnasium 1.3 / stable-baselines3 2.9 조합으로 확인함
(이 저장소 루트의 `.venv`에 이미 설치돼 있음).

## 구조

```
mujoco/
  assets/
    lekiwi_so101/        vendored (Ekumen-OS/lekiwi, 원본 그대로)
    scenes/
      pick_place_scene.xml   베이스 weld 고정 + 물체(object) + 통(bin) + 카메라 추가
  sim/
    robot_env.py          공용 MuJoCo/Gymnasium 환경 (액션 스케일링, 관찰, 렌더링, 그립 감지)
    tasks.py               PickLiftTask / PickPlaceTask (reward shaping, 성공/종료 조건)
    envs.py                 SB3용 make_env() 팩토리
  train.py                 학습 CLI (PPO/SAC, 체크포인트, TensorBoard)
  play.py                   학습된 정책 재생 / 성공률 측정
```

## 액션 / 관찰

- **액션**: 6차원, [-1, 1] 정규화 → 각 관절 actuator의 실제 `ctrlrange`로 스케일 (Jaw 포함, 그리퍼도 위치 제어)
- **관찰**: 팔 qpos/qvel(6+6), 그리퍼 중심 world 좌표(3), 물체 world 좌표(3), 물체-그리퍼 상대좌표(3),
  물체 quat(4), 그리퍼 개폐량(1), 그립 여부(1), 이전 액션(6) [+ stage2: 물체-bin 상대좌표(3)]
- **그립 판정**: `fixed_jaw_pad_*`와 `moving_jaw_pad_*` 지오메트리가 동시에 물체와 접촉 중인지로 판단
  (조인트 각도가 아니라 실제 접촉 기반이라 그리퍼 방향 규약에 의존하지 않음)

## 학습 (커리큘럼)

```bash
# Stage 1: pick & lift
python mujoco/train.py --stage lift --timesteps 2000000 --n-envs 8

# Stage 2: pick & place — stage1 최고 성능 모델로 warm-start
python mujoco/train.py --stage place --timesteps 2000000 --n-envs 8 \
    --resume-from mujoco/runs/lift/best_model.zip
```

체크포인트/베스트 모델/TensorBoard 로그는 `mujoco/runs/<stage>/`에 쌓인다.

```bash
tensorboard --logdir mujoco/runs
```

## 재생 / 평가

```bash
python mujoco/play.py --model mujoco/runs/lift/best_model.zip --stage lift --episodes 5 --render human
python mujoco/play.py --model mujoco/runs/lift/best_model.zip --stage lift --episodes 1 \
    --render rgb_array --save-image snapshot.png
```

## 알려진 한계

- 실제 수렴까지의 전체 학습(수백만 스텝)은 시간이 오래 걸린다. 이 저장소에는 학습된 가중치가 포함돼 있지 않으니
  위 `train.py` 명령을 직접(가급적 백그라운드로) 실행해야 한다.
- `place` stage는 "이미 물체를 쥔 상태"로 리셋하는 커리큘럼 트릭 없이, stage1 reward shaping을 그대로 포함한 채
  carry/place 항만 추가했다 — stage1 warm-start 없이 처음부터 학습하면 훨씬 오래 걸린다.
- 베이스 이동(주행) 학습은 범위에 없다. 필요하면 `pick_place_scene.xml`의 weld를 제거하고 관찰/액션에 베이스
  바퀴 액추에이터를 추가해서 별도 태스크로 확장할 것.
