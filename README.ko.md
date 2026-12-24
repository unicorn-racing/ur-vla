<!-- ur-header:start -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-light.png" alt="UNICORN Racing" width="150">
  </picture>
</p>

<h1 align="center">UR-VLA</h1>

<p align="center"><b>1/10 레이싱카를 운전하면서 왜 그렇게 하는지 글로 말하는 소형 VLA</b></p>

<p align="center">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-2ED47A?style=flat-square">
  <a href="https://huggingface.co/jeongsang-ryu/ur-vla-500m"><img alt="model: Hugging Face" src="https://img.shields.io/badge/model-Hugging%20Face-FFD166?style=flat-square&logo=huggingface&logoColor=white"></a>
  <img alt="508M parameters" src="https://img.shields.io/badge/parameters-508M-6E8BFF?style=flat-square">
  <img alt="tested in: simulation" src="https://img.shields.io/badge/tested%20in-simulation%20only-F2A93B?style=flat-square">
</p>

<p align="center"><a href="README.md">English</a> · <b>한국어</b></p>

<p align="center">
  <img src="media/overtake.gif" width="100%" alt="느린 빨간 차를 추월하는 모습. 카메라 화면 아래에 모델이 쓴 글이 보인다">
</p>

<p align="center"><sub>지시: <i>"Go fast. Overtake slower cars."</i> 아래 글은 모델이 그 카메라 화면을 보고 직접 쓴 것이고, 초록 선은 모델이 낸 길입니다.</sub></p>

<table>
<tr>
<td width="33%" valign="top">

**💬 말로 시킵니다**<br>
"빠르게", "안전하게", "추월해라", "뒤에 있어라", "왼쪽으로"를 영어 문장으로 시키면 그에 맞게 달립니다.

</td>
<td width="33%" valign="top">

**🧠 이유를 씁니다**<br>
행동하기 전에 무엇이 보이고 무엇을 할지 씁니다. 그 글을 바꾸면 행동도 바뀝니다.

</td>
<td width="33%" valign="top">

**🔌 떼어서 씁니다**<br>
사진·지시·속도를 넣으면 길과 속도가 나옵니다. 모델은 시뮬레이터를 모르므로 다른 차에 연결할 수 있습니다.

</td>
</tr>
</table>
<!-- ur-header:end -->

| 앞차 따라가고 뒤에서 멈추기 | 처음 보는 트랙에서 혼자 달리기 |
|---|---|
| <img src="media/follow.gif" alt="빨간 차를 따라가다 뒤에 멈춘다"> | <img src="media/solo.gif" alt="굽은 트랙을 혼자 달린다"> |

## 차례

[어떻게 동작하나](#어떻게-동작하나) · [바로 써 보기](#바로-써-보기) · [내 코드에서 쓰기](#내-코드에서-쓰기) · [시킬 수 있는 말](#시킬-수-있는-말) · [내 차에 연결하기](#내-차에-연결하기) · [결과](#결과) · [직접 학습하기](#직접-학습하기) · [한계](#한계)

## 어떻게 동작하나

```mermaid
flowchart LR
  subgraph IN["입력"]
    A["앞 카메라<br/>512 x 320"]
    B["지시 문장<br/>'Go fast. Overtake slower cars.'"]
    C["자기 속도<br/>(바퀴)"]
  end
  subgraph VLA["ur_vla: 초당 4~8번"]
    D["SmolVLM2-500M"] --> E["reasoning 글"]
    E --> F["앞으로 갈 점 8개<br/>+ 목표 속도"]
  end
  subgraph T["ur_vla: 초당 20번"]
    G["추종기<br/>pure pursuit"]
  end
  A --> D
  B --> D
  C --> D
  F --> G
  G --> H["조향각 [rad]<br/>속도 [m/s]"]
```

1. **모델이 글을 씁니다.** 카메라 사진 한 장, 지시 문장, 자기 속도를 보고 몇 문장을 씁니다.
   *"A left bend is coming. I am in the middle. A red car is 0.8 m ahead in the middle. There is no room to pass, so I wait behind: I slow down to 0.5 m/s and go straight."*
2. **모델이 행동을 냅니다.** 학습된 질의 토큰 9개가 사진·지시·방금 쓴 글을 읽고, 작은 신경망이 **길 위의 점 8개**(0.3 m 간격, 앞으로 2.4 m, 차 기준)와 **목표 속도 1개**를 냅니다. 글자가 아니라 숫자로 바로 나옵니다.
3. **추종기가 조향합니다.** 모델은 한 번 답하는 데 0.1~0.5초가 걸려 직접 조향하기엔 느립니다. 그 사이에는 pure pursuit가 마지막 점들을 20 Hz로 따라갑니다. 사진을 찍은 뒤 차가 움직인 만큼을 바퀴 속도와 자이로로 계산하므로, 답이 늦게 와도 길이 어긋나지 않습니다.

달릴 때 쓰는 입력은 카메라, 바퀴 속도, 자이로뿐입니다. 지도, 위치, 라이다, 상대 차 위치, 안전 필터는 쓰지 않습니다.

## 바로 써 보기

파이썬 3.10 이상이 필요하고, 실시간으로 쓰려면 빈 메모리 3 GB가 있는 NVIDIA GPU가 필요합니다. 가중치(1 GB)는 처음 쓸 때 자동으로 받습니다.

```bash
git clone https://github.com/unicorn-racing/ur-vla.git && cd ur-vla
```

**1. 사진 한 장을 보여 주고 물어보기** (시뮬레이터 필요 없음)

```bash
pip install -e ".[model]"
python -m ur_vla.demo examples/*.jpg --instruction "Go fast. Overtake slower cars." --out out/
```

모델이 쓴 글, 목표 속도, 마지막 점의 위치가 나오고, `out/`에 길을 그린 사진이 저장됩니다.

**2. 시뮬레이터에서 달려 보기** (NVIDIA GPU, 리눅스)

```bash
pip install -e ".[sim]"
python -m ur_vla_sim.drive --track bean --leader 0.6 --instruction "Go fast. Overtake slower cars." --out overtake.mp4
python -m ur_vla_sim.drive --track bean --leader 0.6 --instruction "Drive safely. Stay behind the car ahead." --out follow.mp4
```

달리는 동안 reasoning이 화면에 찍히고, 영상에는 카메라 화면, 길, 글이 함께 나옵니다. `--leader 0.6`은 앞에 느린 차를 놓습니다(빼면 혼자 달림). 다른 트랙은 `oval`, `serp`이고, `r12`, `r13`처럼 쓰면 새 무작위 트랙이 만들어집니다.

**3. 내 컴퓨터에서 얼마나 빠른지 재기**

```bash
python -m ur_vla.benchmark examples/*.jpg
```

> [!TIP]
> 처음 한 번은 컴파일하느라 최대 1분쯤 걸립니다. C 컴파일러와 파이썬 헤더가 필요합니다(`sudo apt install gcc python3-dev`). 없으면 경고를 내고 약 3배 느리게 동작합니다.

## 내 코드에서 쓰기

세 단계가 있습니다. 필요한 만큼만 쓰면 됩니다.

**모델만:** 사진 한 장을 넣으면 계획 하나가 나옵니다.

```python
from ur_vla import Policy

policy = Policy()  # jeongsang-ryu/ur-vla-500m을 받는다
plan = policy.act(image, "Drive normally. Stay behind the car ahead.", speed=1.2)

plan.text  # 모델이 쓴 reasoning
plan.waypoints  # (8, 2) 배열 [m]: x 앞, y 왼쪽, 차의 무게중심 기준
plan.speed  # 목표 속도 [m/s]
plan.latency  # 걸린 시간 [s]
```

`image`는 `(320, 512, 3)` 모양의 `uint8` RGB 배열입니다.

**모델 + 추종기:** 느린 모델과 빠른 제어를 이어 줍니다.

```python
from ur_vla import Driver, DriverConfig, Policy, VehicleGeometry

driver = Driver(
    Policy(), DriverConfig(instruction="Go fast. Overtake slower cars.", max_speed=1.0), VehicleGeometry(wheelbase=0.335, max_steer=0.42)
)
driver.start()  # 모델은 따로 도는 스레드에서 생각한다

driver.on_motion(stamp, wheel_speed, yaw_rate)  # 20 Hz 이상으로 부른다
driver.on_image(stamp, image)  # 사진이 올 때마다. 가장 새 것만 쓴다
command = driver.command(now)  # 제어 주기마다 부른다
command.steer, command.speed, command.status  # [rad] + 왼쪽, [m/s], "ok" 또는 속도가 0인 이유
```

사진, 바퀴 속도, 모델의 답 가운데 하나라도 끊기면 속도 명령이 0이 되고 `status`에 이유가 나옵니다. 달리는 중에 `driver.config.instruction`을 바꿔도 됩니다.

조향은 길에서 0.40 m + 0.15초 × 속도(0.3~0.8 m)만큼 앞의 점을 따라갑니다. 차가 좌우로 흔들리면 `DriverConfig(lookahead=Lookahead(base=0.40, per_speed=0.45, shortest=0.7, longest=1.5))`처럼 늘립니다. 길수록 차분하지만 굽이 안쪽을 더 자릅니다.

**모델을 다른 컴퓨터에서:** 차 위의 작은 컴퓨터에는 numpy와 pillow만 있으면 됩니다.

```bash
python -m ur_vla.server --host 0.0.0.0              # GPU 컴퓨터에서. 비밀번호가 없으니 믿을 수 있는 망에서만
```

```python
from ur_vla import Driver, RemotePolicy

driver = Driver(RemotePolicy("http://gpu-computer:8600"))
```

## 시킬 수 있는 말

속도 문장 하나와 상대 차·차로 문장 하나를 이어 씁니다. 학습에 쓴 표현은 종류마다 2~4개이고 [`language.py`](ur_vla/language.py)에 모두 있습니다.

| 속도 | 최고 속도 | | 행동 | 하는 일 |
|---|---|---|---|---|
| "Go fast." | 2.0 m/s | | "Overtake slower cars." | 빈 쪽으로 추월하고, 자리가 없으면 기다린다 |
| "Drive normally." | 1.4 m/s | | "Stay behind the car ahead." | 따라가고 뒤에서 멈춘다 |
| "Drive safely." | 0.9 m/s | | "Keep to the left side." / "... right side." | 그 차로로 달린다 |

학습에 없던 표현("Slow and safe, please. Never pass anyone, just follow.")도 따랐습니다. 전혀 다른 요청은 배운 범위 밖입니다.

## 내 차에 연결하기

시뮬레이터도 연결부 하나일 뿐입니다([`ur_vla_sim/connector.py`](ur_vla_sim/connector.py), 약 40줄). 실차용 연결부는 같은 일을 자기 토픽이나 드라이버로 하면 됩니다.

| `Driver`에 줄 것 | 어디서 | 조심할 것 |
|---|---|---|
| `on_image(stamp, image)` | 앞 카메라 → `ViewAdapter` | 학습 때 카메라와 같은 화면이어야 한다(아래) |
| `on_motion(stamp, speed, yaw_rate)` | 바퀴 오도메트리와 IMU, 20 Hz 이상 | **왼쪽**으로 돌 때 yaw rate가 +. 사진과 같은 시계를 쓴다 |
| `command(now)` | 제어 루프, 20~50 Hz | 차의 안전 정지(데드맨 스위치)를 반드시 거쳐 보낸다 |

**카메라.** 모델은 한 가지 카메라만 봤습니다. 세로 시야각 62°, 바닥에서 0.365 m, 아래로 15°입니다. `ViewAdapter`가 보정된 카메라의 사진을 그 화면으로 바꿉니다.

```python
from ur_vla.camera import ViewAdapter

adapt = ViewAdapter(K, distortion, size=(1280, 720), pitch_deg=-10)  # OpenCV 보정값, 아래를 보면 음수
print(f"{adapt.coverage:.0%}")  # 90 % 아래면 렌즈가 너무 좁다
driver.on_image(stamp, adapt(rgb_image))
```

렌즈 왜곡, 확대, 기울기는 맞추지만 높이는 못 맞춥니다. 카메라를 0.365 m 가까이에 다는 것이 좋습니다.

**처음 시험하는 순서**

1. 사진만 봅니다. 차에서 찍은 사진을 `ViewAdapter`로 바꿔 `python -m ur_vla.demo`에 넣고, 글이 맞는지 봅니다.
2. 차를 손으로 밀면서 `driver.command(now)`를 출력만 합니다. 왼쪽 굽이에서 왼쪽으로 꺾는지, 앞차 앞에서 멈추는지 봅니다.
3. 바퀴를 띄우고 돌려 본 뒤, 바닥에서 `max_speed=0.5`, "Drive safely."로 정지 버튼을 잡고 시작합니다.

> [!WARNING]
> **이 모델은 시뮬레이터 화면만 봤고 실차를 달려 본 적이 없습니다.** 실제 사진을 더해 다시 학습해야 할 수 있습니다. 길의 점은 뒤 차축보다 0.163 m 앞(무게중심)이 기준이고, 축간 거리와 최대 조향각은 `VehicleGeometry`에 적습니다.

## 결과

학습에 쓰지 않은 트랙 3개, 트랙마다 무작위 출발 16번씩 시드 2개입니다(글을 끈 시험은 시드 1개). 0.25초마다 판단하고 계획은 0.25초 늦게 도착합니다. 차의 모서리가 덕트에 닿거나 두 차가 겹치면 실패입니다.

| 부딪히지 않은 판 | 지시 | **UR-VLA** | 작은 CNN | UR-VLA, 글을 끔 | 선생(정확한 상태를 봄) | UR-VLA 추월 | UR-VLA 평균 속도 |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 혼자 | Drive normally. Stay behind the car ahead. | **96/96** | 96/96 | 48/48 | 96/96 | – | 1.39 m/s |
| 느린 차 따라가기 | Drive normally. Stay behind the car ahead. | **96/96** | 95/96 | 23/48 | 96/96 | – | 0.64 m/s |
| 느린 차 추월 | Go fast. Overtake slower cars. | **95/96** | 88/96 | 29/48 | 96/96 | 95/96 | 1.84 m/s |
| 두 대 모두 모델이 운전 | Go fast. Overtake slower cars. | **96/96** | 96/96 | 43/48 | 96/96 | 96/96 | 1.98 m/s |

- **실패한 한 판.** `serp` 트랙, 시드 1의 추월입니다. 왼쪽 굽이에서 앞차를 기다리다가 오른쪽 추월로 바꿨고, 앞차가 화면에서 사라진 뒤 굽이 방향과 자기 위치를 잘못 읽어 덕트에 닿았습니다.
- **2대에서 작은 CNN**도 부딪히지 않았지만, 추월은 96판 중 7판뿐이었습니다.
- **글이 사실인가?** 대부분 맞습니다. 글 114,384개를 시뮬레이터의 참값과 비교했습니다. 보이는 차를 99.9 % 말했고, 말한 차가 실제로 있던 경우는 98.3 %입니다. 거리 오차는 0.04 m(중앙값), 굽이 방향은 96.8 %, 자기 위치는 97.5 % 맞았습니다.
- **글이 행동에 영향을 주나?** 줍니다. 같은 사진에서 계획 문장만 "I stop"으로 바꾸면 매번 멈추고, "0.5 m/s"는 0.52 m/s, "1.5 m/s"는 1.50 m/s가 됩니다. "왼쪽으로"와 "오른쪽으로"는 끝점이 0.59 m 벌어집니다(`python -m ur_vla_sim.check_influence`).
- **안전하게 달리려면 글이 꼭 필요한가?** 꼭 그렇지는 않습니다. 이 모델은 글을 읽고 행동하도록 배워서 글을 끄면 나빠집니다(표). 하지만 글 없이 행동하도록 학습한 모델도 똑같이 안전했고, 같은 데이터로 학습한 작은 CNN도 대부분의 과제에서 그랬습니다. 글의 쓸모는 말로 시키는 것, 이유를 보여 주는 것, 행동을 바꿀 수 있다는 것입니다.
- **판단 한 번의 시간**(RTX 4080 SUPER, 다른 일이 없을 때): 글 포함 165 ms, 글 없이 26 ms, 컴파일하지 않으면 592 ms(`python -m ur_vla.benchmark examples/*.jpg`).

다시 재기:

```bash
scripts/evaluate_all.sh vla                         # 차 16대씩 24번, RTX 4080에서 약 1시간. 메모리가 적으면 JOBS=1
scripts/evaluate_all.sh cnn --driver cnn
SEEDS=0 scripts/evaluate_all.sh vla-no-text --text none
scripts/evaluate_all.sh expert --driver expert
python -m ur_vla_sim.summarize runs/
python -m ur_vla_sim.check_text runs/vla_*.npz
python -m ur_vla_sim.video runs/vla_pass_oval_s0.npz overtake.mp4 --car 0 --seconds 20
```

## 직접 학습하기

```bash
scripts/collect_all.sh                              # 시뮬레이터에서 라벨 붙은 사진 57,600장, 1.6 GB
python -m ur_vla_sim.train models/v0 --data "data/normal_*.npz" --steps 2500
python -m ur_vla_sim.train models/v1 --data "data/normal_*.npz,data/wrong_speed_*.npz" --steps 2000 --init models/v0
python -m ur_vla_sim.drive --policy models/v1
```

학습은 RTX PRO 6000에서 약 35분 걸렸고, `--batch 32`에 GPU 메모리 14 GB가 필요합니다.

- **선생.** 시뮬레이터의 정확한 상태를 보는 프로그램이 길과 속도를 정합니다([`expert.py`](ur_vla_sim/expert.py)). 모델은 사진만 보고 같은 행동을 하도록 배웁니다.
- **reasoning 라벨.** 사람이나 큰 모델이 쓴 글이 아닙니다. 시뮬레이터의 정확한 상태를 영어 문장 틀에 채워 자동으로 만들었습니다([`reasoning.py`](ur_vla_sim/reasoning.py)). 학습한 뒤에는 모델이 스스로 쓰지만, 말투와 내용은 이 틀을 따릅니다.
- **글이 행동에 쓰이게 하기.** 표본의 15 %는 글과 행동을 함께 다른 계획으로 바꿉니다. 사진으로는 알 수 없으니 글을 읽어야 맞힐 수 있습니다. 다른 15 %는 글을 뺍니다.
- **자기 속도를 베끼지 않게 하기.** 데이터의 40 %는 차를 자주 틀린 속도로 달리게 하고 맞는 속도를 라벨로 준 주행입니다. 이것이 없으면 모델이 지금 속도를 유지하려다 앞차에 부딪혔습니다.
- **학습하는 부분.** 단어 임베딩과 출력층을 뺀 508M 전부입니다. LoRA는 쓰지 않았습니다.

공개한 모델은 이 코드의 첫 판으로 같은 방법을 써서 학습했습니다. 데이터는 다시 만들 수 있어 따로 올리지 않았습니다.

## 한계

- 시뮬레이션, 카메라 한 대, 한 종류의 트랙(평지, 폭 1.6 m, 덕트)에서만 시험했습니다. 경사, 다른 벽, 빨간 차가 아닌 다른 차는 시험하지 않았습니다.
- 최고 2 m/s로 느립니다. 목표는 랩타임이 아니라 이유를 보여 주며 안전하게 달리는 것입니다.
- 상대 차는 얌전합니다. 차로를 지키고, 막거나 공격하지 않습니다.
- "No car ahead"는 정면에서 41°, 4 m 안에 차가 없다는 뜻입니다. 화면 가장자리에 보이는 옆 차는 말하지 않습니다.
- reasoning은 학습한 문장 틀을 따릅니다. 새로운 상황을 자유롭게 생각하는 것은 아닙니다.
- 시뮬레이터에서 두 차는 서로 보이지만 부딪히지 않고 통과합니다. 겹치면 충돌로 셉니다.

## 무엇이 어디에 있나

```text
ur_vla/          모델, 추종기, Driver, 카메라 변환, 서버. 시뮬레이터도 ROS도 필요 없음
ur_vla_sim/      시뮬레이터(MuJoCo Warp), 선생, 데이터, 학습, 평가, 영상
scripts/         데이터 전부 모으기, 평가 전부 돌리기
examples/        카메라 사진 3장
tests/           pip install -e ".[test]" && pytest
```

## 라이선스와 인용

코드는 MIT([`LICENSE`](LICENSE)), 가중치는 바탕 모델과 같은 Apache-2.0이고, 나머지는 [`NOTICE.md`](NOTICE.md)에 있습니다. 인용은 [영어 README](README.md#license-and-citation)의 BibTeX를 써 주세요.
