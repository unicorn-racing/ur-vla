<!-- ur-header:start -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-light.png" alt="UNICORN Racing" width="150">
  </picture>
</p>

<h1 align="center">UR-VLA</h1>

<p align="center"><b>A small vision-language-action model that drives a 1/10 race car and says why</b></p>

<p align="center">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-2ED47A?style=flat-square">
  <a href="https://huggingface.co/jeongsang-ryu/ur-vla-500m"><img alt="model: Hugging Face" src="https://img.shields.io/badge/model-Hugging%20Face-FFD166?style=flat-square&logo=huggingface&logoColor=white"></a>
  <img alt="508M parameters" src="https://img.shields.io/badge/parameters-508M-6E8BFF?style=flat-square">
  <img alt="tested in: simulation" src="https://img.shields.io/badge/tested%20in-simulation%20only-F2A93B?style=flat-square">
</p>

<p align="center"><b>English</b> · <a href="README.ko.md">한국어</a></p>

<p align="center">
  <img src="media/overtake.gif" width="100%" alt="The car overtakes a slower red car; the model's reasoning is shown below the camera picture">
</p>

<p align="center"><sub>Told <i>"Go fast. Overtake slower cars."</i> The text is what the model wrote for that camera picture; the green line is its plan.</sub></p>

<table>
<tr>
<td width="33%" valign="top">

**💬 Listens**<br>
"Go fast", "drive safely", "overtake", "stay behind", "keep left". The same car drives differently.

</td>
<td width="33%" valign="top">

**🧠 Explains**<br>
Before every action it writes what it sees and what it will do. Change that text and the action changes with it.

</td>
<td width="33%" valign="top">

**🔌 Plugs in**<br>
Image, instruction and speed in; path and speed out. The model knows nothing about the simulator, so you can connect your own car.

</td>
</tr>
</table>
<!-- ur-header:end -->

| Follow and stop behind a car | Drive alone on an unseen track |
|---|---|
| <img src="media/follow.gif" alt="The car follows a red car and stops behind it"> | <img src="media/solo.gif" alt="The car drives alone on a winding track"> |

## Contents

[How it works](#how-it-works) · [Quick start](#quick-start) · [Use it in your code](#use-it-in-your-code) · [What you can tell it](#what-you-can-tell-it) · [Connect your own car](#connect-your-own-car) · [Results](#results) · [Train your own](#train-your-own) · [Limits](#limits)

## How it works

```mermaid
flowchart LR
  subgraph IN["Input"]
    A["Front camera<br/>512 x 320"]
    B["Instruction<br/>'Go fast. Overtake slower cars.'"]
    C["Own speed<br/>from the wheels"]
  end
  subgraph VLA["ur_vla: 4-8 times a second"]
    D["SmolVLM2-500M"] --> E["Reasoning text"]
    E --> F["8 waypoints<br/>+ target speed"]
  end
  subgraph T["ur_vla: 20 times a second"]
    G["Tracker<br/>pure pursuit"]
  end
  A --> D
  B --> D
  C --> D
  F --> G
  G --> H["Steering [rad]<br/>speed [m/s]"]
```

1. **The model writes.** From one camera picture, a sentence and the car's own speed, it writes a few sentences:
   *"A left bend is coming. I am in the middle. A red car is 0.8 m ahead in the middle. There is no room to pass, so I wait behind: I slow down to 0.5 m/s and go straight."*
2. **The model acts.** Nine learned query tokens read the picture, the instruction and that text, and a small network turns them into
   **8 points on the road** (every 0.3 m, 2.4 m in total, seen from the car) and **one target speed**. These are plain numbers, not words.
3. **The tracker steers.** The model needs 0.1-0.5 s per answer, too slow for steering. In between, a pure pursuit tracker follows the last
   points at 20 Hz. It uses wheel speed and gyro to know how far the car has moved since the picture was taken, so a late answer still fits.

Input at run time is only the camera, the wheel speed and the gyro: no map, no position, no lidar, no other car's position, no safety filter.

## Quick start

You need Python 3.10+ and, for real-time speed, an NVIDIA GPU with 3 GB of free memory. The weights (1 GB) are downloaded on first use.

```bash
git clone https://github.com/unicorn-racing/ur-vla.git && cd ur-vla
```

**1. Ask the model about a picture** (no simulator)

```bash
pip install -e ".[model]"
python -m ur_vla.demo examples/*.jpg --instruction "Go fast. Overtake slower cars." --out out/
```

```text
examples/car_ahead.jpg
  I am in a gentle left bend. I am in the middle. A red car is 1.4 m ahead on the right side. The left side is free,
  so I overtake on the left: I hold 0.9 m/s and steer hard left.
  target speed 0.90 m/s, last waypoint 2.10 m ahead, +0.95 m left
```

**2. Let it drive in the simulator** (NVIDIA GPU; Linux)

```bash
pip install -e ".[sim]"
python -m ur_vla_sim.drive --track bean --leader 0.6 --instruction "Go fast. Overtake slower cars." --out overtake.mp4
python -m ur_vla_sim.drive --track bean --leader 0.6 --instruction "Drive safely. Stay behind the car ahead." --out follow.mp4
```

The reasoning is printed while it drives, and the video shows the camera picture, the plan and the text. `--leader 0.6` puts a slow car in
front; leave it out to drive alone. Other tracks: `oval`, `serp`, or `r12`, `r13`, ... for new random ones.

**3. Measure the speed on your computer**

```bash
python -m ur_vla.benchmark examples/*.jpg
```

> [!TIP]
> Fast generation is compiled on the first call (up to a minute) and needs a C compiler and the Python headers
> (`sudo apt install gcc python3-dev`). Without them the model still works, about 3x slower, and prints a warning.

## Use it in your code

Three levels; take the lowest one you need.

**Only the model:** one picture in, one plan out.

```python
from ur_vla import Policy

policy = Policy()  # downloads jeongsang-ryu/ur-vla-500m
plan = policy.act(image, "Drive normally. Stay behind the car ahead.", speed=1.2)

plan.text  # "The track is straight. I am in the middle. ..."
plan.waypoints  # (8, 2) array [m]: x forward, y left, from the car's centre of mass
plan.speed  # target speed [m/s]
plan.latency  # [s]
```

`image` is a `uint8` RGB array of shape `(320, 512, 3)`.

**Model and tracker:** a slow model and a fast control loop, connected.

```python
from ur_vla import Driver, DriverConfig, Policy, VehicleGeometry

driver = Driver(
    Policy(), DriverConfig(instruction="Go fast. Overtake slower cars.", max_speed=1.0), VehicleGeometry(wheelbase=0.335, max_steer=0.42)
)
driver.start()  # the model runs in its own thread

driver.on_motion(stamp, wheel_speed, yaw_rate)  # call at 20 Hz or more
driver.on_image(stamp, image)  # call for every picture; only the newest is used
command = driver.command(now)  # call at your control rate
command.steer, command.speed, command.status  # [rad] + = left, [m/s], "ok" or why the speed is 0
```

If pictures, wheel speed or answers stop coming, the speed command goes to 0 and `status` gives the reason. You can change
`driver.config.instruction` while driving.

The steering follows a point of the path 0.40 m + 0.15 s x speed ahead, between 0.3 and 0.8 m. If the car weaves, make it longer:
`DriverConfig(lookahead=Lookahead(base=0.40, per_speed=0.45, shortest=0.7, longest=1.5))`. Longer is calmer but cuts the inside of bends.

**Model on another computer:** the small computer on the car needs only numpy and pillow.

```bash
python -m ur_vla.server --host 0.0.0.0              # on the GPU computer; no password, use a network you trust
```

```python
from ur_vla import Driver, RemotePolicy

driver = Driver(RemotePolicy("http://gpu-computer:8600"))
```

## What you can tell it

One speed sentence and one sentence about the other car or the lane. These are the wordings of the training data; there are 2-4 of each
([`language.py`](ur_vla/language.py)).

| Speed | Top speed | | Behaviour | What it does |
|---|---|---|---|---|
| "Go fast." | 2.0 m/s | | "Overtake slower cars." | passes on the free side, waits if there is no room |
| "Drive normally." | 1.4 m/s | | "Stay behind the car ahead." | follows and stops behind it |
| "Drive safely." | 0.9 m/s | | "Keep to the left side." / "... right side." | drives in that lane |

It also followed wordings it had never seen ("Slow and safe, please. Never pass anyone, just follow."). Completely different requests are
outside its training.

## Connect your own car

The simulator is one connector ([`ur_vla_sim/connector.py`](ur_vla_sim/connector.py), 40 lines). A connector for a real car does the same with its own topics or drivers:

| Give the `Driver` | From | Watch out for |
|---|---|---|
| `on_image(stamp, image)` | front camera, through `ViewAdapter` | the picture must look like the training camera, see below |
| `on_motion(stamp, speed, yaw_rate)` | wheel odometry and IMU, 20 Hz or more | yaw rate positive when turning **left**; same clock as the images |
| `command(now)` | your control loop, 20-50 Hz | send it through your car's own safety stop (deadman switch), never around it |

**Camera.** The model has seen one camera only: 62° vertical field of view, 0.365 m above the floor, 15° down. `ViewAdapter` turns a
calibrated camera into that view:

```python
from ur_vla.camera import ViewAdapter

adapt = ViewAdapter(K, distortion, size=(1280, 720), pitch_deg=-10)  # OpenCV calibration; negative = looking down
print(f"{adapt.coverage:.0%} of the training view is covered")  # below about 90 %: the lens is too narrow
driver.on_image(stamp, adapt(rgb_image))
```

It corrects lens, zoom and pitch, but not the mounting height, so put the camera close to 0.365 m.

**A safe order for the first test**

1. Check the pictures alone: save some from the car, run them through `ViewAdapter` and `python -m ur_vla.demo`. Is the text true?
2. Push the car by hand and only print `driver.command(now)`. Does it steer left in a left bend? Does it stop in front of a car?
3. Wheels off the ground, then on the floor with `max_speed=0.5`, "Drive safely." and a hand on the stop button.

> [!WARNING]
> **The model has only seen simulated pictures and has never driven a real car.** Expect to need real pictures in the training data. The car
> centre used for the waypoints is 0.163 m ahead of the rear axle; wheelbase and largest steering angle are set in `VehicleGeometry`.

## Results

Three tracks that were not in the training data, random starts, two seeds of 16 per track (one seed with the text switched off). The model decides every 0.25 s and each plan arrives 0.25 s late.
A run fails if any corner of the car touches a duct or the two cars overlap.

| Runs without contact | Instruction | **UR-VLA** | Small CNN | UR-VLA, text switched off | Teacher (sees exact state) | UR-VLA overtook | UR-VLA mean speed |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Alone | Drive normally. Stay behind the car ahead. | **96/96** | 96/96 | 48/48 | 96/96 | – | 1.39 m/s |
| Follow a slower car | Drive normally. Stay behind the car ahead. | **96/96** | 95/96 | 23/48 | 96/96 | – | 0.64 m/s |
| Overtake a slower car | Go fast. Overtake slower cars. | **95/96** | 88/96 | 29/48 | 96/96 | 95/96 | 1.84 m/s |
| Two cars, both driven by the model | Go fast. Overtake slower cars. | **96/96** | 96/96 | 43/48 | 96/96 | 96/96 | 1.98 m/s |

- **The one failure.** Overtaking on `serp`, seed 1: in a left bend the model waited behind the car, then switched to passing on the right. The car left
  the picture, the model misread the bend and its own position, and it touched the duct.
- **The CNN with two cars** did not touch either, but overtook in only 7 of 96 runs.
- **Is the text true?** Mostly. Checked against the simulator on 114,384 texts: a car in view is mentioned 99.9 % of the time, a mentioned car is really there 98.3 %, its distance is off by 0.04 m (median), the side of the bend is right 96.8 % and the car's own position 97.5 %.
- **Does the text matter?** Yes. In the same picture, a plan replaced by "I stop" stops the car every time, "0.5 m/s" gives 0.52 m/s and "1.5 m/s"
  gives 1.50 m/s; "move left" and "move right" end 0.59 m apart (`python -m ur_vla_sim.check_influence`).
- **Is text needed for safe driving?** Not in general. This model learned to act on its text, so switching it off makes it worse (table). But a version trained to act without text drove as safely, and so does a small CNN on the same data for
  most tasks. The text gives instructions in plain language, an explanation, and a way to change the action.
- **Time per decision** (RTX 4080 SUPER, nothing else running): 165 ms with text, 26 ms without; 592 ms if not compiled (`python -m ur_vla.benchmark examples/*.jpg`).

Reproduce:

```bash
scripts/evaluate_all.sh vla                         # 24 runs of 16 cars, about 1 h on an RTX 4080; JOBS=1 for less memory
scripts/evaluate_all.sh cnn --driver cnn
SEEDS=0 scripts/evaluate_all.sh vla-no-text --text none
scripts/evaluate_all.sh expert --driver expert
python -m ur_vla_sim.summarize runs/
python -m ur_vla_sim.check_text runs/vla_*.npz
python -m ur_vla_sim.video runs/vla_pass_oval_s0.npz overtake.mp4 --car 0 --seconds 20
```

## Train your own

```bash
scripts/collect_all.sh                              # 57,600 labelled pictures, 1.6 GB, from the simulator
python -m ur_vla_sim.train models/v0 --data "data/normal_*.npz" --steps 2500
python -m ur_vla_sim.train models/v1 --data "data/normal_*.npz,data/wrong_speed_*.npz" --steps 2000 --init models/v0
python -m ur_vla_sim.drive --policy models/v1
```

About 35 minutes of training on an RTX PRO 6000; 14 GB of GPU memory with `--batch 32`.

- **Teacher.** A program that sees the simulator's exact state gives the waypoints and speed ([`expert.py`](ur_vla_sim/expert.py)). It learns nothing;
  the model learns to do the same from the picture alone.
- **Reasoning labels.** Written by a program, not by people or a larger model: English sentence templates filled in with the exact state
  ([`reasoning.py`](ur_vla_sim/reasoning.py)). After training the model writes its own text, but in the style of these templates.
- **Making the text count.** In 15 % of the samples text and action are both replaced by another plan, so the action can only be learned by
  reading the text. In another 15 % the text is left out.
- **Not copying its own speed.** 40 % of the data comes from drives in which cars were often forced to a wrong speed, with the right speed as the label. Without it the model kept its
  present speed and hit braking cars.
- **What is trained.** All 508M parameters except the word embeddings and the output layer; no LoRA.

The published model was trained with the first version of this code on the same recipe; the data itself is not published because it can be made again.

## Limits

- Simulation only, one camera, one kind of track: flat, 1.6 m wide, between ducts. Not tested on slopes, other walls or other cars than the red one.
- Slow: at most 2 m/s. The aim is safe, explained driving, not lap time.
- The other car is well-behaved: it keeps its lane and does not block or attack.
- "No car ahead" means no car within 41° of straight ahead and 4 m; a car next to you at the edge of the picture is not mentioned.
- The reasoning follows the templates of the training data. It is not free thinking about new situations.
- In the simulator the two cars see each other but pass through each other; an overlap is counted as a crash.

## What is where

```text
ur_vla/          the model, tracker, driver, camera adapter and server. No simulator, no ROS
ur_vla_sim/      simulator (MuJoCo Warp), teacher, data, training, evaluation, videos
scripts/         collect all data, run all evaluations
examples/        three camera pictures
tests/           pip install -e ".[test]" && pytest
```

## License and citation

MIT ([`LICENSE`](LICENSE)); weights Apache-2.0 like the base model; other parts in [`NOTICE.md`](NOTICE.md).

```bibtex
@software{ur_vla_2026,
  title  = {UR-VLA: a small vision-language-action model that drives a 1/10 race car and says why},
  author = {{UNICORN Racing}},
  year   = {2026},
  url    = {https://github.com/unicorn-racing/ur-vla}
}
```
