# Spot locomanipulation

High-level policies (10 Hz) that command a frozen whole-body controller (50 Hz). Faster trains the controller, UWLab trains
these policies, spot-wbc runs both in the digital twin and on the robot.

## Tasks

| Task | Start | Success here | In the twin |
|---|---|---:|---:|
| `UW-Reach-Arm-Spot-v0` | target up to 2.5 m away | 93% | 3 of 3 |
| `UW-Push-Box-Arm-Spot-v0` | box up to 2 m from the goal | 95% | 8 of 8 |
| `UW-Tire-Arm-Spot-v0` | tire flat on the floor | 0% | not run |
| | tire upright, policy trained on an older, wrong tire | 79% of 24 | 3 of 12 |
| `UW-NIST-Rod-Arm-Spot-v0`, postponed | hole more than 10 cm away | 0% | not run |
| | hole within 5 mm of the rod's axis | 75% | not run |

## What we change from UWLab

Box, tire and rod use the NIST rod setup of UWLab: rewards, PPO settings and success-guided sampling (SGS), except for:

| Setting | UWLab NIST | Ours | Why |
|---|---|---|---|
| Action noise | Gaussian, unbounded | bounded | noise grew until 59-88% of commands hit the limit |
| NIST rod noise | no practical cap | capped at 0.35 | Spot shook the rod out of the jaw |
| SGS start states | 32,768 | 4,096 | too few episodes to keep success rates fresh |
| SGS history per state | 100 episodes | 10 | same reason |
| Robots | 65,536 on 4 GPUs | 1,024 to 4,096 on one | 12 GB RTX A2000 |
| First second of an episode | trained on | ignored, left out of PPO | the controller's memory starts empty |
| Gravity | grows during training | always on | Spot has to walk |
| Actions | arm and gripper | base and gripper-goal velocity | the controller moves the joints |
| Observations | point clouds | exact object poses | simplest start |
| Physics | 100 Hz, 8 substeps | 200 Hz, 1 substep (rod 2) | as in the controller's training |

Reach is older and separate: shaped rewards and hand-picked PPO settings.

## Assumptions

- Nothing is tuned. Every result is one training seed.
- The controller is `../spot-wbc/policies/wrist`. The jaw stays closed, the body height and tilt are fixed, the floor is flat.
- Object poses are exact. Friction is drawn per robot, but the policies above trained with fixed values. The box scores 99% at its own.
- The tire has the size, hollow shape and lip of [RAI's](https://sumo.rai-inst.com), but weighs 5 to 8 kg instead of 15.
- A good score here is not enough for contact: check it in the twin.

## Run

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task UW-Push-Box-Arm-Spot-v0 --logger wandb --video
python scripts/reinforcement_learning/rsl_rl/play.py --task UW-Push-Box-Arm-Spot-Play-v0 --num_envs 4 --viz newton --checkpoint MODEL.pt
python ../spot-wbc/benchmark/sgs_task.py score Push-Box --policy RUN/exported/policy.pt    # play.py exports it
```
