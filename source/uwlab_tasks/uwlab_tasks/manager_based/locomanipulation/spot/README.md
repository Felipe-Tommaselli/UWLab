# Spot locomanipulation

High-level policies (10 Hz) that command a frozen low-level controller (50 Hz). UWLab trains these policies, spot-wbc runs
both in the digital twin and on the robot.

The controller is [RAI's RELIC policy](https://github.com/rai-opensource/relic) for the legs, plus inverse kinematics for
the arm (`mdp/relic_action.py`). Its license allows only non-commercial research. `mdp/wbc_action.py` runs
the whole-body policies of Faster instead.

## Tasks

| Task | Start | Success here | In the twin |
|---|---|---:|---:|
| `UW-Reach-Arm-Spot-v0` | target up to 3.4 m away | 94.8% | 4 of 4 |
| `UW-Push-Box-Arm-Spot-v0` | robot 2 to 4 m from the box, box up to 2 m from the goal | 98.8% | 24 of 24 |
| `UW-Tire-Arm-Spot-v0` | flat on the floor | 98.8% | 24 of 24, at 15.3 kg 47 of 48 |
| | upright | 97.0% | 16 of 24, at 15.3 kg 16 of 24 |

The box must end within 15 cm and 15 degrees of its goal: the red arrow on the box points like the green one on the floor.
The twin's tire weighs 6.5 kg unless noted.

## Joint limits

The controller enforces them, here and in spot-wbc, because a policy uses whatever a reward only discourages.

| | Limit |
|---|---|
| Commanded torque | 60% of the Spot Arm manual: 54 Nm at the shoulder and elbow, 14 Nm at the wrist |
| Elbow | bent by at least 30 degrees |
| Hip targets of the legs | at most 0.6 rad |
| Other arm joints | 10 degrees inside their range, 20 for the shoulder pitch, which sags |
| Gripper goal | at most 10 cm and 0.5 rad per axis ahead of the hand |

Contact can still exceed the torque limit.

## Starts

Rewards are sparse, so a policy only learns what some start can lead to. Success-guided sampling (SGS) picks the starts it
solves about half of the time.

| Tire start | What it teaches |
|---|---|
| `upright` | roll it to the goal |
| `leaning` | push up a tire that rests on the arm |
| `lifted` | finish a lift: hooked starts after 1.5 s of random commands |
| `hooked` | lift a flat tire with the hand in its hole |
| `near` | put the hand in the hole |
| `anywhere` | walk there: the real task |

The box needs only `behind`, `turn` (at the goal, wrong heading), `around` and `anywhere`. All starts settle for 2 s with the controller holding still. The bank
is built at every launch and is not saved.

Every 2 to 4 seconds the robot is kicked by up to 1 m/s and 1 rad/s per axis, and the object by up to 0.3 m/s. A tilt of 30
degrees ends the episode, because spot-wbc then hands the robot over to the controller of Boston Dynamics.

## What we change from UWLab

Box and tire use the NIST rod setup of UWLab: rewards, PPO settings and SGS, except for:

| Setting | UWLab NIST | Ours | Why |
|---|---|---|---|
| Exploration noise | grows freely | at most 0.25 | larger noise knocks over the tire |
| Commands | used directly | smoothed: 0.8 of the last one | noise at 10 Hz cancels out and never lifted a flat tire |
| SGS start states | 32,768 | 4,096 | too few episodes to keep success rates fresh |
| SGS history per state | 100 episodes | 10 | same reason |
| Robots | 65,536 on 4 GPUs | 4,096 on one | 12 GB RTX A2000 |
| Gravity | grows during training | always on | Spot has to walk |
| Actions | arm and gripper | base and gripper-goal velocity | the controller moves the joints |
| Observations | point clouds | object poses with motion capture errors | simplest start |
| Physics | 100 Hz, 8 substeps | 200 Hz, 1 substep; box 150 Hz | as in the controller's training; faster |

Reach is separate: shaped rewards and hand-picked PPO settings.

## Assumptions

- One training seed per result.
- The jaw stays closed. RELIC can also tilt the body, change its height and lift a leg; none of these are used.
- Box and tire see the poses of the object and the goal through a motion capture: 2 mm of jitter, markers off by up to 1 cm
  and 1 degree, commands up to 60 ms late. These are guesses. The box policy trained without them, the twin has none.
- The floor is flat.
- The tire has the size, hollow shape and lip of [RAI's](https://sumo.rai-inst.com). Its weight is drawn from 5 to 16 kg.
- A good score here is not enough for contact: check it in the twin.

## Run

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task UW-Tire-Arm-Spot-v0 --logger wandb --video
python scripts/reinforcement_learning/rsl_rl/play.py --task UW-Tire-Arm-Spot-Play-v0 --num_envs 4 --viz newton --checkpoint MODEL.pt
python ../spot-wbc/benchmark/sgs_task.py score Tire --policy RUN/exported/policy.pt    # play.py exports it
```
