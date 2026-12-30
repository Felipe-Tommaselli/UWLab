# Spot locomanipulation

High-level policies (10 Hz) that command a frozen low-level controller (50 Hz). UWLab trains these policies, spot-wbc runs
both in the digital twin and on the robot.

The controller is [RAI's RELIC policy](https://github.com/rai-opensource/relic) for the legs, plus inverse kinematics for
the arm (`mdp/relic_action.py`). Its license allows only non-commercial research. The postponed NIST rod still uses the
whole-body policy of Faster (`mdp/wbc_action.py`).

## Tasks

| Task | Start | Success here | In the twin |
|---|---|---:|---:|
| `UW-Reach-Arm-Spot-v0` | target up to 3.4 m away | 98.4% | 4 of 4 |
| `UW-Push-Box-Arm-Spot-v0` | box up to 2 m from the goal | 99.6% | 24 of 24 |
| `UW-Tire-Arm-Spot-v0` | flat on the floor | 99.5% | 24 of 24, at 15.3 kg 13 of 24 |
| | upright | 93.6% | 17 of 24, at 15.3 kg 8 of 24 |
| `UW-NIST-Rod-Arm-Spot-v0` | | postponed | not run |

The twin's tire weighs 6.5 kg unless noted. Most heavy flat tires fail there because a hip swings past the safety stop of
spot-wbc. The tire task now ends the episode at that angle, but this policy was trained before.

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

The box needs only `behind`, `around` and `anywhere`. All starts settle for 2 s with the controller holding still. The bank
is built at every launch and is not saved.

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
| Observations | point clouds | exact object poses | simplest start |
| Physics | 100 Hz, 8 substeps | 200 Hz, 1 substep (rod 2) | as in the controller's training |

Reach is separate: shaped rewards and hand-picked PPO settings.

## Assumptions

- One training seed per result.
- The jaw stays closed. RELIC can also tilt the body, change its height and lift a leg; none of these are used.
- Object poses are exact, the floor is flat.
- The tire has the size, hollow shape and lip of [RAI's](https://sumo.rai-inst.com). Its weight is drawn from 5 to 16 kg.
- A good score here is not enough for contact: check it in the twin.

## Run

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task UW-Tire-Arm-Spot-v0 --logger wandb --video
python scripts/reinforcement_learning/rsl_rl/play.py --task UW-Tire-Arm-Spot-Play-v0 --num_envs 4 --viz newton --checkpoint MODEL.pt
python ../spot-wbc/benchmark/sgs_task.py score Tire --policy RUN/exported/policy.pt    # play.py exports it
```
