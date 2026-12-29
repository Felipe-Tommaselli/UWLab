# Spot locomanipulation

High-level policies that puppeteer a frozen whole-body controller (WBC) at 10 Hz.
Faster trains the WBC, UWLab trains these policies, spot-wbc is the digital twin and the robot.

## Rules

1. The WBC stays frozen. A failure is written down as a limit, it is not patched with a planner or a helper reward.
2. Sparse reward only: the NIST terms and weights (`sgs_env_cfg.py`). No shaping, no contact schedule, no demonstrations.
3. Exploration comes from the reset distribution and from success-guided sampling (SGS), reused from the NIST tasks.
4. A task is an object, a set of resets and a success test. Everything else is shared.
5. Command semantics, payload and joint gains follow spot-wbc.
6. Changing the reward, the WBC or the interface needs evidence that the resets are not the problem.
7. Training success rates are provisional. A result is `spot-wbc/benchmark/sgs_task.py score` from natural starts.

## Tasks

| Task | Question | Natural start | Success, held for 1 s |
|---|---|---|---|
| `UW-Reach-Arm-Spot-v0` | Does the whole stack work? Regression test | Target up to 2.5 m away | Gripper within 5 cm (0.5 s) |
| `UW-Push-Box-Arm-Spot-v0` | Contact while walking | 4 to 12 kg box up to 2 m from the goal, robot anywhere around it | Box at rest within 15 cm |
| `UW-Tire-Arm-Spot-v0` | Stand a tire up and bring it to the goal, as one task | 5 to 8 kg tire flat on the floor | Tire upright and at rest within 30 cm |
| `UW-NIST-Rod-Arm-Spot-v0` | Precision at 0.9 m with a loose rod | Rod in the jaw, hole up to 1 m away | The NIST test, not held: 2.5 mm, 1 mm deep, 1.4 deg |

- Navigation is not a task: reach already contains it.
- The glued-rod insertion was dropped. Its success test ignored the radius of the rod and nothing physical stood behind it.
- The tire has the size of the one in [Sumo](https://sumo.rai-inst.com), which weighs 15.3 kg. RAI commands the arm joints and
  trains with shaped rewards. Here the arm is a gripper goal behind a second policy, and the reward is sparse.

## Results, 2026-12-28

Deterministic policy, 1,024 episodes (358 for the hovering rod), another seed than in training. One training seed each.

| Task | Start | Success | Training |
|---|---|---:|---|
| Reach | natural | 92.7% | December 25, before the final gains and payload |
| Push | natural | 99.4% | 400 updates, 40 min |
| Push without SGS | natural | 96.8% | 400 updates |
| Tire | natural, flat | 0% | 600 updates, about 1.5 h |
| Tire | leaning on the arm, half of them flat | 33.1% | |
| Tire | upright | 94.1% | |
| NIST rod, postponed | hole within 10 cm of the tip | 40%, none of 213 beyond | 500 updates, about 3.3 h |
| NIST rod, postponed | hovering within 5 mm of the axis | 74.6% | |
| NIST rod, postponed | inside the hole | 93.0% | |

Failures:

- Push: 6 of 1,024 ran out of time. The chest and the front legs push, not the arm.
- Tire: the policy never walks to a flat tire, because no flat start was ever solved. At update 500 it solved 86% of
  the starts that lean by 20 to 45 degrees and 31% below 20. All tires it stood up stay upright without the robot.
- NIST rod: from a hovering start 23% run out of time, mostly without finding the hole, and 2% lose the rod.

The NIST rod is postponed, not solved. The run `nist5_sgs` was stopped while it still improved: in training the hovering starts
rose from 26 to 60% between updates 400 and 500, the far ones from 1 to 6%. To continue, train longer from `model_500.pt`, then
look at walking to a far hole. The board floats, a table under it is missing.

In the digital twin (Isaac Sim, through spot-wbc), where the harness sends the same commands:

| Task | Success | |
|---|---:|---|
| Reach | 3 of 3 | |
| Push | 8 of 8 | Goals on all sides, also behind the robot |
| Tire, upright | 0 of 13 | 97% here from the same start. The hand tips the tire over at first contact |

A score in this simulator is therefore not enough for a contact task. Nothing here ran on the robot.

## Run

```bash
source env_newton/bin/activate
python scripts/reinforcement_learning/rsl_rl/train.py --task UW-Push-Box-Arm-Spot-v0 --logger wandb --video
python scripts/reinforcement_learning/rsl_rl/play.py --task UW-Push-Box-Arm-Spot-Play-v0 --num_envs 4 --viz newton \
    --checkpoint logs/rsl_rl/spot_sgs/RUN/model_400.pt      # also exports the policy
python ../spot-wbc/benchmark/sgs_task.py score Tire --policy logs/rsl_rl/spot_sgs/RUN/exported/policy.pt --start upright
python ../spot-wbc/benchmark/sgs_task.py parity Tire --start upright
```

`play` always uses the natural start, so a tire lies flat and the robot stands still.

| Result | Run in `logs/rsl_rl/spot_sgs` | Checkpoint | W&B, project `spot_sgs` |
|---|---|---|---|
| Push | `2026-12-27_19-42-51_push2_sgs` | `model_400.pt` | `oxkubs0t` |
| Tire | `2026-12-27_22-00-25_tire3_sgs` | `model_600.pt` | `mw1lawe8` |
| NIST rod | `2026-12-28_05-56-36_nist5_sgs` | `model_500.pt` | `xffda8t7` |

## Resets

1. A NIST strategy draws the object and solves the arm for a random gripper pose, then the robot is put around the object.
2. `settled_strategy_chooser` lets the WBC hold still for 2 s. Physics does the job of hand-written contact states: overlaps
   are pushed out, and a tilted tire that falls towards the robot ends up leaning on its arm.
3. The NIST bank keeps an equal share of each strategy, without states that are fallen, moving, out of reach or already solved.
4. SGS samples the bank by recent success.

The WBC is recurrent and the bank does not store its memory. Each episode starts with zero memory, and for 1 s the actions are
ignored (`warmup_s`). `WarmupPPO` leaves those steps out of the batch. The memory stays hidden from the high-level policy, so
the problem is only partially observed.

## Command rate

The policy runs at 10 Hz because the NIST tasks do. The WBC runs at 50 Hz and physics at 200 Hz. Training at another rate was never
compared. RAI runs its skill policies at 50 Hz, with shaped rewards and 16,000 to 64,000 robots.

The policies trained at 10 Hz, run at other rates or with late actions, without retraining (1,024 episodes each):

| | 10 Hz | 25 Hz | 50 Hz | Actions 40 ms late | 100 ms late | Random, 0 to 100 ms |
|---|---:|---:|---:|---:|---:|---:|
| Push | 98.4% | 98.5% | 97.0% | 99.0% | 98.6% | 99.0% |
| Tire, upright | 94.2% | 93.4% | 93.1% | 91.6% | 93.8% | 93.4% |

So these behaviours do not need fast reactions. It does not tell what a policy trained at 50 Hz would find.

To train at another rate, keep these constant in seconds: `gamma` (0.99 at 10 Hz is 0.998 at 50 Hz), `lam` (0.95 is 0.99), the
rollout (32 steps are 160) and the success reward, which is multiplied by the time step (weight 100 is 500). Independent noise
at 50 Hz also moves the gripper goal 2.2 times less than at 10 Hz, so the first success gets harder to find.

## The flat tire

No strategy stood a flat tire up and kept it up: not the policy, not random commands, not a search over commands. Hypotheses, most
likely first, none proven:

1. The first 20 degrees are never discovered. No start has the hand already in the hole of a flat tire.
2. The WBC was not trained that low. Its gripper goals are 58 to 98 cm above the floor, the tire is 17.5 cm thick.
3. There is little to grab: the jaw stays closed, and the tire is a solid ring without a lip.
4. Strength, for heavy tires only. Starting the tilt from inside the hole takes about 49 N at 8 kg and 94 N at 15 kg.

The test that separates 1 from the rest: put the hand in the hole, then run `tire_feasibility.py`. The twin gap comes first, a
tire that stands up here would still fall there.

## Assumptions, checked on 2026-12-27

Measured in Newton with the joint gains of the digital twin. `spot-wbc/benchmark/wbc_limits.py` repeats the controller tests.

### Confirmed

| Assumption | Measurement |
|---|---|
| UWLab and the harness run the same controller | Joint targets agree within 1.2e-4 rad over 2,000 steps, for three controllers |
| Joint gains and torque limits are those of the twin | Stiffness within 0.04, damping and limits equal |
| The box slides with its own friction, not the floor's | 0.41 measured, 0.4 set. Tire: 1.03 measured, 1.0 set |
| The gripper can move at 0.3 m/s, Faster trains 0.12 | Lag grows from 18 to about 35 mm |
| The WBC can insert the NIST rod | A script that corrects the exact error of the tip inserts 89 to 93% of the hovering rods (`nist_feasibility.py`) |
| Body height, roll and pitch commands are not worth an action | 40 cm of commanded height move the body 8 cm, roll and pitch nothing, and the gripper reaches 1 cm lower |

### Wrong, and fixed

| Assumption | Measurement | Fix |
|---|---|---|
| Ignored steps are harmless | They stayed in the PPO batch and paid penalties | `WarmupPPO`, ignored actions become zero |
| 0.5 s fill the memory | The gripper still moves at 30 mm/s, and stops at 1 s | `warmup_s = 1.0` |
| A reset forgets the last episode | The first observation held the last gripper goal | The goal is set at reset |
| The NIST Gaussian fits | Its spread grew from 1 to 6 while the actions clip at 1, and 59 to 88% of the commands sat beyond the clip | Beta distribution, 5% at the limit |
| SGS follows the current skill | Its window of 100 episodes per state spans 900 iterations here, 120 at NIST scale | 10 episodes, 4,096 states |
| Success means solved | 3% of the tire starts were already solved, and a quarter of the pushed boxes left the goal within 0.5 s | Rest for 1 s, solved starts are rejected |
| Every start can be solved | Tires began up to 11 m away, and the gripper goal stopped 15 cm above a flat tire | Starts within 2.2 m, lower workspace |
| The newest controller is the best for contact | `straight` falls 16 of 16 times with 60 N sideways on the gripper, `wrist` never | `wrist` |
| The WBC can stand up the 15.3 kg tire of Sumo | A search over commands tilted a flat 5 kg tire by 86 degrees, a 10 kg one by 35 and a 15.3 kg one by 26 (`tire_feasibility.py`) | 5 to 8 kg |
| A tilted tire ends up leaning on the arm | It fell away from the robot: 10 of 4,096 starts leaned | The robot stands where the tire falls: about 650 lean |
| The place of a robot in the grid does not matter | Float32 positions are too coarse for the stiff NIST contacts. In 6 s the jaw lost 0% of the rods within 16 m of the origin and 93% beyond 64 m. Push, tire and reach do not depend on it | The NIST robots share the origin, only the viewer spreads them out |
| One command scale fits all tasks | Under the noise of an untrained policy the inserting script fell from 92% to 0%: Spot kept stepping and lost the rod | For the rod Spot walks on a full command only, and the gripper moves at 5 cm/s |
| The noise shrinks where precision pays | Without any success it only grew, to 0.55, and 83% of the episodes lost the rod | The noise of the rod policy is capped at 0.35 |
| The hole can be observed in the frame of the board | With perfect supervision the network was still 1 mm off, in the task frame 0.1 mm. The clearance is 0.1 mm | `seat_from_rod`, plus a copy clipped at 3 cm |
| An episode starts where the reset put the rod | The gripper moves 1 to 2 cm while the memory fills | The board follows the free rod during the ignored second |
| A success belongs to its episode | The success term ran before the term it reads, so the episode after each insertion was a success as well | Order of the terms. First and later episodes now agree |
| A failed insertion can be retried | The rod is pushed 28 mm into the jaw, and the finger touches the board after 4 mm | `rod_lost` ends the episode |
| Bolts are cheap | The mesh of each has over 10,000 triangles, and 7 times fewer steps per second near the hole | Convex hulls, as in UWLab |
| A closed jaw holds the rod with its collision hulls | They fill the mouth. Triangle meshes hold it but overflow the solver and are 3 times slower | Convex decomposition |

### Open

- Whether the WBC can stand up a flat tire. A search over commands tilted a 5 kg tire by 86 degrees from two starts in four, but it
  did not stay up.
- Why the tire policy fails in the twin. Upright starts succeed 0 of 13 times there and 97% here from the same start, with the same
  commands. The hand tips the tire over at first contact. Start distance, latency, self-collision and inertia are ruled out.
- Whether a policy trained at 25 or 50 Hz is better than one at 10 Hz.
- SGS against uniform sampling was only compared for push, with one seed each.
- The robots share the origin in the NIST task and wander off over the resets, so its training clips are badly framed.
- The arm has no latency here (4 to 6 ms in the twin), and the robot does not collide with itself.
- Box and tire friction are not randomized, and the policies observe exact object poses.
- The tire is a solid ring. A real one is hollow, with a lip that could be hooked.
- The NIST hole leaves 0.07 to 0.10 mm around the rod. `wrist` holds 0.4 mm when a perfect measurement corrects it.
- An NIST rod that starts inside the hole is seated by 88% of random commands, a hovering one never is. Only the other starts
  show skill.
- UWLab starts its rod training without gravity. A walking robot cannot.
- UWLab reached 80% on its NIST rod after 1.6 billion steps, 17 h on four L40S. One A2000 simulates 20 to 50 million in 6 h.

## Limits of the WBC

| | `wrist` | `straight` |
|---|---|---|
| Pushes forward until it stalls | about 70 N | about 75 N |
| Falls with 120 N against the body | 0 of 16 | 16 of 16 |
| Falls with 100 N against the gripper | 0 of 16 | 15 of 16 |
| Falls with 60 N sideways on the gripper | 0 of 16 | 16 of 16 |
| Lifts 80 N at the gripper, which sinks | 11 cm | 17 cm |
| Gripper error at the center of the workspace | 4 to 34 mm | 20 to 40 mm |
| Lowest fingertip while holding a pose | 13 cm | 15 cm |
