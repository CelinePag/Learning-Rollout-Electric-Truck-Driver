# Learning-enhanced Rollout Policies for Electric Truck Driver Scheduling

Céline Pagnier and Steffen J. S. Bakker

Department of Industrial Economics and Technology Management, Norwegian
University of Science and Technology, Trondheim, Norway

Code for the experiments of the paper.

A battery electric truck drives a long route with customers, charging stations
and rest areas.  At every stop the driver may charge, take a break or a daily
rest under the EU driving-time rules, while travel times are uncertain.  The
problem, the look-ahead, the greedy heuristic and the oracle are those of the
companion paper *Scheduling of driver activities for long-distance electric
truck operations under uncertainty* (Pagnier, Nattaf, Espinouse, Briand and
Bakker).  The policies are compared on the same realizations of the travel
times:

| policy | |
|---|---|
| LA | rolling-horizon look-ahead: at every stop, each action is scored by a MILP over the next 24 h for 25 travel-time scenarios |
| Greedy heuristic | a driver without planning tools: stops only when forced, charges to full |
| Oracle | the full-route MILP with the realized travel times known (hindsight benchmark) |
| Network | three neural networks trained on the LA's scores of every action (regret, feasibility in all scenarios, charging duration), behind a rule-based safety filter |
| + rollout | at decisive stops, the four best actions are simulated to the destination with the network under 32 common travel-time futures; also run with the greedy heuristic as the base policy |
| Expert iteration | the network is trained further, in two rounds, on the rollout's comparisons at the stops it reaches |

## Requirements

* Python 3.11 or later, and `pip install -r requirements.txt`
* Gurobi with a licence, and `pip install gurobipy` at the version of your
  licence.  Pyomo runs Gurobi through `gurobipy`, or through Gurobi's
  `gurobi.sh` (`gurobi.bat` on Windows) if that is on the `PATH`.

Tested with Python 3.11, numpy 2.4, Pyomo 6.10, PyTorch 2.13 (CPU),
matplotlib 3.10 and Gurobi 11.0.

## Code

| module | |
|---|---|
| `src/settings.py` | constants: driving-time rules, energy consumption, charging curve, travel-time distribution |
| `src/instances.py` | routes: generation, one-at-a-time variants, routes with chargers of different powers, loading |
| `src/vehicle.py` | simulator: the state transition of one stop |
| `src/rules.py` | actions available at a stop, one-step feasibility checks |
| `src/milp.py` | MILP of the full route and of the look-ahead window |
| `src/lookahead.py` | look-ahead policy (LA); records the score of every action, the training data |
| `src/oracle.py` | hindsight oracle |
| `src/greedy.py` | greedy heuristic |
| `src/features.py`, `src/dataset.py` | state and action features; training rows from the LA records |
| `src/models.py`, `src/train.py` | the three networks: definition, loading, training |
| `src/policy.py` | learned policy behind the safety filter; simulation of many trucks at once |
| `src/rollout.py` | decisive-state rollout, and the rollout of the greedy heuristic |
| `src/expert.py` | expert iteration: label collection and training |
| `src/evaluate.py` | runs of a policy (a network or the greedy heuristic), alone and with the rollout |
| `src/report.py` | Tables 1 and 2 and the numbers quoted in the text |
| `src/figure.py` | Figure 2 |

## Running the experiments

`bash run_experiments.sh` runs every step of the paper in order: routes, LA
and oracle runs, datasets, training, evaluation, expert iteration, then the
tables and the figure.  Each step resumes where it stopped.  A single step is,
for example,

```
python -m src.train --tag net
python -m src.evaluate net --rollout --name test_net --workers 8
python -m src.expert finetune net_exit1 --labels exit_r2 --original net --out net_exit2
```

The routes of the paper are in the repository of the companion paper,
<https://github.com/CelinePag/Scheduling-Electric-Truck-Driver>.  Copy its
`data/instances/base/` and `data/instances/oat/` into `data/instances/` before
running the script: the first step then keeps them and only builds the routes
with chargers of different powers from the base routes.

Everything is written next to the code (set `CAB_HOME` to write elsewhere):

```
data/instances/   routes: base/, oat/<variant>/, mixed/{train,val,test}/{pmix,mix}/
runs/             LA (one .jsonl record per decision and one .json summary per route)
                  and oracle runs
data/datasets/    training rows, one file per route group
data/labels/      expert-iteration labels
models/           trained networks
results/          policy runs, one line per route
figures/          Figure 2
```

Routes are split by seed: 1-19 for training, 20-21 for validation, 22-25 for
testing.  The LA runs dominate the computation: about a minute per decision
with 8 parallel solves, about 1,200 hours for the base routes and more for the
one-at-a-time routes and the routes with chargers of different powers.  The
oracle takes up to 2 hours per test route.  Both can be split over machines
with `--slice i/n`.  Expert iteration takes about 3 hours on 32 cores.

## Paper

| paper | runs (`results/`) | command |
|---|---|---|
| Table 1 | `test_greedy`, `test_net`, `test_net_exit2` | `python -m src.report` |
| Section 5.2: network without the safety filter, decisive stops, labeled stops of expert iteration | `nofilter_net`, `test_net`, `data/labels/exit_r1`, `exit_r2` | `python -m src.report` |
| Section 4.2: rollout at every stop, validation routes | `val_net`, `val_net_every` | `python -m src.report` |
| Table 2 | `mixed_greedy`, `mixed_netA`, `mixed_netB`, `mixed_netB_exit2` | `python -m src.report` |
| Figure 2 | the LA and oracle runs of the route, model `net` | `python -m src.figure` |

Network A (`netA`) is trained on the base routes and the eight one-at-a-time
variants, network B (`netB`) also on the training routes with chargers of
different powers.  Figure 1 is a diagram of the methods.

## Reproducibility

* Route geometry, queues and stored travel times follow from the seeds.  Time
  windows are centred on a deterministic schedule found by a MILP with a 5 %
  gap and a 2-minute limit, so their position can vary between machines.
  The routes of the companion repository are those of the paper, windows
  included.
* The LA seeds its scenarios by route and stop (`--seed`); the runs of the
  paper drew them without a seed, and the solver's time limits can make runs
  differ between machines.
* From the same LA records, the datasets, the networks (with the same number
  of threads), the rollout and the expert-iteration labels are deterministic.
