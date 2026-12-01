#!/usr/bin/env bash
# The experiments of the paper, in order.  Routes, LA, oracle and policy runs
# and expert-iteration labels skip what already exists, and a model is trained
# only if it does not exist yet, so a stopped step resumes when run again.
# The look-ahead and oracle steps take most of the time (thousands of CPU
# hours in total); they can be split over machines with --slice i/n.
set -euo pipefail
cd "$(dirname "$0")"
W=${WORKERS:-8}
OAT=kwh300,kwh700,kwh900,kw150,kw700,kw1000,cs30,cs100
POOL=base,$OAT
MODELS=${CAB_HOME:-.}/models
have() { [ -f "$MODELS/$1_meta.json" ]; }         # model $1 already trained

# 1. Routes: 900 base routes, the one-at-a-time variants, mixed charger powers
python -m src.instances base
python -m src.instances oat
python -m src.instances mixed

# 2. The look-ahead (LA): training data and reference
python -m src.lookahead base --workers "$W"
for g in ${OAT//,/ }; do
  python -m src.lookahead "$g" --split fit --workers "$W"
  python -m src.lookahead "$g" --split val --workers "$W"
done
for g in pmix mix; do
  python -m src.lookahead "$g" --split fit --workers "$W"
  python -m src.lookahead "$g" --split test --workers "$W"
done

# 3. Oracle: test routes, and the validation routes of the base case
python -m src.oracle base --split test
python -m src.oracle base --split val
for g in pmix mix; do python -m src.oracle "$g" --split test --time-limit 600 --cold; done

# 4. Training data and networks: base case, single-power routes (A), mixed powers (B)
python -m src.dataset base ${OAT//,/ } pmix mix
have net || python -m src.train --tag net
have netA || python -m src.train --tag netA --fset T --groups "$POOL"
have netB || python -m src.train --tag netB --fset T --groups "$POOL,pmix,mix" --threads 16

# 5. Table 1: greedy and network, alone and with the rollout; the network
#    without the safety filter; the rollout at every stop (validation routes)
export OMP_NUM_THREADS=1
python -m src.evaluate greedy --rollout --name test_greedy --workers "$W"
python -m src.evaluate net --rollout --name test_net --workers "$W"
python -m src.evaluate net --no-filter --no-bay-overhead --name nofilter_net --workers "$W"
python -m src.evaluate net --split val --rollout --name val_net --workers "$W"
python -m src.evaluate net --split val --rollout --every-stop --name val_net_every --workers "$W"

# 6. Expert iteration, two rounds, each from the network of the previous round
python -m src.expert collect net --name exit_r1 --workers "$W"
have net_exit1 || python -m src.expert finetune net --labels exit_r1 --out net_exit1 --threads 16
python -m src.expert collect net_exit1 --name exit_r2 --workers "$W"
have net_exit2 || python -m src.expert finetune net_exit1 --labels exit_r2 --original net \
  --out net_exit2 --threads 16
python -m src.evaluate net_exit2 --rollout --name test_net_exit2 --workers "$W"

# 7. Table 2: mixed charger powers; expert iteration of B on the mixed training routes
python -m src.evaluate greedy --group mixed --name mixed_greedy --workers "$W"
python -m src.evaluate netA --group mixed --rollout --name mixed_netA --workers "$W"
python -m src.evaluate netB --group mixed --rollout --name mixed_netB --workers "$W"
python -m src.expert collect netB --group pmix,mix --name exitB_r1 --workers "$W"
have netB_exit1 || python -m src.expert finetune netB --labels exitB_r1 --anchor "$POOL,pmix,mix" \
  --out netB_exit1 --threads 16
python -m src.expert collect netB_exit1 --group pmix,mix --name exitB_r2 --workers "$W"
have netB_exit2 || python -m src.expert finetune netB_exit1 --labels exitB_r2 --original netB \
  --anchor "$POOL,pmix,mix" --out netB_exit2 --threads 16
python -m src.evaluate netB_exit2 --group mixed --rollout --name mixed_netB_exit2 --workers "$W"

# 8. Tables 1 and 2, the numbers of the text, and Figure 2
python -m src.report
python -m src.figure
