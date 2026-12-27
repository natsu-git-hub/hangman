#!/bin/sh
# Runs every experiment in order. Finished steps inside the experiments are skipped,
# so it's safe to stop this and start it again.
#   sh run_all.sh

cd "$(dirname "$0")"
PY=${PYTHON:-python3}
mkdir -p results/logs
step() { echo "== $1  $(date +%H:%M)"; $PY -u -m "$1" > "results/logs/$(echo "$1" | tr . _).log" 2>&1 || echo "   FAILED: see results/logs"; }

step players.games               # do both game engines agree?
[ -n "$SKIP_CPU" ] || {
step players.search
step players.lookahead
step players.ngram
}
step experiments.architectures   # choose the networks' settings on validation words
step players.neural              # then score them on the test words
step players.ensemble
step experiments.rl_methods
step players.rl
step experiments.more_words
step experiments.device_speed
[ -n "$SKIP_LOGISTIC" ] || {     # last and alone, because it needs the most memory
step players.logistic
step experiments.feature_sets
}
step experiments.paired
step experiments.figures
echo "== done  $(date +%H:%M)"
