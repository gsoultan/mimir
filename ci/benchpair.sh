#!/usr/bin/env bash
# Benchmarks the base and the pull request alternately, so that the two runs of
# each are seconds apart and the drift of a shared runner, whose speed changes
# over the hour, affects both. Running the whole base after the whole pull
# request made unrelated benchmarks look 20% slower, run after run.
#
#   ci/benchpair.sh BASE_DIR HEAD_DIR COUNT base.txt head.txt [FILTER]
#
# Both are compiled first. A benchmark that the base lacks runs for the pull
# request only. examples/benchgate.rs compares the outputs.
set -euo pipefail
base=$1 head=$2 count=$3 baseout=$4 headout=$5 filter=${6:-}
: > "$baseout"
: > "$headout"

# The programs of a checkout's benchmarks.
programs() {
  [ -f "$1/Cargo.toml" ] || return 0
  (cd "$1" && cargo bench --bench '*' --no-run 2>&1 | sed -n "s|.*(\\(target/[^)]*\\)).*|$1/\\1|p")
}
ours=$(programs "$head")
theirs=$(programs "$base")
for program in $ours; do
  name=$(basename "$program" | sed 's/-[0-9a-f]*$//')
  for _ in $(seq "$count"); do
    for old in $theirs; do
      if [ "$(basename "$old" | sed 's/-[0-9a-f]*$//')" = "$name" ]; then
        (cd "$base" && "$old" --bench $filter >> "$baseout")
      fi
    done
    (cd "$head" && "$program" --bench $filter >> "$headout")
  done
done
