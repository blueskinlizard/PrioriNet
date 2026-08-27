#!/usr/bin/env bash

set -euo pipefail

NO_METRICS=false
REFINEMENT_MODE=none
PHASE_CAP=""
SKIP_UNTIL=""
ONLY=""

POSITIONAL=()
for arg in "$@"; do
  case "$arg" in
  --no-metrics) NO_METRICS=true ;;
  --refinement-mode=*) REFINEMENT_MODE="${arg#--refinement-mode=}" ;;
  --phase-cap=*) PHASE_CAP="${arg#--phase-cap=}" ;;
  --no-phase-cap) PHASE_CAP="none" ;;
  --resume=*) SKIP_UNTIL="${arg#--resume=}" ;;
  --only=*) ONLY="${arg#--only=}" ;;
  --*)
    echo "Unknown flag: $arg" >&2
    echo "Usage: ./benchmark.sh [results_file] [screenshot_dir] [--resume=\"title\"]" >&2
    echo "       [--no-metrics] [--refinement-mode=none|promote|bidirectional]" >&2
    echo "       [--phase-cap=N|--no-phase-cap] [--only=main|priority|iters|fixes]" >&2
    exit 2
    ;;
  *) POSITIONAL+=("$arg") ;;
  esac
done

case "$ONLY" in
"" | main | priority | iters | fixes) ;;
*)
  echo "--only must be one of: main, priority, iters, fixes (got '$ONLY')" >&2
  exit 2
  ;;
esac

RESULTS_FILE="${POSITIONAL[0]:-benchmark_results.json}"
SCREENSHOT_DIR="${POSITIONAL[1]:-./screenshots}"
[[ -z "$SKIP_UNTIL" ]] && SKIP_UNTIL="${POSITIONAL[2]:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

_skipping=false
_ran_any=false
if [[ -n "$SKIP_UNTIL" ]]; then
  _skipping=true
  echo "Resuming from: $SKIP_UNTIL"
fi

finish() {
  if [[ "$_ran_any" == false ]]; then
    echo ""
    echo "ERROR: no runs executed." >&2
    if [[ -n "$SKIP_UNTIL" ]]; then
      echo "  --resume title never matched: \"$SKIP_UNTIL\"" >&2
    fi
    if [[ -n "$ONLY" ]]; then
      echo "  --only=$ONLY selected a block that ran nothing" >&2
    fi
    exit 1
  fi
}

want_block() { [[ -z "$ONLY" || "$ONLY" == "$1" ]]; }

cleanup() {
  pkill -9 -f vite 2>/dev/null || true
  pkill -9 -f "npm run dev" 2>/dev/null || true
  pkill -9 -f "init_layout.py" 2>/dev/null || true
  pkill -9 -f "fa2_baseline.py" 2>/dev/null || true
  sleep 3
}
trap 'echo "Interrupted — cleaning up..."; cleanup; exit 1' INT TERM
cleanup

BASE_ARGS=(
  --headless
  --metrics_output "$RESULTS_FILE"
  --screenshot_dir "$SCREENSHOT_DIR"
  --enable_batching
  --max_iter 500
  --scaling_ratio 2.0
  --gravity 1.0
  --node_radius 1
  --mass_min 1
  --mass_max 30
  --no_stitch_phase
  --refinement_mode "$REFINEMENT_MODE"
)
[[ "$NO_METRICS" == false ]] && BASE_ARGS+=(--run_metrics)

FA2_ARGS=(
  --headless
  --metrics_output "$RESULTS_FILE"
  --screenshot_dir "$SCREENSHOT_DIR"
  --max_iter 500
  --scaling_ratio 2.0
  --gravity 1.0
  --node_radius 1
)
[[ "$NO_METRICS" == false ]] && FA2_ARGS+=(--run_metrics)
[[ "$PHASE_CAP" == "none" ]] && BASE_ARGS+=(--phase_cap 999)
[[ -n "$PHASE_CAP" && "$PHASE_CAP" != "none" ]] && BASE_ARGS+=(--phase_cap "$PHASE_CAP")

run_fa2() {
  local title="$1"
  shift
  if [[ "$_skipping" == true ]]; then
    if [[ "$title" == "$SKIP_UNTIL" ]]; then
      _skipping=false
    else
      echo "  [SKIP] $title"
      return
    fi
  fi
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "  RUN: $title"
  echo "════════════════════════════════════════════════════"
  _ran_any=true
  python ../priorinet/fa2_baseline.py \
    --metrics_title "$title" \
    "${FA2_ARGS[@]}" \
    "$@" || echo "  [FAILED] $title — continuing"
  cleanup
}

run() {
  local title="$1"
  shift
  if [[ "$_skipping" == true ]]; then
    if [[ "$title" == "$SKIP_UNTIL" ]]; then
      _skipping=false
    else
      echo "  [SKIP] $title"
      return
    fi
  fi
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "  RUN: $title"
  echo "════════════════════════════════════════════════════"
  _ran_any=true
  python ../priorinet/init_layout.py \
    --metrics_title "$title" \
    "${BASE_ARGS[@]}" \
    "$@" || echo "  [FAILED] $title — continuing"
  cleanup
}

PHASE_COUNTS=(2 3 5)

ITER_COUNTS=(500 1500)

D_NODES="../data/dataset_nodes.csv"
D_EDGES="../data/dataset_edges.csv"

ACTIV_NODES="../data/activsg70k_nodes.csv"
ACTIV_EDGES="../data/activsg70k_edges.csv"

TX_NODES="../data/power_grid(2)/nodes.csv"
TX_EDGES="../data/power_grid(2)/edges.csv"
TX_COLS="--node_id_col=bus --source_col=from_bus --target_col=to_bus"

D8_NODES="../data/dataset_nodes_8.csv"
D8_EDGES="../data/dataset_edges_8.csv"
D8_CAP="--max_edges=500000"

if want_block main; then

  for iters in "${ITER_COUNTS[@]}"; do

    run_fa2 "dataset | fa2-baseline | iters=${iters}" \
      --node_path="$D_NODES" --edge_path="$D_EDGES" \
      --max_iter=$iters

    for phases in "${PHASE_COUNTS[@]}"; do
      for mode in sequential parallel; do
        run "dataset | pca | $mode | graph-only | ${phases}-phase | iters=${iters}" \
          --node_path="$D_NODES" --edge_path="$D_EDGES" \
          --phase_count=$phases --phase_mode=$mode --priority_mode=pca \
          --pca_metrics pagerank degree_centrality \
          --max_iter=$iters
      done
    done

    run_fa2 "activsg70k | fa2-baseline | iters=${iters}" \
      --node_path="$ACTIV_NODES" --edge_path="$ACTIV_EDGES" \
      --max_iter=$iters

    for phases in "${PHASE_COUNTS[@]}"; do
      for mode in sequential parallel; do
        run "activsg70k | pca | $mode | graph-only | ${phases}-phase | iters=${iters}" \
          --node_path="$ACTIV_NODES" --edge_path="$ACTIV_EDGES" \
          --phase_count=$phases --phase_mode=$mode --priority_mode=pca \
          --pca_metrics pagerank degree_centrality \
          --max_iter=$iters

        run "activsg70k | pca | $mode | balanced | ${phases}-phase | iters=${iters}" \
          --node_path="$ACTIV_NODES" --edge_path="$ACTIV_EDGES" \
          --phase_count=$phases --phase_mode=$mode --priority_mode=pca \
          --pca_metrics pagerank degree_centrality \
          --domain_cols base_kv bus_type --domain_weights 0.3 0.3 \
          --max_iter=$iters
      done
    done

    run_fa2 "texas | fa2-baseline | iters=${iters}" \
      --node_path="$TX_NODES" --edge_path="$TX_EDGES" $TX_COLS \
      --max_iter=$iters

    for phases in "${PHASE_COUNTS[@]}"; do
      for mode in sequential parallel; do
        run "texas | pca | $mode | graph-only | ${phases}-phase | iters=${iters}" \
          --node_path="$TX_NODES" --edge_path="$TX_EDGES" $TX_COLS \
          --phase_count=$phases --phase_mode=$mode --priority_mode=pca \
          --pca_metrics pagerank degree_centrality \
          --max_iter=$iters

        run "texas | pca | $mode | balanced | ${phases}-phase | iters=${iters}" \
          --node_path="$TX_NODES" --edge_path="$TX_EDGES" $TX_COLS \
          --phase_count=$phases --phase_mode=$mode --priority_mode=pca \
          --pca_metrics pagerank degree_centrality \
          --domain_cols base_kv type_code --domain_weights 0.3 0.3 \
          --max_iter=$iters
      done
    done

    run_fa2 "dataset8 | fa2-baseline | iters=${iters}" \
      --node_path="$D8_NODES" --edge_path="$D8_EDGES" $D8_CAP \
      --max_iter=$iters

    for phases in "${PHASE_COUNTS[@]}"; do
      for mode in sequential parallel; do
        run "dataset8 | pca | $mode | graph-only | ${phases}-phase | iters=${iters}" \
          --node_path="$D8_NODES" --edge_path="$D8_EDGES" $D8_CAP \
          --phase_count=$phases --phase_mode=$mode --priority_mode=pca \
          --pca_metrics pagerank degree_centrality \
          --max_iter=$iters

        run "dataset8 | pca | $mode | balanced | ${phases}-phase | iters=${iters}" \
          --node_path="$D8_NODES" --edge_path="$D8_EDGES" $D8_CAP \
          --phase_count=$phases --phase_mode=$mode --priority_mode=pca \
          --pca_metrics pagerank degree_centrality \
          --domain_cols size flexibility --domain_weights 0.3 0.3 \
          --max_iter=$iters
      done
    done

  done # iters

fi # BLOCK A

if want_block fixes; then

  for phases in "${PHASE_COUNTS[@]}"; do
    for ds in "dataset|$D_NODES|$D_EDGES|" \
      "activsg70k|$ACTIV_NODES|$ACTIV_EDGES|" \
      "texas|$TX_NODES|$TX_EDGES|$TX_COLS" \
      "dataset8|$D8_NODES|$D8_EDGES|$D8_CAP"; do
      IFS='|' read -r dname dnodes dedges dextra <<<"$ds"

      run "$dname | pca | sequential | graph-only | ${phases}-phase | fix=gravity50" \
        --node_path="$dnodes" --edge_path="$dedges" $dextra \
        --phase_count=$phases --phase_mode=sequential --priority_mode=pca \
        --pca_metrics pagerank degree_centrality \
        --max_iter=500 --fragment_gravity_boost=50

      run "$dname | pca | sequential | graph-only | ${phases}-phase | fix=divided" \
        --node_path="$dnodes" --edge_path="$dedges" $dextra \
        --phase_count=$phases --phase_mode=sequential --priority_mode=pca \
        --pca_metrics pagerank degree_centrality \
        --max_iter=500 --iter_allocation=divided

      run "$dname | pca | sequential | graph-only | ${phases}-phase | fix=both" \
        --node_path="$dnodes" --edge_path="$dedges" $dextra \
        --phase_count=$phases --phase_mode=sequential --priority_mode=pca \
        --pca_metrics pagerank degree_centrality \
        --max_iter=500 --fragment_gravity_boost=50 --iter_allocation=divided
    done
  done

fi # BLOCK D

if want_block priority; then

  PRI_COMMON=(
    --node_path="$ACTIV_NODES" --edge_path="$ACTIV_EDGES"
    --phase_count=3 --phase_mode=sequential
  )

  run "activsg70k | priority=random | seq | 3-phase" \
    "${PRI_COMMON[@]}" --priority_mode=random

  run "activsg70k | priority=degree-only | seq | 3-phase" \
    "${PRI_COMMON[@]}" --priority_mode=degree_centrality

  run "activsg70k | priority=pagerank-only | seq | 3-phase" \
    "${PRI_COMMON[@]}" --priority_mode=pagerank

  run "activsg70k | priority=pca-composite | seq | 3-phase" \
    "${PRI_COMMON[@]}" --priority_mode=pca \
    --pca_metrics pagerank degree_centrality

  run "activsg70k | priority=domain-only | seq | 3-phase" \
    "${PRI_COMMON[@]}" --priority_mode=pca \
    --pca_metrics degree_centrality \
    --domain_cols base_kv bus_type --domain_weights 0.45 0.45

fi # BLOCK B

if want_block iters; then

  for iters in 100 250; do
    run "activsg70k | pca | seq | graph-only | 3-phase | iters=${iters}" \
      --node_path="$ACTIV_NODES" --edge_path="$ACTIV_EDGES" \
      --phase_count=3 --phase_mode=sequential --priority_mode=pca \
      --pca_metrics pagerank degree_centrality \
      --max_iter=$iters
  done

fi # BLOCK C

finish
