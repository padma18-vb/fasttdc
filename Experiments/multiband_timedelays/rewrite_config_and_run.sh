#!/usr/bin/env bash
set -euo pipefail

# Path to the actual config file on disk
CONFIG_FILE="InferenceRuns/exp0_8_config.py"

# seed:band pairs, in order
declare -a SEEDS=(4 5 6 7 8 9)
declare -a BANDS=(u g r i z y)

for idx in "${!SEEDS[@]}"; do
    seed="${SEEDS[$idx]}"
    band="${BANDS[$idx]}"

    echo "=== Running seed=${seed}, band=${band} ==="

    sed -i -E "s/^RANDOM_SEED = .*/RANDOM_SEED = ${seed}/" "${CONFIG_FILE}"
    sed -i -E "s/^band = .*/band = '${band}'/" "${CONFIG_FILE}"

    python3 step08_datavectors.py --config exp0_8_config --use_td_measurements
    python3 step08_inference.py --config exp0_8_config --use-multiprocess

    echo "=== Finished seed=${seed}, band=${band} ==="
done

echo "All runs complete."