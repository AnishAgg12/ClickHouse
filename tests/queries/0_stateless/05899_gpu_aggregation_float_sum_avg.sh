#!/usr/bin/env bash

# Checks `sum` and `avg` of `Float32` and `Float64` on the device: that every query below is aggregated there, as `EXPLAIN`
# shows, and that it returns what the CPU returns, with keys and without, by each way the device groups: a hash table, by
# buckets through cuDF, and in the order of the keys.
#
# A `sum` and an `avg` of a `Float32` accumulate in a `Float64`, as ClickHouse does, where cuDF sums a `Float32` into a
# `Float32`. The values are multiples of an eighth whose sums need more than the 24 bits of the mantissa of a `Float32`, so
# that a `Float32` accumulator gives other sums, while in a `Float64` every sum is exact whatever order the values are added
# in. `inf` and `-inf` take part as they are: a group holding both sums to a `NaN`, as does a group with a `NaN`.
#
# Where the build has no GPU support, or the machine no usable device, the setting is not applied and both sides of
# every comparison run on the CPU - the checks hold trivially, as in `05176_gpu_aggregation_group_by_sum`.

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

# The values: `f32` positive and `f64` of both signs, multiples of an eighth; `s32` and `s64` the same small numbers
# with special values in some groups of `k` only, so that the other groups stay finite:
#   k = 1: a `NaN` here and there, k = 2: an `inf`, k = 3: a `-inf`, k = 4: both infinities, k = 5: `NaN`s only.
# `kmany` is a key of many groups. Each part of `gpu_floats_sorted` holds its own range of `k`, so that the device may
# group it in the order of the key.
$CLICKHOUSE_CLIENT --query "
    CREATE TABLE gpu_floats (k UInt8, ks String, kmany UInt32, f32 Float32, f64 Float64, s32 Float32, s64 Float64)
    ENGINE = MergeTree ORDER BY tuple() SETTINGS min_rows_for_wide_part = 0, min_bytes_for_wide_part = 0;
    SYSTEM STOP MERGES gpu_floats;

    CREATE TABLE gpu_floats_sorted (k UInt8, f32 Float32, s32 Float32)
    ENGINE = MergeTree ORDER BY k SETTINGS min_rows_for_wide_part = 0, min_bytes_for_wide_part = 0, index_granularity = 1024;
    SYSTEM STOP MERGES gpu_floats_sorted;
"

for part in 0 1 2; do
    $CLICKHOUSE_CLIENT --query "
        INSERT INTO gpu_floats
        SELECT k, toString(number % 5), number % 50000, (number % 4001) / 8, (number % 4001 - 2000) / 8, toFloat32(s), s
        FROM
        (
            SELECT number, number % 13 AS k,
                   multiIf(
                       k = 5, nan,
                       k = 1 AND number % 97 = 0, nan,
                       k = 2 AND number % 89 = 0, inf,
                       k = 3 AND number % 83 = 0, -inf,
                       k = 4 AND number % 79 = 0, if(number % 2 = 0, inf, -inf),
                       (number % 101) / 4 - 12) AS s
            FROM numbers($part * 400000, 400000 + $part)
        )"
    $CLICKHOUSE_CLIENT --query "
        INSERT INTO gpu_floats_sorted
        SELECT $part * 10 + number % 10, (number % 4001) / 8, if(number % 10 = 4 AND number % 79 = 0, inf, (number % 101) / 4 - 12)
        FROM numbers(300000)"
done

GPU_SETTINGS=()
if [ "$($CLICKHOUSE_CLIENT --query "SELECT value FROM system.build_options WHERE name = 'USE_GPU'")" == "1" ]; then
    # A device that fails for any other reason than being absent is a bug, and is reported as one
    # rather than being compared with itself on the CPU.
    PROBE_ERROR=$($CLICKHOUSE_CLIENT --allow_experimental_gpu_aggregation 1 \
        --query "SELECT sum(k) FROM gpu_floats" 2>&1 > /dev/null)
    if [ -z "$PROBE_ERROR" ]; then
        GPU_SETTINGS=(--allow_experimental_gpu_aggregation 1)
    elif [[ "$PROBE_ERROR" != *"Cannot aggregate on a GPU"* ]]; then
        echo "$PROBE_ERROR"
    fi
fi

# Prints where the query is aggregated - `device` where `EXPLAIN` names a step of the device, `cpu` where it does not -
# and whether it returns what the CPU returns. The arguments after the query are settings of the device's side.
function check()
{
    local query="$1"
    shift
    local where="device"
    local on_cpu
    local on_gpu

    if [ ${#GPU_SETTINGS[@]} -ne 0 ]; then
        local plan
        plan=$($CLICKHOUSE_CLIENT "${GPU_SETTINGS[@]}" "$@" --query "EXPLAIN $query")
        if [[ "$plan" != *"ReadFromGPUCompressedColumns"* && "$plan" != *"GPUAggregating"* ]]; then
            where="cpu"
        fi
        on_gpu=$($CLICKHOUSE_CLIENT "${GPU_SETTINGS[@]}" "$@" --query "$query" 2>&1)
    else
        on_gpu=$($CLICKHOUSE_CLIENT --query "$query" 2>&1)
    fi
    on_cpu=$($CLICKHOUSE_CLIENT --query "$query" 2>&1)

    if [ "$on_cpu" == "$on_gpu" ]; then
        echo "$where ok"
    else
        echo "$where MISMATCH for '$query' $*"
        echo "  on the CPU: $(echo "$on_cpu" | head -5 | tr '\n' ' ')"
        echo "  on the GPU: $(echo "$on_gpu" | head -5 | tr '\n' ' ')"
    fi
}

echo "- without keys"
check "SELECT sum(f32), sum(f64) FROM gpu_floats"
check "SELECT sum(f32), sum(f32 * 2), sum(s64) FROM gpu_floats"
check "SELECT sum(s32), sum(s64) FROM gpu_floats WHERE k = 0 OR k > 5"
check "SELECT sum(s32), sum(s64) FROM gpu_floats"
check "SELECT sum(f32) FROM gpu_floats" --gpu_aggregation_batch_bytes 4096

# Each grouped query by a hash table, the default, and by buckets through cuDF.
for method in "--gpu_aggregation_hash_table 1" "--gpu_aggregation_hash_table 0"; do
    # shellcheck disable=SC2206
    method_settings=($method)
    echo "- with keys, $method"
    check "SELECT k, sum(f32) FROM gpu_floats GROUP BY k ORDER BY k" "${method_settings[@]}"
    check "SELECT k, sum(f32), sum(f64), count() FROM gpu_floats GROUP BY k ORDER BY k" "${method_settings[@]}"
    check "SELECT k, sum(s32), sum(s64) FROM gpu_floats GROUP BY k ORDER BY k" "${method_settings[@]}"
    check "SELECT k, avg(f32), avg(f64) FROM gpu_floats GROUP BY k ORDER BY k" "${method_settings[@]}"
    check "SELECT k, avg(s32), avg(s64) FROM gpu_floats GROUP BY k ORDER BY k" "${method_settings[@]}"
    check "SELECT k, sum(f32), avg(f32), sum(f64), avg(s32) FROM gpu_floats GROUP BY k ORDER BY k" "${method_settings[@]}"
    check "SELECT k, sum(f32), max(k) FROM gpu_floats GROUP BY k ORDER BY k" "${method_settings[@]}"
    check "SELECT ks, sum(f32), avg(s32), sum(s64) FROM gpu_floats GROUP BY ks ORDER BY ks" "${method_settings[@]}"
    check "SELECT kmany, sum(f32), avg(f64), count() FROM gpu_floats GROUP BY kmany ORDER BY kmany" "${method_settings[@]}" --gpu_aggregation_batch_bytes 65536
    check "SELECT k, sum(f32), avg(s32) FROM gpu_floats GROUP BY k ORDER BY k" "${method_settings[@]}" --gpu_aggregation_batch_bytes 4096
    check "SELECT k, sum(f32), avg(s64) FROM gpu_floats WHERE f64 > 100.5 GROUP BY k ORDER BY k" "${method_settings[@]}"
    check "SELECT ks, sum(s32) FROM gpu_floats WHERE s32 < 0 GROUP BY ks ORDER BY ks" "${method_settings[@]}"
done

echo "- in the order of the keys"
check "SELECT k, sum(f32), avg(f32), count() FROM gpu_floats_sorted GROUP BY k ORDER BY k"
check "SELECT k, sum(s32), avg(s32) FROM gpu_floats_sorted GROUP BY k ORDER BY k" --gpu_aggregation_batch_bytes 4096
check "SELECT k, sum(f32) FROM gpu_floats_sorted WHERE f32 > 250 GROUP BY k ORDER BY k"

$CLICKHOUSE_CLIENT --query "DROP TABLE gpu_floats"
$CLICKHOUSE_CLIENT --query "DROP TABLE gpu_floats_sorted"
