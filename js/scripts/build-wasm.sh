#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p csrc wasm
cp ../src/*.c ../src/*.h ../src/catalog.json csrc/
emcc csrc/gen.c csrc/gen_controls.c csrc/gen_balance.c csrc/gen_table.c csrc/gen_cloud.c csrc/gen_math.c csrc/gen_tasks.c csrc/gen_series.c csrc/gen_benchmarks.c csrc/gen_function.c csrc/gen_designs.c -std=c11 -O2 -lm -o wasm/gen.js \
  -sMODULARIZE=1 -sSINGLE_FILE=1 -sSINGLE_FILE_BINARY_ENCODE=0 -sEXPORT_NAME=createGen \
  -sSTACK_SIZE=131072 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=16777216 -sMAXIMUM_MEMORY=1073741824 \
  -sENVIRONMENT=web,node \
  -sEXPORTED_FUNCTIONS='["_wg_function_check","_wg_function_sample","_wg_function_query","_wg_sparse_width","_wg_sparse_sample","_wg_shift_check","_wg_shift_sample","_wg_bayes_center","_wg_survival_check","_wg_survival_sample","_wg_survival_evaluate","_wg_ranking_sample","_wg_benchmark_check","_wg_drift_sample","_wg_drift_extended","_wg_longitudinal_sample","_wg_sequence_sample","_wg_sequence_extended","_wg_grouped_sample","_wg_cluster_new","_wg_cluster_free","_wg_cluster_sample","_wg_contaminate","_wg_series_check","_wg_series_sample","_wg_series_free","_wg_series_data","_wg_table_new","_wg_table_new_streams","_wg_table_free","_wg_table_sample","_wg_table_data","_wg_table_mask","_wg_table_batch_free","_wg_defaults","_wg_new","_wg_new_extended","_wg_new_controlled","_wg_feature_order","_wg_calibration","_wg_evaluate","_wg_free","_wg_sample","_wg_sample_rows","_wg_balance","_wg_data_free","_wg_data","_wg_cols","_wg_classes","_wg_parameters","_wg_parameter_count","_wg_error","_malloc","_free"]' \
  -sEXPORTED_RUNTIME_METHODS='["HEAPF64","HEAPU8","UTF8ToString"]'
