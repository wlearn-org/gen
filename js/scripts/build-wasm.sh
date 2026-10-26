#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p csrc wasm
cp ../src/*.c ../src/*.h csrc/
emcc csrc/gen.c csrc/gen_table.c csrc/gen_cloud.c csrc/gen_math.c -std=c11 -O2 -lm -o wasm/gen.js \
  -sMODULARIZE=1 -sSINGLE_FILE=1 -sSINGLE_FILE_BINARY_ENCODE=0 -sEXPORT_NAME=createGen \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=16777216 -sMAXIMUM_MEMORY=1073741824 \
  -sENVIRONMENT=web,node \
  -sEXPORTED_FUNCTIONS='["_wg_cluster_new","_wg_cluster_free","_wg_cluster_sample","_wg_contaminate","_wg_table_new","_wg_table_free","_wg_table_sample","_wg_table_data","_wg_table_mask","_wg_table_batch_free","_wg_defaults","_wg_new","_wg_new_extended","_wg_evaluate","_wg_free","_wg_sample","_wg_data_free","_wg_data","_wg_cols","_wg_classes","_wg_parameters","_wg_parameter_count","_wg_error","_malloc","_free"]' \
  -sEXPORTED_RUNTIME_METHODS='["HEAPF64","HEAPU8","UTF8ToString"]'
