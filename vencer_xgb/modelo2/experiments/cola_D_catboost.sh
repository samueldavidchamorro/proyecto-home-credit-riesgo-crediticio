#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 M2_HILOS=1
python3 -W ignore experiments/d_benchmarks_hc.py catboost >> logs/cola_D_catboost.out 2>&1
echo "CATBOOST TERMINADO $(date)" >> logs/cola_D_catboost.out
