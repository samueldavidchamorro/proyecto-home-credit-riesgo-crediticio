#!/bin/bash
# Random forest de HC (reutiliza ajuste_random_forest.json; reanuda por pliegue) -> análisis HC
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M2_HILOS=2 python3 -W ignore experiments/d_benchmarks_hc.py random_forest >> logs/cola_rf.out 2>&1
echo "RF TERMINADO $(date)" >> logs/cola_rf.out
