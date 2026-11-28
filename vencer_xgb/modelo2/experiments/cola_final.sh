#!/bin/bash
# Cola final: CatBoost (reanuda por pliegue, 2 hilos desde rep 0 pliegue 1) -> KNN (reanuda) -> análisis HC
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M2_HILOS=2 python3 -W ignore experiments/d_benchmarks_hc.py catboost >> logs/cola_final.out 2>&1
echo "CATBOOST TERMINADO $(date)" >> logs/cola_final.out
M2_HILOS=1 python3 -W ignore experiments/d_benchmarks_hc.py knn >> logs/cola_final.out 2>&1
echo "KNN TERMINADO $(date)" >> logs/cola_final.out
python3 -W ignore experiments/d_analisis_hc.py >> logs/cola_final.out 2>&1
echo "ANALISIS HC TERMINADO $(date)" >> logs/cola_final.out
