#!/bin/bash
# Cola de benchmarks de Home Credit (secuencial, un hilo por proceso). CatBoost corre aparte (cola_D_catboost.sh).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 M2_HILOS=1
while pgrep -f "d_benchmarks_hc.py (lightgbm|logistica|arbol|naive_bayes)" > /dev/null; do sleep 20; done
for m in lightgbm logistica arbol naive_bayes random_forest svm knn; do
  python3 -W ignore experiments/d_benchmarks_hc.py $m >> logs/cola_D.out 2>&1
done
echo "COLA D TERMINADA $(date)" >> logs/cola_D.out
