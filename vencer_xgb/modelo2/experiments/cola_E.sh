#!/bin/bash
# Cola de la fase E (secuencial). Un hilo por proceso (OMP/BLAS y M2_HILOS) para no competir con la cola de Home Credit.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 M2_HILOS=1
for c in german_credit taiwan_default bank_marketing; do
  python3 -W ignore experiments/e_conjuntos.py $c >> logs/cola_E.out 2>&1
done
echo "COLA E TERMINADA $(date)" >> logs/cola_E.out
