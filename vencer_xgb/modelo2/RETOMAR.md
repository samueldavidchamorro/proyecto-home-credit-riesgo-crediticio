# Cómo retomar la sesión del modelo #2 si se corta

Todas las corridas guardan su avance por unidad y son reanudables. Desde `vencer_xgb/modelo2/`:

1. Si no hay procesos vivos (`ps aux | grep -E "d_benchmarks|e_conjuntos|f_robustez"`), relanzar:
   - `nohup experiments/cola_E.sh &`: salta lo terminado y sigue con Bank marketing.
   - `nohup experiments/cola_D.sh &`: logística, árbol, NB, RF, SVM y KNN de HC.
   - `nohup experiments/cola_D_catboost.sh &`: el ajuste de 20 trials **no** es reanudable a medias, así que reinicia el TPE si se cortó. Los pliegues sí son reanudables.
   - `PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 nohup python3 -W ignore experiments/f_robustez.py taiwan &`: salta las corridas guardadas en `taiwan_robustez.csv`.
2. Cuando todo termine:
   - correr `experiments/d_analisis_hc.py`, luego `experiments/e_analisis.py`, luego `experiments/f_robustez.py hc`, que se vuelve a correr si cambió el mejor benchmark de HC;
   - después, `book/construir_book.py`;
   - por último, escribir `RESUMEN.md` y copiar al PC con `experiments/preparar_entrega.py <salida>` y la herramienta de copia.
3. En el PC del equipo falta hacer a mano el commit y el tag del protocolo, y copiar `ci/pytest.yml` a `.github/workflows/`. Ver `RESUMEN.md` §6.

**2026-11-26 12:00: tarea cerrada.** Solo SVM de HC queda sin ejecutar, por decisión del equipo (D21).
