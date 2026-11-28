# Inventario de lo que produjo ELAR-R y cómo se reutiliza para el modelo #2

Fecha: 2026-11-25. Fuentes leídas: `referencia_elar/src/` completo (los 20 módulos) y los cuadernos ejecutados de
`Entregable4/` (01, 02, 03, 06, 07 y 10).

**Advertencia de partida.** Los cuadernos de `Entregable4/` leen resultados de `resultados/`, `resultados_e4/`,
`experiments/` y `artifacts/`, y **ninguna de esas carpetas está en `XGBOOST_SUPERADO`**: tampoco los scripts
`experiments/e10_igualdad.py`, `e13_datasets_adicionales.py`, `e14_robustez.py` y `e15_estadistica_final.py`, que hicieron
los cálculos. Lo que sigue se reconstruye del código de `src/` y de las salidas impresas en los cuadernos. Los módulos
reutilizados se **copiaron** a `vencer_xgb/modelo2/comun_elar/` con un comentario de origen; nada se importa de
`referencia_elar/`.

## 1. Tabla de inventario

| Qué produjo ELAR-R (estudio, figura, tabla o prueba) | Archivo y función de ELAR-R | Cómo se reutiliza para el #2 |
|---|---|---|
| Benchmarks: 7 ganadores de familia del E3 (logística, SVM Nystroem RBF, random forest, árbol, KNN, Naive Bayes, XGBoost) + LightGBM + CatBoost (`theme._NOMBRES_RESPALDO`) | `src/modelos.py::construir` (logística `LogisticRegression` lbfgs/saga; SVM = `Nystroem(rbf, 500 comp.)` + `LinearSVC`; RF = `XGBRFClassifier` hist; árbol `DecisionTreeClassifier`; KNN = PCA + FAISS plano; NB `GaussianNB`; XGBoost `XGBClassifier`, 2000 rondas, parada a las 50 en un 10 % interno); LightGBM/CatBoost: valores de los autores (`lr 0,05`, `num_leaves 31`/`depth 6`), cap. 03 tabla 3.1 | Mismos 9 benchmarks y mismas definiciones en `modelo2/src/benchmarks.py`. KNN usa búsqueda exacta por fuerza bruta de scikit-learn (FAISS no está instalado; da los mismos vecinos que el índice plano). En HC no existen los hiperparámetros finales del E3 (`resultados/` falta): ver desviación D2 |
| Espacios de búsqueda TPE de los 7 modelos base | `src/espacios.py::ESPACIOS['clasificacion']` | Copiado a `comun_elar/espacios_elar.py`; se usa tal cual en los conjuntos adicionales. Para LightGBM y CatBoost ELAR-R no guardó su espacio en `src/`: se define uno en `benchmarks.py` alrededor de los valores de los autores |
| Presupuesto: HC = 0 evaluaciones para todos (configuraciones congeladas); conjuntos adicionales = TPE 20 evaluaciones y 3 pliegues internos para los 10 | Cap. 03 §3.4 y cap. 06 §6.2 | En los adicionales: 20 trials por modelo y por pliegue externo para todos (el #2 gasta los suyos en el meta-aprendiz; sus miembros 0). Validación interna 80/20 en vez de 3 pliegues (desviación D6) |
| Conjuntos adicionales: German credit (OpenML 31), Taiwan default (42477), Bank marketing (1461) (`theme.CONJUNTOS`) | Cap. 07 §7.1 (descarga OpenML) | Los mismos 3, mismos ARFF de OpenML (`datos/adicionales/`), cargados en `modelo2/src/conjuntos.py` |
| Particiones de los adicionales: 5 repeticiones de VC estratificada de 2 pliegues, semillas 0–4 (10 mediciones externas) | Cap. 07 §7.1 (el script `e13` no está) | `conjuntos.particiones_externas`: `StratifiedKFold(2, shuffle=True, random_state=s)`, s = 0..4. Es la reconstrucción más directa de lo descrito; no se pudo verificar fila a fila (D3) |
| Preprocesamiento: mediana + estandarización; 'Desconocido' + one-hot (< 20 casos → infrequent) + estandarización, ajustado dentro de cada pliegue | `src/preprocesamiento.py::construir_preprocesador` | Copiado a `comun_elar/preprocesamiento_elar.py`; el mismo para el #2 y los 9 benchmarks |
| Prueba por conjunto: t de Nadeau–Bengio y Wilcoxon sobre las 10 mediciones, Holm dentro del conjunto, δ de Cliff, DeLong por repetición, IC BCa (rep. 0) | Cap. 07 §7.2; `src/estadistica.py::delong`, `bootstrap_bca`, `delta_cliff`, `ajustar_p` | `comun_elar/estadistica_elar.py` (copia) + `modelo2/src/pruebas_m2.py` |
| Criterio de consistencia H2 (6.4.4): mejor en ≥ 2 de 3 y no significativamente peor en ninguno (rechaza si NB **o** Wilcoxon con Holm rechaza) | Cap. 07 §7.2 | Mismo criterio y misma regla de rechazo |
| Prueba entre conjuntos: Friedman (N = 4 conjuntos, k = 10 modelos) + Iman–Davenport + comparaciones con Holm (z de rangos) + prueba bayesiana + CD de Nemenyi | Cap. 07 §7.3; `src/estadistica.py::friedman`, `diferencia_critica`, `diagrama_cd` | Igual, con el #2 en lugar de ELAR-R. La prueba bayesiana se omite (el código no está en `src/`) |
| HC: Friedman con 50 sub-bloques, DeLong OOF y prueba, Nadeau–Bengio (J = 5), Wilcoxon sobre 50 sub-bloques, BCa estratificado 2000 réplicas, δ de Cliff sobre 50 bloques, McNemar con umbral de coste, Holm por comparación y sobre 36 | Cap. 06 §6.3–6.4; `estadistica.py`, `metricas.umbral_coste` | Mismas pruebas sobre las particiones 5×2 + prueba de `PROTOCOLO.md` (las del E2/E4 no existen, D1); 50 sub-bloques = 5 sub-bloques estratificados por cada uno de los 10 pliegues |
| Diagrama de diferencia crítica | `estadistica.py::diagrama_cd` (matplotlib) | Reutilizado tal cual (copia) |
| 10 semillas (estabilidad) | `finales.py::sensibilidad_semillas` (en E4: `e14`, 10 semillas, pliegue externo 0, submuestra de 60 000 filas) | HC: el meta-aprendiz del #2 es determinista; la varianza por semilla viene de los miembros. Se hace con el **pipeline completo** (miembros + meta) en Taiwan default con 10 semillas (D7); en HC, 10 remuestreos del cross-fitting del meta |
| Robustez: etiquetas invertidas (5 %, 10 %) y ruido gaussiano σ ∈ {0,1; 0,3; 0,5} en entradas escaladas; desbalance (prevalencia/2 y /4) | Cap. 07 §7.5 y §7.7 (`e14`) | Mismos niveles, pipeline completo en Taiwan (D7) |
| Tamaño de muestra y escalabilidad (curva de aprendizaje y tiempos; fracción de variables) | Cap. 07 §7.6; `src/complejidad.py::medir`, `exponente_empirico` | `complejidad_elar.py` (copia) para medir el IRLS en HC (n = 10–100 %, M = 6, 12, 24) y curva de aprendizaje en Taiwan |
| Sensibilidad a 2 hiperparámetros (5 valores cada uno) | Cap. 07 §7.4 | Superficie λ_w × λ_Γ del #2 en HC (meta-aprendiz, barato), con la región donde conserva la ventaja |
| Cambio de distribución: validación externa → prueba; AUC por tipo de contrato | Cap. 07 §7.8 | OOF (5×2) → prueba del 20 % en HC; por tipo de contrato |
| Calibración: Brier, ECE (15 bins), curva de confiabilidad, Platt e isotónica ajustadas con las predicciones fuera de muestra | `src/metricas.py::ece`, `ece_cuantiles`, `curva_confiabilidad`, `resumen_calibracion`, `recalibrar` | `comun_elar/metricas_elar.py` (copia), sobre la prueba de HC |
| Predicción conforme Mondrian por clase al 90 %, calibrada con OOF: cobertura, cobertura por clase, tamaño medio, dobles, vacíos | Cap. 07 §7.10 (`e14`; no está en `src/`) | Reimplementado en `modelo2/src/conforme.py` con la misma definición |
| Errores por subgrupo (`theme.GRUPOS`: tipo de contrato, tipo de ingreso, edad, falta EXT_SOURCE_1, falta EXT_SOURCE_3), DeLong con Holm por subgrupo | Cap. 07 §7.11 | Mismos 5 ejes sobre la prueba de HC (variables leídas de `application_train.parquet`) |
| Ablaciones de ELAR-R (sin vista, meta símplex vs. libre, λ) | `original_model.py::logit_variante` | Ablaciones A0–A4 del #2 (promedio simple, pesos por AUC global, stacking lineal, #2 sin cᵀu, #2 completo) con las mismas pruebas |
| Clase sklearn con cross-fitting interno (J = 3 por defecto) y promedio de los J modelos para predecir | `original_model.py::EnsambleLogitAditivoMM.fit` (`n_pliegues=3`) | `StackingDesacuerdo(estimadores, n_pliegues=3)`, mismo esquema |
| Pruebas unitarias y CI | `tests/` (no está en la carpeta) | `modelo2/tests/test_original_model.py` + `.github/workflows/pytest.yml` |
| SHAP global y local comparado con el mejor benchmark | Cap. 07/08 (`plots.shap_global`, `cascada_shap`) | Atribución exacta por miembro (el #2 es lineal en los márgenes) en HC; SHAP por variables (#2 contra el mejor benchmark) en Taiwan |
| Reporte de cómputo (horas por modelo y conjunto) | Cap. 07 §7.12 | Tiempos de ajuste e inferencia de cada modelo y conjunto en las tablas de resultados |

## 2. Benchmarks exactos de ELAR-R

`theme._NOMBRES_RESPALDO` lista 10 claves: `xgboost`, `catboost`, `elar`, `lightgbm`, `logistica`, `svm`,
`random_forest`, `arbol`, `knn`, `naive_bayes`. Quitando ELAR-R quedan **9 benchmarks**. Cómo se entrenó cada uno:

- **Home Credit (cap. 03 §3.6 y cap. 06 §6.2):** 528 entradas, los 5 pliegues externos del E3, prueba de 61 503 filas, presupuesto 0.
  - Los 7 ganadores de familia, con los hiperparámetros finales del E3 y su mejor balanceo: XGBoost sin balanceo y genética; SVM y logística con `class_weight`; RF con `class_weight` y búsqueda aleatoria; árbol, KNN y NB sin balanceo.
  - LightGBM y CatBoost, con los valores de sus autores y hasta 2000 rondas con parada a las 50 en un 10 % interno.
- **Conjuntos adicionales (cap. 07 §7.1):** los 10 modelos con TPE de 20 evaluaciones y 3 pliegues internos, y el mismo preprocesamiento dentro del pliegue.

## 3. Particiones del Entregable 2/4 (paso 0.4)

- **Buscadas:** `resultados/` (incluido `tabla_maestra.csv` y `estudios/estadistica/bloques_clasificacion_auc_112.csv`), `resultados_e4/` (`e10_igualdad/`, `f6_robustez/`, `f7_estadistica/`), `experiments/` y `cache/` de ELAR-R.
- **Resultado:** **no existen** en `XGBOOST_SUPERADO`. `CONTEXTO_PARA_SIGUIENTE_SESION.md` ya lo había constatado.
- Lo único que se sabe de ellas viene de los cuadernos:
  - 5 pliegues externos y 3 internos sobre 246 008 filas de desarrollo;
  - prueba de 61 503 filas;
  - semilla 42.
- Además, la matriz de ELAR-R (528 entradas) no es la de `vencer_xgb` (787 variables, 246 005 + 61 502 filas). Aunque los pliegues existieran, no serían aplicables a los márgenes del #2.
- **Desviación D1:** se usa la validación de `vencer_xgb/PROTOCOLO.md`.
  - Ruta: `vencer_xgb/cache/particiones.npz`, con las claves `tr` (246 005), `te` (61 502), `d_tr`, `d_va`, `j_tr` y `j_va`. Son índices `int64` sobre las 307 507 filas de `cache/y.npy`.
  - Pliegues: `StratifiedKFold(5, shuffle=True, random_state=rep)` para rep ∈ {0, 1}, es decir 5×2.
