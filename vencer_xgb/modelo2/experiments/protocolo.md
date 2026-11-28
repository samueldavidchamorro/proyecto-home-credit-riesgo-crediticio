# Protocolo preregistrado del modelo original #2 (StackingDesacuerdo)

- **Fecha y hora de fijación:** 2026-11-25 20:20 (UTC−5, Bogotá), antes de correr cualquier experimento definitivo de este protocolo.
- **Tag de Git previsto:** `protocolo-modelo2-2026-11-25`.
- **Regla de cambios:** este archivo no se edita después del tag. Toda desviación se anota en `vencer_xgb/modelo2/DESVIACIONES.md` con fecha, motivo y efecto. Cualquier análisis decidido después del tag se reporta como **exploratorio**.

**Qué se sabía al fijarlo**, y por eso H1 no es una predicción a ciegas:
- En Home Credit, el #2 ya había superado a XGBoost-20 y a XGBoost-500/620 (`INFORME_SIGNIFICANCIA_XGB.md` e `INFORME_XGB500.md`).
- También se sabía que empata con el stacking lineal: ΔAUC de prueba = +0,00003.
- Lo que no se ha visto antes de este protocolo:
  - ningún resultado del #2 ni de los benchmarks en los conjuntos adicionales;
  - LightGBM, CatBoost y los 6 modelos base restantes en Home Credit;
  - ninguna de las ablaciones A0, A1 y A3.

Se corrió un único piloto de tiempos: los 24 miembros en el pliegue 0 de German y de Taiwan, para dimensionar el cómputo. Su AUC no se usa para ninguna decisión.

## 1. Modelo evaluado

El #2 es `StackingDesacuerdo` (`vencer_xgb/modelo2/src/original_model.py`). Es la misma regla que la clase `Desacuerdo` de `derivados_bstacking/modelos_meta.py`.

**Formulación:**
- logit(x) = b + Σ_k (w_k + Γ_kᵀ u(x)) z_k(x) + cᵀ u(x).
- z_k(x) son los márgenes estandarizados de los M = 24 miembros.
- u(x) = (desviación estándar, |media|, IQR) de los M márgenes, estandarizado con la media y la desviación del entrenamiento.
- **Pérdida:** log-loss + ½ λ_w ‖w‖² + ½ λ_Γ ‖Γ‖² + ½·10⁻⁶ ‖c‖² + ½·10⁻⁸ b².
- **Optimizador:** Newton/IRLS con búsqueda lineal. Para cuando el cambio relativo de la pérdida es < 10⁻⁷, o a las 100 iteraciones.

**Hiperparámetros del #2:**
- (λ_w, λ_Γ), con λ_w ∈ [0,01; 100] log y λ_Γ ∈ [0,1; 10⁴] log, el espacio de `correr.py`.
- Se ajustan con Optuna TPE: 20 trials, semilla 0, validación interna 80/20 estratificada (semilla 0) dentro del entrenamiento de cada pliegue externo.
- Objetivo: AUC.

## 2. Hipótesis

### Confirmatorias

**H1 (R3 en Home Credit).** El #2 tiene mayor AUC que el mejor benchmark de Home Credit.
- **Mejor benchmark:** el de mayor AUC media en los 10 pliegues externos. Los candidatos son:
  - XGBoost-20 y XGBoost-500 (que es la configuración de 620 trials);
  - LightGBM y CatBoost;
  - regresión logística, SVM (Nystroem RBF), random forest, árbol de decisión, KNN y Naive Bayes.
- **Se acepta si se cumplen las cuatro condiciones de la sección 6.4 de la guía:**
  1. La AUC media del #2 es mayor que la del mejor benchmark y que la de cada uno de los 7 modelos base.
  2. Al menos **3** de estas 4 pruebas pareadas contra el mejor benchmark dan p de Holm < 0,05 a favor del #2: Wilcoxon (10 pliegues), Nadeau–Bengio (10 pliegues), DeLong en la prueba del 20 % y DeLong OOF de la repetición 0.
     - Holm se aplica sobre la familia completa: el #2 frente a cada benchmark × 4 pruebas.
     - Además, Friedman con Iman–Davenport sobre los 50 sub-bloques debe rechazar H0. En Nemenyi, la diferencia de rango entre el #2 y el mejor benchmark debe superar la CD. Esto es la prueba global del Cuadro 3.
  3. |δ de Cliff| ≥ 0,147 sobre los 10 pliegues, o |d de Cohen pareado| ≥ 0,2, a favor del #2.
  4. Se cumple H2.

**H2 (consistencia, 6.4.4).** En los 3 conjuntos adicionales:
- el #2 tiene la mejor AUC media que el mejor benchmark de ese conjunto en al menos 2 de los 3;
- no es significativamente peor que ese mejor benchmark en ninguno.
- «Significativamente peor» es la regla de ELAR-R: Nadeau–Bengio **o** Wilcoxon sobre las 10 mediciones, con Holm dentro del conjunto, rechaza a favor del benchmark.

**H3 (aporte de la regla nueva).** Ablación contra las reglas estándar del Cuadro 1:
- **A4 (el #2 completo)** frente a:
  - **A0:** promedio simple de los 24 márgenes estandarizados;
  - **A1:** pesos por error global, w_k ∝ AUC OOF_k − 0,5 sobre los márgenes estandarizados;
  - **A2:** stacking lineal (Γ = 0, c = 0, λ_w ajustado con 20 trials).
- Se evalúa en Home Credit y en cada conjunto adicional, con las mismas pruebas que H1 y H2:
  - **Home Credit:** Wilcoxon, Nadeau–Bengio, DeLong prueba y DeLong OOF.
  - **Adicionales:** Wilcoxon y Nadeau–Bengio sobre 10 mediciones, más DeLong por repetición.
- Holm sobre las 3 comparaciones × pruebas de cada conjunto.
- El aporte de Γ (A4 frente a A2) se declara demostrado en un conjunto si al menos 2 pruebas dan p de Holm < 0,05 a favor de A4.

### Exploratorias

- **A3:** el #2 sin cᵀu(x).
- **Robustez y calidad probabilística** (sección 6.6, Cuadro 4):
  - 10 semillas;
  - ruido en etiquetas (5 % y 10 % invertidas) y en entradas (σ = 0,1; 0,3; 0,5);
  - desbalance (prevalencia/2 y /4);
  - curva de aprendizaje (10, 25, 50 y 100 %) con tiempos;
  - superficie λ_w × λ_Γ;
  - cambio de distribución (OOF → prueba; por tipo de contrato);
  - calibración (Brier, ECE de 15 bins, log-loss, curva de confiabilidad; isotónica ajustada con OOF);
  - predicción conforme Mondrian al 90 %;
  - errores por subgrupo (`theme.GRUPOS`);
  - interpretabilidad: atribución por miembro, w(x) por nivel de desacuerdo y SHAP.
- La comparación entre conjuntos (Friedman + Iman–Davenport, comparaciones con Holm, N = 4 conjuntos) se reporta como en ELAR-R. Con N = 4 su potencia es baja y no sustenta R3 por sí sola.
- La complejidad medida (n = 10–100 %, M = 6, 12, 24).

## 3. Métricas

- **Principal:** AUC-ROC.
- **Secundarias:**
  - Brier;
  - ECE con 15 bins de igual ancho, la definición de `metricas.ece` de ELAR-R;
  - log-loss;
  - impagos detectados en el 10 % de mayor riesgo: recall@10 %, definida como la fracción de positivos dentro del decil superior del puntaje.
- Las probabilidades del #2 son σ(logit). Las de los benchmarks son `predict_proba` (o σ del margen en XGBoost y en los miembros).

## 4. Datos, particiones, repeticiones y semillas

### Home Credit

- Matriz única de `vencer_xgb/features.py`: 307 507 × 787.
- **Partición externa:** 80 % entrenamiento / 20 % prueba, estratificada, semilla 2026 (`cache/particiones.npz`).
- **Validación:** VC estratificada de 5 pliegues × 2 repeticiones (semillas 0 y 1) sobre el 80 %, es decir 10 pliegues externos. La prueba del 20 % se usa una sola vez.
- **Márgenes de los 24 miembros:** los `pred_*.npz` ya calculados con ese protocolo.
- **Meta-aprendiz:** en el pliegue k se ajusta con las filas OOF fuera de k (el arnés de `bstacking`). El de prueba se ajusta con todo el OOF de la repetición 0.
- **50 sub-bloques para Friedman y Nemenyi:** 5 sub-bloques estratificados por pliegue (`StratifiedKFold(5, shuffle=True, random_state=100+pliegue)` sobre las filas de validación del pliegue).
- **Desviación declarada D1:** las particiones del Entregable 2/4 de ELAR-R no existen en la carpeta, y su matriz (528 entradas) es otra.

### Conjuntos adicionales

Son los mismos 3 de ELAR-R, en OpenML, elegidos por ELAR-R antes de conocer el desempeño del #2:

| Conjunto | OpenML | Filas | Positivos | Criterio |
|---|---|---|---|---|
| German credit | 31 | 1 000 | 30 % | Pequeño y muy categórico |
| Taiwan default | 42477 | 30 000 | 22 % | Historial de pagos |
| Bank marketing | 1461 | 45 211 | 11,7 % | Grande y desbalanceado |

- **Particiones externas:** 5 repeticiones de VC estratificada de 2 pliegues, `StratifiedKFold(2, shuffle=True, random_state=s)` con s = 0, …, 4. Son 10 mediciones por modelo, como ELAR-R.
- **Preprocesamiento:** el de ELAR-R (`comun_elar/preprocesamiento_elar.py`), ajustado dentro de cada pliegue y el mismo para todos los modelos.
- **Validación interna** para todo ajuste de hiperparámetros: 80/20 estratificada, semilla 0, dentro del entrenamiento del pliegue externo.
- **Cross-fitting del #2:** J = 3 pliegues (`StratifiedKFold(3, shuffle=True, random_state=1000+índice externo)`). Las predicciones del pliegue externo de validación son el promedio de los J modelos de cada miembro, como ELAR-R.
- **Miembros:** los 24 de `superlearner_bstacking.json` (20 familias).
  - Usan los hiperparámetros elegidos en Home Credit (`compuerta_*.json`) con una regla uniforme de cómputo: tasa × 5 (tope 0,5) y rondas fijas n_r ÷ 5.
  - DES limita k_vec al tamaño disponible.
  - Las rondas se eligen por parada temprana (paciencia 100) en un 20 % interno del entrenamiento del miembro.
  - No hay búsqueda de hiperparámetros de los miembros en los conjuntos nuevos (0 trials).
- **Semillas de robustez:** 0, …, 9.

## 5. Pruebas, corrección y nivel

- **α = 0,05**, bilateral. Corrección de **Holm**.
- Se reportan siempre el p crudo, el p ajustado y el número de comparaciones.

**Home Credit** (las funciones de `vencer_xgb/pruebas.py` y de `comun_elar/estadistica_elar.py`):
- DeLong (Sun y Xu) OOF de la repetición 0 y en la prueba;
- t corregida de Nadeau–Bengio sobre los 10 pliegues, con ratio n_val/n_ent = 1/4;
- Wilcoxon de rangos con signo sobre los 10 pliegues;
- Friedman + Iman–Davenport + Nemenyi sobre los 50 sub-bloques, con diagrama CD;
- IC BCa (2000 réplicas) de ΔAUC en la prueba;
- δ de Cliff y d de Cohen pareado.

**Conjuntos adicionales:**
- Nadeau–Bengio sobre las 10 mediciones (ratio = 1, por los 2 pliegues);
- Wilcoxon sobre las 10 mediciones;
- DeLong por repetición, sobre la unión de los 2 pliegues de validación;
- δ de Cliff;
- IC BCa de ΔAUC en la repetición 0.

**Entre conjuntos:** Friedman + Iman–Davenport sobre N = 4 conjuntos (los 3 adicionales y Home Credit), y comparaciones del #2 contra cada modelo con el z de rangos y Holm.

## 6. Presupuesto de ajuste (sección 6.2)

| Contexto | #2 | Benchmarks |
|---|---|---|
| Home Credit | 620 trials, ya consumidos: 20 familias × 20 trials de compuerta + 220 del meta-aprendiz (11 búsquedas × 20) | XGBoost: 20 y 620. LightGBM, CatBoost y los otros 6 modelos base: 20 trials TPE (semilla 0) en la partición de diseño (64k/16k, semilla 11), el mismo procedimiento con que se ajustó XGBoost-20, y después el protocolo 5×2 + prueba (rondas = mejor iteración × 1,2 para los de boosting) |
| Conjuntos adicionales | 20 trials por pliegue externo (meta-aprendiz) + 0 de los miembros | 20 trials TPE por pliegue externo para cada uno de los 9 benchmarks; los de boosting usan además parada temprana en un 10 % interno |

- **Desigualdad declarada en Home Credit:** LightGBM, CatBoost y los modelos base reciben 20 trials frente a 620 del #2. Es una ventaja para el #2 y se reporta como limitación.
- La única referencia con presupuesto equivalente en Home Credit es XGBoost-620.
- Los espacios de búsqueda de los modelos base son los de ELAR-R (`comun_elar/espacios_elar.py`). Los de LightGBM y CatBoost se definen en `src/benchmarks.py` alrededor de los valores de sus autores.

## 7. Reglas de honestidad

- No se cambian semillas, particiones, conjuntos, métricas ni pruebas después de ver resultados.
- Se reportan todos los modelos y todas las ablaciones.
- Si el #2 no supera, el resultado se reporta como negativo y el tope esperado es 4,0.
