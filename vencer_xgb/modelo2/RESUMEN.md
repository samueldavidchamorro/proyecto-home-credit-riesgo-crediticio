# Resumen: modelo original #2 (StackingDesacuerdo) al nivel de evidencia de ELAR-R

**Fecha:** 2026-11-26, 12:00 (Bogotá).
**Protocolo:** `experiments/protocolo.md`, fijado el 25-11 a las 20:20.
**Desviaciones:** `DESVIACIONES.md`. Las más importantes:
- **D0:** sin shell ni GPU en el PC; todo corrió en CPU en la nube.
- **D1:** no existen las particiones del E2/E4.
- **D7:** la robustez con reentrenamiento se hizo en Taiwan.

**Pendientes al cierre (§5):** solo SVM en Home Credit, que el equipo decidió no ejecutar por costo de cómputo (D21). CatBoost, KNN y random forest terminaron el 26-11 a las 07:12, 07:25 y 11:15.

## 1. Tabla de cumplimiento (filas del Cuadro 7 que dependen del modelo original)

| Componente (peso) | Criterio | Estado | Evidencia |
|---|---|---|---|
| Revisión y diseño (8 %) | Matriz de novedad (Scopus, WoS, arXiv; 6 cadenas en arXiv) | **Parcial** | `NOVEDAD.md` §1. Los totales de arXiv faltan: la API rechazó la consulta automática (D12) |
| | Snowballing y tabla de diferenciación (11 métodos) | Hecha | `NOVEDAD.md` §2–3. «Ding et al. 2025» no se pudo verificar (D11) |
| | Declaración de novedad, limitación identificada y evidencia | Hecha | `NOVEDAD.md` §4–5 y `TEORIA.md` §5 |
| | Formulación, sustento teórico (convexidad estricta, unicidad, convergencia, caso límite) y pseudocódigo | Hecha | `TEORIA.md` §1–3 |
| Implementación (9 %) | Clase sklearn propia (NumPy, CuPy opcional), validación de entradas, cross-fitting J = 3, modo `margenes` | Hecha | `src/original_model.py` |
| | Complejidad O(n p² + p³) y medida (exponente en n = 1,05) | Hecha | `TEORIA.md` §4, `figuras/b_complejidad.png` |
| | pytest: 10 pruebas pasan | **Parcial** | `logs/pytest_salida.txt`. Falta correr en el PC la de NumPy = CuPy y copiar `ci/pytest.yml` a `.github/workflows/` (D0c) |
| | Ablación A0–A4 con las mismas pruebas | Hecha | HC: `resultados/hc/tabla_ablacion_hc.csv`; adicionales: `resultados/conjuntos/analisis_conjuntos.json` |
| Evaluación ampliada y robustez (10 %) | Protocolo preregistrado | **Parcial** | El archivo se escribió en el PC antes de los experimentos. Falta el commit con *tag* (D0b; comandos en §6) |
| | Equidad del presupuesto | **Parcial** | Adicionales: 20 trials para el #2 y 20 para cada benchmark. En HC, LightGBM, CatBoost y los modelos base reciben 20 frente a 620 del #2 (D10); XGBoost tiene 20 y 620 |
| | 3 conjuntos adicionales, Friedman entre conjuntos | Hecha | `book/07_evaluacion_ampliada.ipynb` §7.1–7.4 |
| | Semillas, ruido, desbalance, tamaño de muestra (Taiwan, pipeline completo) | Hecha | `resultados/robustez/taiwan_robustez.csv`, `figuras/f_taiwan_robustez.png` |
| | Sensibilidad λ_w × λ_Γ, cambio de distribución, calibración, predicción conforme, subgrupos, SHAP | Hecha | `resultados/robustez/hc_robustez.json`, `taiwan_shap.json` |
| Pruebas de hipótesis (15 %) | ≥ 3 pruebas, supuestos, Holm, IC BCa, tamaños del efecto, prueba global con diagrama CD | Hecha | `resultados/hc/tabla_pruebas_hc.csv`, `friedman_hc.json`, `figuras/hc_diagrama_cd.png` |
| Jupyter Book (15 %; capítulos del #2) | 04, 05, 06, 07 y 09 ejecutados | Hecha | `book/*.ipynb` (se regeneran con `book/construir_book.py`) |
| | Model card y declaración de IA | Hecha | `MODEL_CARD.md`, `book/09_conclusiones.ipynb` |

## 2. Veredicto de R3

### Home Credit

El mejor benchmark disponible es XGBoost-20: AUC media 0,79004 y AUC de prueba 0,79296. El #2 obtiene AUC media 0,79159 ± 0,00442 y AUC de prueba 0,79459.

| Prueba (#2 − XGBoost-20) | Estadístico | p crudo | p de Holm (familia de 36) |
|---|---|---|---|
| DeLong OOF, rep. 0 | z = 5,87 | 4,3·10⁻⁹ | 6,4·10⁻⁸ |
| DeLong prueba | z = 4,23 | 2,4·10⁻⁵ | 3,1·10⁻⁴ |
| Nadeau–Bengio | t = 3,47 | 0,0070 | 0,020 |
| Wilcoxon | W = 0 | 0,0020 | 0,020 |

- **Tamaño del efecto:** gana en 10 de 10 pliegues; δ de Cliff = +0,30 y d de Cohen = 2,05.
- **IC BCa de ΔAUC de prueba:** [+0,00089; +0,00239].
- **Otros benchmarks (Δ de AUC de prueba):** gana con las 4 pruebas a XGBoost-500/620 (+0,0033), CatBoost (+0,0043; media 0,78819, prueba 0,79028, δ de Cliff = +0,50), LightGBM (+0,0058), regresión logística (+0,019), random forest (+0,033; media 0,76218, prueba 0,76175, δ de Cliff = +1,00), árbol (+0,059), KNN (+0,070; media 0,72286) y Naive Bayes (+0,20).
- **Prueba global (10 modelos, 50 sub-bloques):** Friedman e Iman–Davenport rechazan (χ² = 434,1; p = 7·10⁻⁸⁸; F = 1334, p < 10⁻³⁰⁰), y el #2 tiene el mejor rango medio (1,26; XGBoost-20 2,10; CatBoost 3,50).
- **Nemenyi, con 10 modelos:** CD = 1,92, y la diferencia de rango con XGBoost-20 es 0,84 < CD, es decir, **no significativa**.
- **Según la regla preregistrada, la condición 2 de H1 NO se cumple.** El protocolo exigía, además de ≥ 3 pruebas pareadas, que Nemenyi separara al #2 del mejor benchmark. Las 4 pruebas pareadas sí rechazan.
- La guía (6.4 y Cuadro 3) pide «al menos tres pruebas… al menos una global»: con ese mínimo el resultado sí calificaría. No se cambia la regla a posteriori.
- **SVM no se ejecutó (D21).** Su comparación con el #2 se apoya solo en transitividad: en HC, SVM quedó por debajo de XGBoost en el E3 (0,014–0,022) y en el ajuste de diseño (0,760 frente a 0,7795). Con 11 modelos la CD sería ≈ 2,1, así que no cambiaría el resultado de Nemenyi.

### Conjuntos adicionales (H2, criterio 6.4.4)

| Conjunto | #2 (AUC media ± de) | Mejor benchmark | Δ | NB (Holm) | Wilcoxon (Holm) | δ Cliff | IC BCa rep. 0 | ¿#2 mejor? | ¿Significativamente peor? |
|---|---|---|---|---|---|---|---|---|---|
| German credit | 0,7819 ± 0,0236 | SVM, 0,7862 | −0,0043 | 1,000 | 1,000 | −0,18 | [−0,015; +0,013] | No | No |
| Taiwan default | 0,7844 ± 0,0037 | Random forest, 0,7829 | +0,0015 | 0,662 | **0,029** | +0,32 | [+0,0005; +0,0034] | Sí | No |
| Bank marketing | 0,9350 ± 0,0019 | CatBoost, 0,9343 | +0,0007 | 1,000 | 0,480 | +0,24 | [+0,0004; +0,0021] | Sí | No |

- **H2 SE CUMPLE:** el #2 es mejor en 2 de 3 conjuntos y no es significativamente peor en ninguno. ELAR-R no lo cumplió: fue peor que CatBoost en Bank.
- **Entre conjuntos** (N = 3; HC entrará cuando estén sus 9 benchmarks):
  - Friedman: χ² = 17,7, p = 0,039; Iman–Davenport: F = 3,80, p = 0,0077.
  - El #2 tiene el mejor rango medio (1,33).
  - Con N = 3, la CD es 7,8 y las comparaciones con Holm solo lo separan del árbol (p = 0,037) y de Naive Bayes (p = 0,011).

### Conclusión sobre R3

El #2 supera en Home Credit a todos los benchmarks evaluados con 4 de 4 pruebas pareadas significativas tras Holm, y cumple la consistencia en los adicionales. **Pero no cumple el criterio preregistrado completo**, porque Nemenyi no lo separa de XGBoost-20. Además, SVM no se evaluó en HC.

**Lectura conservadora: R3 no queda demostrado según el protocolo propio.**

## 3. Ablación de Γ (A4, el #2 completo, frente a A2, el stacking lineal)

| Conjunto | Δ AUC media | Gana en | Pruebas (p de Holm) | ¿Aporte demostrado? |
|---|---|---|---|---|
| Home Credit | +0,00005 | 5 de 10 | todas p = 1,0 | **No** |
| German credit | −0,0014 | 4 de 10 | todas p = 1,0 | **No** |
| Taiwan default | +0,00003 | 7 de 10 | NB 1,0; Wilcoxon 1,0; DeLong 0,94 | **No** |
| Bank marketing | **+0,0012** | **10 de 10** | NB 0,0078; Wilcoxon 0,0078; DeLong < 10⁻⁴; IC BCa [+0,0009; +0,0017] | **Sí** |

- **Frente a las reglas estándar sin ajuste** (A0 promedio simple, A1 pesos por AUC global), el #2 gana con significancia en HC (Δ = +0,0024, las 4 pruebas p < 0,02) y en Bank (Δ = +0,005).
- En Taiwan gana a A0 y A1 solo con DeLong.
- **Lectura:** el desacuerdo aporta en 1 de 4 conjuntos, Bank marketing, donde la biblioteca discrepa más (AUC entre 0,93 y 0,94, con 11,7 % de positivos). En los demás, Optuna lleva λ_Γ a valores grandes (‖Γ‖ = 0,038 frente a ‖w‖ = 1,04 en HC), y el modelo se reduce al stacking lineal.

## 4. Tope esperado según el Cuadro 6

| Condición | Evaluación |
|---|---|
| R2 (implementación propia) | Se cumple |
| R1 (novedad) | Defendible pero con riesgo: el #2 es una instancia de FWLS con meta-rasgos endógenos (`NOVEDAD.md` §5) |
| R3 (superioridad) | No se cumple por el criterio preregistrado (Nemenyi) |

**Tope esperado: 4,0.**
- **Se podría defender 5,0 solo si:**
  - el evaluador acepta el mínimo de la guía (≥ 3 pruebas con Holm + una prueba global que rechaza, Friedman aquí);
  - acepta la novedad frente a FWLS;
  - acepta la comparación con SVM por transitividad (RF, que en el E3 estaba a la par de SVM, quedó 0,029 por debajo del #2 con las 4 pruebas).
- **Riesgos:** Γ no aporta en HC; y los modelos base y LightGBM tuvieron menos presupuesto en HC (D10).
- **A favor, frente a ELAR-R:** cumple H2 y supera a XGBoost.

## 5. Qué quedó pendiente y por qué

| Pendiente | Motivo | Cómo terminarlo |
|---|---|---|
| SVM en HC (D21) | Con LinearSVC (un hilo; la GPU no ayuda) tomaría de 1 a 2 días de CPU. El equipo decidió documentarlo | Opcional, en el PC: `python -W ignore vencer_xgb/modelo2/experiments/d_benchmarks_hc.py svm` (reanudable). Después `d_analisis_hc.py`, `e_analisis.py` (con los 9 benchmarks de HC, HC entra en la prueba entre conjuntos) y `book/construir_book.py` |
| Commit y tag del protocolo | Sin shell en el PC | §6 |
| Prueba NumPy = CuPy y CI | Sin GPU; `.github/` protegida | §6 |
| Totales de arXiv | `robots.txt` | Repetir las 6 cadenas de `NOVEDAD.md` en arxiv.org a mano |
| Robustez con reentrenamiento en HC | Exige GPU | Opcional: correr `f_robustez.py taiwan` adaptado a HC en el PC |

## 6. Comandos para el equipo (en `XGBOOST_SUPERADO\ENTREGABLE_FINAL_ML`, Git Bash)

```bash
# 1) commit y tag del protocolo (sin push y sin autoría de IA)
git add vencer_xgb/modelo2/experiments/protocolo.md
git commit -m "Protocolo preregistrado del modelo original #2 (fijado 2026-11-25 20:20)"
git tag protocolo-modelo2-2026-11-25
sha256sum vencer_xgb/modelo2/experiments/protocolo.md   # debe coincidir con resultados/protocolo_sha256.txt
# 2) CI
mkdir -p .github/workflows && cp vencer_xgb/modelo2/ci/pytest.yml .github/workflows/pytest.yml
# 3) pruebas con GPU (incluida NumPy = CuPy)
PYTHONIOENCODING=utf-8 python -m pytest vencer_xgb/modelo2/tests -v
# 4) resultados crudos de los adicionales (para reanalizar)
cd vencer_xgb/modelo2/resultados/conjuntos && for z in *_crudos*.zip; do unzip -o "$z"; done
```

**sha256 de los datos adicionales** (`datos/adicionales/`):

| Archivo | sha256 |
|---|---|
| bank-marketing.arff.gz | 9337b4ba9cfdb99707a95f2af8508c102add2a12bde0b70f76187252d6091d2d |
| credit-g.arff.gz | a42c7d580d3415586b230a4315c118c93d787aaf2a145d0fd81e7e3efeb85be1 |
| default-of-credit-card-clients.arff.gz | 8e58da441c20a56005a52a78bc3af5ffc3441d581d0198330e1bdd1ea648f241 |
