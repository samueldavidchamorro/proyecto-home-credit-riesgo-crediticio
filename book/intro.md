# Riesgo crediticio Home Credit: modelo original y evaluación rigurosa

**Equipo:** Jacobo Londoño, Samuel Chamorro y Jesús David Barrios Valdés.

**Dashboard desplegado:** <https://dashriesgocrediticio.onrender.com>

## Resumen ejecutivo

Este libro documenta el Entregable 4 del proyecto de Machine Learning sobre la competencia *Home Credit Default Risk*: predecir la probabilidad de impago de solicitudes de crédito de consumo (clasificación binaria evaluada con AUC). El aporte central es un modelo original, el **#2, stacking ponderado por desacuerdo** (`StackingDesacuerdo`). Es un meta-aprendiz logístico penalizado sobre los márgenes de 24 modelos miembro, en el que el peso de cada miembro depende del cliente: w_k(x) = w_k + Γ_kᵀ ũ(x), donde ũ(x) mide el desacuerdo entre los propios miembros.

Resultados principales, con el protocolo preregistrado el 2026-11-25 a las 20:20 (`vencer_xgb/modelo2/experiments/protocolo.md`):

- **Home Credit.** El #2 obtiene AUC media 0,79159 ± 0,00442 (5×2) y AUC de prueba 0,79459, frente a 0,79004 y 0,79296 de XGBoost-20, el mejor benchmark. **Supera a XGBoost-20 con 4 de 4 pruebas pareadas significativas tras Holm** (DeLong OOF, DeLong en prueba, Nadeau–Bengio y Wilcoxon; p de Holm ≤ 0,020). El IC BCa de ΔAUC de prueba es [+0,00089; +0,00239]. También gana con las 4 pruebas a XGBoost-620, CatBoost, LightGBM y los modelos base evaluados.
- **Consistencia.** **El #2 cumple la consistencia en los 3 conjuntos adicionales** (German credit, Taiwan default y Bank marketing): es mejor en 2 de 3 y no es significativamente peor en ninguno.
- **Prueba global.** Friedman e Iman–Davenport rechazan, y el #2 tiene el mejor rango medio (1,26). Pero **Nemenyi no lo separa de XGBoost-20** (diferencia de rango 0,84 < CD = 1,92). Por eso **el criterio preregistrado completo no se cumple**, y la lectura conservadora es que R3 no queda demostrado según el protocolo propio. La regla no se cambió a posteriori.
- **Aporte del desacuerdo.** En la ablación frente al stacking lineal, **el término de desacuerdo Γ solo aporta con significancia en Bank marketing** (+0,0012 de AUC media, 10 de 10 pliegues). En Home Credit, German y Taiwan su aporte no es significativo: la ventaja frente a XGBoost viene de la biblioteca de miembros, no de la regla.
- **Desviaciones.** SVM no se ejecutó en Home Credit por su costo de cómputo (D21). Su comparación con el #2 se apoya solo en transitividad. Todas las desviaciones están en el {doc}`anexo_desviaciones`.

## Problema y motivación

Home Credit presta a personas con historial crediticio escaso. Ordenar bien las solicitudes por riesgo de impago (307 507 solicitudes, 787 variables construidas y 8,07 % de impagos) permite apoyar a los analistas de riesgo. En este problema los ensambles de *gradient boosting*, y XGBoost en particular, son la referencia difícil de superar.

El stacking lineal asigna los mismos pesos w_k a todos los clientes. Cuando los miembros discrepan mucho en un cliente, se pierde la información de **quién** discrepa y **cuánto**. La hipótesis de diseño del #2 es que el peso relativo de un miembro debería cambiar con el grado de acuerdo: en zonas de consenso los miembros son intercambiables, y en zonas de desacuerdo conviene apoyarse en los que históricamente aciertan cuando hay desacuerdo.

## Contribuciones

1. **Un modelo original de stacking con pesos por cliente** modulados por el desacuerdo endógeno de la biblioteca (desviación estándar, |media| e IQR de los 24 márgenes estandarizados). Se distingue de FWLS, del stacking jerárquico bayesiano y de la selección dinámica de ensambles (capítulo 4).
2. **Sustento teórico:** pérdida logística penalizada estrictamente convexa con minimizador único, convergencia global de Newton/IRLS, complejidad O(n p² + p³) medida empíricamente, y el stacking lineal como caso límite (λ_Γ, λ_c → ∞), lo que permite una ablación exacta (capítulo 5).
3. **Implementación propia** como clase compatible con scikit-learn (NumPy, con CuPy opcional), validación de entradas, cross-fitting y pruebas unitarias con pytest.
4. **Evaluación con protocolo preregistrado:** validación 5×2 más una prueba del 20 %, cuatro pruebas pareadas con corrección de Holm, IC BCa, tamaños del efecto y prueba global con diagrama de diferencia crítica, frente a los benchmarks de Home Credit: 9 de 10 evaluados, porque falta SVM (D21) (capítulo 6).
5. **Evaluación ampliada:** tres conjuntos adicionales, prueba entre conjuntos, robustez (semillas, ruido, desbalance, tamaño de muestra), sensibilidad, cambio de distribución, calibración, predicción conforme y análisis por subgrupos (capítulo 7).
6. **Reporte honesto de los límites:** el criterio preregistrado completo no se cumple (Nemenyi), Γ solo aporta en Bank marketing y cada desviación queda registrada con fecha y efecto (anexo B).

## Objetivos

- Superar al mejor benchmark de Home Credit (XGBoost) con significancia estadística, según el criterio fijado antes de los experimentos definitivos (H1).
- Comprobar que el modelo no es significativamente peor que el mejor benchmark en conjuntos de crédito adicionales (H2).
- Medir con una ablación exacta si el término de desacuerdo Γ aporta frente al stacking lineal.
- Documentar el modelo para su uso responsable: ficha del modelo, riesgos éticos y dashboard desplegado.

## Mapa del libro

| N.º | Capítulo | Contenido |
|---|---|---|
| 1 | {doc}`01_correcciones` | Trazabilidad de las correcciones pedidas |
| 2 | {doc}`02_datos` | ETL, EDA, declaración de datos y auditoría de fuga |
| 3 | {doc}`03_benchmarks` | Modelos benchmark, hiperparámetros y presupuesto de ajuste |
| 4 | {doc}`04_literatura` | Matriz de búsqueda, tabla de diferenciación y declaración de novedad |
| 5 | {doc}`05_modelo_original` | Formulación, teoría, complejidad, código, pruebas y ablación del #2 |
| 6 | {doc}`06_validacion` | Protocolo preregistrado y pruebas de hipótesis en Home Credit |
| 7 | {doc}`07_evaluacion_ampliada` | Conjuntos adicionales y robustez |
| 8 | {doc}`08_dashboard` | Dashboard: implementación ejecutada y despliegue |
| 9 | {doc}`09_conclusiones` | Veredicto sobre R1, R2 y R3, limitaciones y declaración de uso de IA |
| 10 | {doc}`10_reproducibilidad` | Entorno, semillas, tabla maestra y bibliografía |
| A | {doc}`anexo_busqueda_xgboost` | Intento previo de superar a XGBoost con algoritmos del Top 30 |
| B | {doc}`anexo_desviaciones` | Desviaciones del protocolo |
| C | {doc}`anexo_model_card` | Ficha del modelo (model card) |

Los cuadernos se publican con sus salidas ya calculadas: el libro no los vuelve a ejecutar porque los cómputos son costosos (sección 9.2 de la guía). El código que genera cada resultado está en el repositorio.
