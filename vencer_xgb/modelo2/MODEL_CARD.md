# Ficha del modelo (model card): #2 StackingDesacuerdo

## Detalles del modelo

- **Nombre:** stacking ponderado por desacuerdo (modelo original #2 del proyecto Home Credit).
- **Tipo:** meta-aprendiz logístico penalizado sobre los márgenes de 24 modelos miembro. El peso de cada miembro depende del cliente: w_k(x) = w_k + Γ_kᵀ ũ(x), donde ũ(x) es el desacuerdo entre miembros.
- **Implementación:**
  - código: `vencer_xgb/modelo2/src/original_model.py`, clase `StackingDesacuerdo(BaseEstimator, ClassifierMixin)`;
  - núcleo en NumPy, con CuPy opcional; ajuste por Newton/IRLS;
  - los miembros son el motor propio de boosting de `vencer_xgb/gbdt.py` y `modelos.py`.
- **Versión:** sesión del 2026-11-25. Protocolo: `experiments/protocolo.md`.
- **Hiperparámetros:** λ_w ∈ [0,01; 100] y λ_Γ ∈ [0,1; 10⁴] (TPE, 20 trials por pliegue); λ_c = 10⁻⁶; λ_b = 10⁻⁸. En el modelo final de HC: ver `resultados/hc/meta_A4.json` (`hp_final`).
- **Licencia:** la del repositorio del proyecto.

## Uso previsto

- **Para qué:** ordenar solicitudes de crédito de consumo por probabilidad de impago a 1–2 años, en apoyo a analistas de riesgo, con fines académicos (Entregable 3 del curso de Machine Learning).
- **Salida:** P(impago | x).
  - Sin calibrar, el ECE es bajo (ver la calibración en `resultados/robustez/hc_robustez.json`).
  - Se recomienda la versión isotónica ajustada con OOF cuando la probabilidad se va a leer como riesgo.

**Usos no previstos o inadecuados:**
- decidir créditos de forma automática y sin supervisión humana;
- aplicarlo a poblaciones o productos distintos de los de Home Credit sin revalidar;
- usar los pesos w_k(x) como explicación causal;
- usarlo para fijar precios diferenciados por variables protegidas.

## Datos

- **Entrenamiento:** Home Credit Default Risk (Kaggle, `application_train` y tablas auxiliares).
  - 307 507 solicitudes y 787 variables construidas por `vencer_xgb/features.py`.
  - 8,07 % de impagos.
  - Partición: 80 % / 20 % estratificada con semilla 2026, y validación 5×2 sobre el 80 %.
- **Evaluación adicional:** German credit, Taiwan default y Bank marketing (OpenML 31, 42477 y 1461), con licencias de uso público de OpenML/UCI.
- **Sesgos conocidos:**
  - CODE_GENDER y la edad (DAYS_BIRTH) están entre las variables, igual que en ELAR-R;
  - la población de Home Credit es de prestatarios con historial crediticio escaso;
  - el desempeño baja en mayores de 60 años, en pensionados, en clientes sin EXT_SOURCE_3 y en créditos rotativos (ver subgrupos en `book/07_evaluacion_ampliada.ipynb`).

## Métricas y resultados

| Métrica | Home Credit | German | Taiwan | Bank |
|---|---|---|---|---|
| AUC media del bucle externo | 0,79159 ± 0,00442 (5×2) | 0,7819 ± 0,0236 | 0,7844 ± 0,0037 | 0,9350 ± 0,0019 |
| AUC de prueba (20 %) | 0,79459 | – | – | – |
| Mejor benchmark (AUC media) | XGBoost-20, 0,79004 | SVM, 0,7862 | Random forest, 0,7829 | CatBoost, 0,9343 |
| Benchmarks de HC evaluados | 9 de 10 (falta SVM, D21; CatBoost 0,78819, RF 0,76218, KNN 0,72286) | 9 | 9 | 9 |
| Brier / ECE / log-loss en la prueba, sin calibrar | 0,0653 / 0,0025 / 0,2343 | – | – | – |
| Cobertura conforme al 90 % (clase 1 / clase 0) | 0,898 / 0,905 | – | – | – |
| Impagos en el 10 % de mayor riesgo | 38,6 % (XGBoost-20: 38,3 %) | – | – | – |

El resumen con cifras está en `RESUMEN.md`.

## Consideraciones éticas y riesgos

- **Discriminación indirecta:** variables como la edad y el sexo influyen en el puntaje. Antes de cualquier uso real hacen falta auditorías de equidad, por ejemplo de paridad de tasa de aprobación y de igualdad de oportunidades por grupo.
- **Opacidad parcial:** el meta-aprendiz es lineal y su atribución por miembro es exacta (`contribuciones`). Los 24 miembros, en cambio, son boostings de árboles y su explicación por variable requiere SHAP.
- **Deriva:** el modelo se entrenó con una partición aleatoria; no hay validación temporal. Requiere monitoreo de estabilidad (PSI) y recalibración periódica.

## Limitaciones

- **En Home Credit, el desacuerdo no aporta frente al stacking lineal:** ΔAUC ≈ 0, sin significancia. La ventaja frente a XGBoost viene de la biblioteca de miembros, no de la regla.
- **El costo de cómputo está dominado por los 24 miembros:** con J = 3 hay que ajustar 72 modelos por pliegue.
- **Los estudios de robustez con reentrenamiento se hicieron en Taiwan default,** no en Home Credit (falta de GPU en esta corrida).
- **Hiperparámetros de los miembros en los conjuntos adicionales:** se transfirieron desde HC sin ajustarlos de nuevo.
