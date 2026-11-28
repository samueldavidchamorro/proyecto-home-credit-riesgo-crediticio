# Ganador: candidato #1. Stacking por regiones con encogimiento jerárquico

Primer candidato evaluado (0 candidatos antes que él). La búsqueda se detuvo aquí por la regla de parada, así que los candidatos #2 a #10 no se ejecutaron.

## Formulación

- **Márgenes:** z(x) ∈ ℝ²⁴ son los márgenes estandarizados de los 24 miembros de `bstacking`.
- **Regiones:** r(x) es la hoja de un árbol de regresión propio, de profundidad ≤ 3 y hoja mínima ≥ 5 % de las filas.
  - Se ajusta sobre el gradiente y − p̂ de `bstacking`, en el entrenamiento de cada pliegue.
  - Usa EXT_SOURCE_1/2/3, AMT_CREDIT, AMT_INCOME_TOTAL y AMT_ANNUITY; el NaN va a la rama izquierda.
- **Logit:** η(x) = b + b_r + (w + δ_r)ᵀ z(x), con r = r(x).
- **Pérdida:** L = Σᵢ log-loss(yᵢ, σ(ηᵢ)) + ½ λ_w ‖w‖² + ½ λ_δ Σ_r (‖δ_r‖² + b_r²).
  - Es convexa y se resuelve con Newton/IRLS propio en GPU (CuPy).
  - Se detiene cuando el cambio relativo de la pérdida es < 1e-7, o a las 100 iteraciones.
  - La escala de la penalización es la misma de `bstacking`.
  - Con λ_δ → ∞ se recupera `bstacking`.

## Métricas

| Modelo | AUC OOF (media ± desv., 10 pliegues) | AUC OOF agregada (rep. 0) | AUC prueba | Δ prueba del candidato | IC BCa 95 % de Δ prueba (2000 réplicas) |
|---|---|---|---|---|---|
| **Candidato #1** | **0,79143 ± 0,00417** | 0,79123 | **0,79449** | – | – |
| XGBoost | 0,79004 ± 0,00398 | 0,78973 | 0,79296 | **+0,00153** | [+0,00083, +0,00226] |
| `bstacking` | 0,79161 ± 0,00421 | 0,79143 | 0,79455 | −0,00007 | [−0,00031, +0,00017] |

## Pruebas frente a XGBoost (Holm sobre las 4)

| Prueba | Estadístico | p crudo | p Holm | Conclusión |
|---|---|---|---|---|
| DeLong OOF | z = 5,549 | 2,9e-08 | 1,2e-07 | Significativa a favor |
| DeLong prueba | z = 4,233 | 2,3e-05 | 6,9e-05 | Significativa a favor |
| t corregida de Nadeau–Bengio | t = 3,387 | 0,0080 | 0,0080 | Significativa a favor |
| Wilcoxon pareado | W = 0 | 0,0020 | 0,0039 | Significativa a favor |

- **Tamaño del efecto:** δ de Cliff = 0,280 (pequeño, ≥ 0,147) y d de Cohen pareado = 2,00.
- **Pliegues ganados:** 10 de 10.
- **Holm acumulado:** con 4 comparaciones hechas, coincide con la tabla.

**Veredicto: VENCE a XGBoost.**

## Frente a `bstacking` (informativo: no forma parte de la regla de victoria)

| Prueba | Estadístico | p crudo | p Holm |
|---|---|---|---|
| DeLong OOF | z = −2,735 | 0,0062 | 0,0249 (a favor de `bstacking`) |
| DeLong prueba | z = −0,522 | 0,60 | 0,60 |
| Nadeau–Bengio | t = −1,721 | 0,12 | 0,24 |
| Wilcoxon | W = 6 | 0,027 | 0,082 |

- Gana en 3 de 10 pliegues y su δ de Cliff es −0,06.
- La correlación de sus predicciones en prueba con las de `bstacking` es de **0,9993**.
- **Lectura honesta:** Optuna eligió encogimientos grandes (λ_δ final ≈ 257, y de 8 a 9000 según el pliegue). El modelo quedó prácticamente reducido a `bstacking`. Gana a XGBoost por la misma razón que `bstacking`, no por las regiones: en el OOF queda incluso levemente por debajo. Como modelo «original» frente a `bstacking`, **no aporta mejora**.

## Hiperparámetros, presupuesto y recursos

- **Final (ajuste con todo el OOF de la repetición 0):** profundidad 2, hoja mínima 0,1425, λ_w = 59,57, λ_δ = 256,5. Los de cada pliegue están en `resultados/cand_1.json`.
- **Trials:** 220 = 11 búsquedas (10 pliegues más el ajuste final) × 20 trials de Optuna TPE con semilla 0. Cada búsqueda usa una validación interna 80/20 dentro del entrenamiento del pliegue.
- **Tiempo:** 108 s de búsqueda, 5,9 s de entrenamiento, 0,32 s de inferencia y 206 s en total, incluidas las pruebas y el bootstrap.
- **Memoria GPU máxima del pool de CuPy:** 711 MB.

## Advertencias

- **Es un candidato.** Todavía tiene que pasar el protocolo completo del PDF:
  - validación anidada con los pliegues del Entregable 2;
  - 10 semillas;
  - 3 conjuntos de datos adicionales;
  - Friedman–Nemenyi;
  - presupuesto equitativo para toda la biblioteca (24 modelos × 20 trials frente a 20 de XGBoost).
- **Desviaciones e interpretaciones:**
  - El «p ajustado por Holm» de la regla se aplicó sobre las 4 pruebas del candidato.
  - La estandarización de los márgenes es la misma de `bstacking`: media y desviación del OOF completo de la repetición, tal como hace `superlearner.py`. Cualquier fuga mínima que esto implique es idéntica a la de la referencia.
  - Thin file = el cliente no tiene registros en bureau (BURO_DAYS_CREDIT_MIN es NaN). Es equivalente a contar los registros de `bureau.csv`. Solo lo usa el #3, que no se ejecutó.
- **Reproducción previa de `bstacking`:** OOF 0,79143 y prueba 0,79455, con diferencia máxima de 0 usando la función original y de 8e-8 con el IRLS en GPU (`reproducir.py`).
