# Fase 2: los 10 derivados de `bstacking`, sin parada

Tabla completa (AUC, p de Holm y veredictos): `resultados/tabla_candidatos.md`. Detalle por candidato: `resultados/cand_<n>.json`.

## Resultado

| # | Candidato | AUC OOF | AUC prueba | ¿Vence a XGBoost? | Δ OOF / Δ prueba vs `bstacking` | ¿Supera a `bstacking`? |
|---|---|---|---|---|---|---|
| 1 | Regiones con encogimiento jerárquico | 0,79143 | 0,79449 | Sí | −0,00018 / −0,00007 | No (OOF significativamente peor) |
| 2 | Ponderado por desacuerdo | 0,79164 | 0,79459 | Sí | +0,00003 / +0,00003 | No (p de Holm = 1) |
| 3 | Segmentos de negocio fijos | 0,79147 | 0,79451 | Sí | −0,00014 / −0,00005 | No (OOF peor, p = 0,015) |
| 4 | Regiones + desacuerdo | 0,79145 | 0,79479 | Sí | −0,00016 / +0,00023 | No (p ≥ 0,29) |
| 5 | Maximiza la AUC (pares) | 0,79158 | 0,79469 | Sí | −0,00003 / +0,00013 | No (p ≥ 0,07) |
| 6 | Regiones con objetivo por pares | 0,79137 | 0,79476 | Sí | −0,00024 / +0,00021 | No (OOF peor, p = 0,0007) |
| 7 | Boosting en el espacio de modelos | 0,79144 | 0,79438 | Sí | −0,00017 / −0,00018 | No (peor en OOF y prueba) |
| 8 | Mezcla de expertos | 0,79158 | 0,79469 | Sí | −0,00003 / +0,00014 | No (p de Holm = 1) |
| 9 | Árbol de modelo logístico | 0,79124 | 0,79453 | Sí | −0,00037 / −0,00003 | No (OOF peor, p = 0,0001) |
| 10 | Local por núcleo con anclas | 0,79164 | 0,79462 | Sí | +0,00003 / +0,00007 | No (p ≥ 0,92) |

AUC OOF = media de los 10 pliegues. Referencias: XGBoost 0,79004 (OOF) y 0,79296 (prueba); `bstacking` 0,79161 (OOF) y 0,79455 (prueba).

## Holm acumulado (informativo)

Las 40 comparaciones frente a XGBoost (10 candidatos × 4 pruebas) siguen dando p de Holm < 0,05 en todos los candidatos, salvo en dos casos:
- **#9:** su Nadeau–Bengio acumulado llega a 0,064.
- **#10:** queda justo por debajo del umbral (Nadeau–Bengio 0,047, Wilcoxon 0,039).

## Lectura

1. **La ventaja sobre XGBoost la da la biblioteca de 24 modelos, no la regla de combinación.**
   - Los 10 meta-aprendices, que van de lineales a locales, por pares, de boosting o mezclas, caen todos en una franja de ±0,0004 de AUC alrededor de `bstacking`.
   - Ninguno lo supera con significancia. Los más flexibles (#6 y #9) empeoran en OOF.
2. **Interpretación probable:** los márgenes de los 24 miembros ya son casi lineales en el logit y están muy correlacionados. Una regla más flexible no encuentra estructura adicional y solo agrega varianza.
3. **Consecuencias para el PDF:**
   - Con ninguno de estos candidatos se puede afirmar una «regla nueva superior al stacking lineal» (Cuadro 1).
   - Presentar cualquiera como modelo original con R3 cumplido sería engañoso, porque la ablación contra `bstacking` lo contradice.
   - Lo honesto es reportarlo como resultado negativo: la regla propia no supera al stacking lineal. El tope sería 4,0 si se cumplen R1 y R2, o buscar un mecanismo de otra naturaleza.
4. **Advertencia pendiente:** la comparación con XGBoost sigue teniendo el sesgo de presupuesto. La biblioteca consumió 24 × 20 trials frente a 20 de XGBoost.

## Cómputo

- Hardware: RTX 3050 Laptop de 4 GB, con CuPy.
- Tiempo por candidato: de 2,6 a 18,8 min; los más lentos fueron el #7 y el #8. En total, unos 75 min.
- Memoria máxima del pool de CuPy: 2,8 GB, en el #6, con 1e6 pares.
- No hubo relanzamientos.
