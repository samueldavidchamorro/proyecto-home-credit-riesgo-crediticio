# Derivados de bstacking frente a XGBoost

Referencia XGBoost: OOF 0,78973 (media de pliegues), prueba 0,79296. Regla: las 4 p de Holm < 0,05, diferencias > 0 y |δ de Cliff| ≥ 0,147.

| # | Candidato | AUC OOF (media ± desv) | AUC prueba | Δ prueba vs XGB | p Holm (DL-OOF, DL-test, NB, W) | δ Cliff | Veredicto vs XGB | Δ OOF / Δ prueba vs bstacking | p Holm vs bstacking | ¿Supera a bstacking? |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Stacking por regiones con encogimiento jerárquico | 0.79143 ± 0.00417 | 0.79449 | +0.00153 | 0.0000, 0.0001, 0.0080, 0.0039 | 0.280 | VENCE | -0.00018 / -0.00007 | 0.0249, 0.6016, 0.2387, 0.0820 | no |
| 2 | Stacking ponderado por desacuerdo | 0.79164 ± 0.00432 | 0.79459 | +0.00162 | 0.0000, 0.0001, 0.0066, 0.0039 | 0.300 | VENCE | +0.00003 / +0.00003 | 1.0000, 1.0000, 1.0000, 1.0000 | no |
| 3 | Stacking con segmentos de negocio fijos | 0.79147 ± 0.00407 | 0.79451 | +0.00155 | 0.0000, 0.0002, 0.0050, 0.0039 | 0.300 | VENCE | -0.00014 / -0.00005 | 0.0149, 0.7242, 0.7048, 0.3164 | no |
| 4 | Regiones + desacuerdo (#1 + #2) | 0.79145 ± 0.00438 | 0.79479 | +0.00182 | 0.0000, 0.0000, 0.0101, 0.0039 | 0.260 | VENCE | -0.00016 / +0.00023 | 0.2853, 0.4459, 0.4648, 0.4648 | no |
| 5 | Stacking que maximiza la AUC (pares) | 0.79158 ± 0.00423 | 0.79469 | +0.00173 | 0.0000, 0.0000, 0.0059, 0.0039 | 0.280 | VENCE | -0.00003 / +0.00013 | 0.5524, 0.0740, 0.6445, 0.6445 | no |
| 6 | Regiones con objetivo por pares (#1 + #5) | 0.79137 ± 0.00421 | 0.79476 | +0.00180 | 0.0000, 0.0000, 0.0323, 0.0039 | 0.220 | VENCE | -0.00024 / +0.00021 | 0.0007, 0.1517, 0.3394, 0.2617 | no |
| 7 | Boosting en el espacio de modelos | 0.79144 ± 0.00413 | 0.79438 | +0.00142 | 0.0000, 0.0001, 0.0162, 0.0039 | 0.280 | VENCE | -0.00017 / -0.00018 | 0.0000, 0.0274, 0.8633, 0.8633 | no |
| 8 | Mezcla de expertos lineal con encogimiento | 0.79158 ± 0.00421 | 0.79469 | +0.00173 | 0.0000, 0.0001, 0.0043, 0.0039 | 0.280 | VENCE | -0.00003 / +0.00014 | 1.0000, 1.0000, 1.0000, 1.0000 | no |
| 9 | Árbol de modelo logístico sobre márgenes | 0.79124 ± 0.00426 | 0.79453 | +0.00157 | 0.0001, 0.0001, 0.0408, 0.0039 | 0.220 | VENCE | -0.00037 / -0.00003 | 0.0001, 0.8217, 0.1414, 0.0117 | no |
| 10 | Stacking local por núcleo con anclas | 0.79164 ± 0.00426 | 0.79462 | +0.00166 | 0.0000, 0.0000, 0.0073, 0.0039 | 0.280 | VENCE | +0.00003 / +0.00007 | 1.0000, 0.9184, 1.0000, 0.9668 | no |
