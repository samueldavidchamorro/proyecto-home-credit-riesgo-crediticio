# Desviaciones del protocolo de `PROMPT_derivados_bstacking.md`

## 2026-11-23: fase 2 sin regla de parada

- **Qué pasó en la fase 1:** el candidato #1 venció a XGBoost (ver `GANADOR.md`) y la búsqueda se detuvo, como estaba previsto. Pero el #1 resultó equivalente a `bstacking`:
  - correlación de 0,9993 en prueba;
  - Δ OOF de −0,0002, con DeLong OOF significativo **en contra**.
- **Por qué se hace la fase 2:** el PDF del Entregable 3 (Cuadro 1) exige que una regla de combinación nueva se contraste contra el stacking lineal y que una ablación demuestre su aporte. Por eso el usuario pidió ejecutar los candidatos #2–#10 **sin parada**.
- **Criterio adicional, informativo para R1:** superar también a `bstacking`. Se usan las mismas 4 pruebas con Holm sobre las 4, todas las diferencias > 0 y |δ de Cliff| ≥ 0,147.
- **Qué no cambia:** el arnés, los pliegues, las semillas, el presupuesto (20 trials por búsqueda) y la regla frente a XGBoost.
- **Comparaciones múltiples:** el p de Holm acumulado de cada candidato se sigue registrando sobre todas las comparaciones hechas hasta ese momento. El número total de comparaciones crece con la fase 2, y se reporta tal cual.
- **Resultado del #1:** se conserva el de la fase 1; no se vuelve a ejecutar.
