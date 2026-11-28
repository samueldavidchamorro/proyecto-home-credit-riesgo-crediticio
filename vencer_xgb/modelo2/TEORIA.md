# Teoría y diseño del modelo #2: stacking ponderado por desacuerdo

Implementación: `src/original_model.py::StackingDesacuerdo`. Pruebas: `tests/test_original_model.py`. Mediciones: `experiments/b_complejidad.py`.

## 1. Formulación

### Notación

| Símbolo | Significado |
|---|---|
| n | Número de clientes de entrenamiento. Cada cliente i tiene etiqueta y_i ∈ {0, 1} (1 = impago) |
| M | Número de modelos miembro (en Home Credit, M = 24). El miembro k produce el margen m_k(x) (logit) |
| μ_k, s_k | Media y desviación de los márgenes fuera de pliegue (OOF) del miembro k en el entrenamiento |
| z_k(x) | Margen estandarizado: (m_k(x) − μ_k) / s_k. Un miembro constante tiene s_k := 1 y z_k = 0 |
| u(x) | Vector de **desacuerdo**: (sd_k z_k(x), \|media_k z_k(x)\|, IQR_k z_k(x)) ∈ ℝ³ |
| ũ(x) | u(x) estandarizado con su media ν y desviación τ del entrenamiento: (u(x) − ν) / τ |
| d(x) | Fila de diseño: [1 \| z(x) \| z(x) ⊗ ũ(x) \| ũ(x)] ∈ ℝᵖ, con p = 1 + M + 3M + 3 = 4M + 4 (100 para M = 24) |
| θ | Parámetros (b, w, vec Γ, c): b ∈ ℝ, w ∈ ℝᴹ, Γ ∈ ℝ^{M×3}, c ∈ ℝ³ |
| D | Matriz de diseño n × p con filas d(x_i)ᵀ |

Las tres coordenadas de u(x) miden cosas distintas:
- sd y IQR miden la dispersión de los miembros: el IQR es la medida robusta frente a un miembro extremo.
- |media| mide la confianza del consenso.

### Modelo

    η(x) = b + Σ_k ( w_k + Γ_kᵀ ũ(x) ) z_k(x) + cᵀ ũ(x) = d(x)ᵀ θ,      P(y = 1 | x) = σ(η(x)).

- El peso efectivo del miembro k para el cliente x es **w_k(x) = w_k + Γ_kᵀ ũ(x)**. Es lineal en el desacuerdo y tiene un efecto propio por miembro.
- El término cᵀũ(x) permite que el desacuerdo desplace el riesgo base.

### Pérdida

    L(θ) = Σ_i [ log(1 + e^{η_i}) − y_i η_i ] + ½ θᵀ Λ θ,      Λ = diag(λ_b, λ_w 1_M, λ_Γ 1_{3M}, λ_c 1_3),

- λ_b = 10⁻⁸ y λ_c = 10⁻⁶, casi libres, como en la clase original.
- λ_w y λ_Γ son los hiperparámetros, ajustados por TPE.

### Supuestos

| Supuesto | Contenido | Plausibilidad en los datos |
|---|---|---|
| S1 | Observaciones independientes condicionalmente a x | Un crédito por cliente (Home Credit, una solicitud por SK_ID_CURR) |
| S2 | Los márgenes de entrenamiento son fuera de pliegue (cross-fitting), así que z no ve la etiqueta de su propia fila | Se cumple por construcción: J = 3 en la clase; 5×2 en el arnés de HC |
| S3 | λ_j > 0 para todo j | La clase lo valida y lanza ValueError si no se cumple |
| S4 | Las entradas son finitas | La clase lo valida |

No se supone linealidad del verdadero logit. El #2 es la proyección logística penalizada sobre la familia d(x)ᵀθ.

## 2. Propiedad demostrada: convexidad estricta, minimizador único y convergencia

**Proposición 1.** Bajo S3 y S4:
- L es estrictamente convexa y coerciva en ℝᵖ;
- tiene un único minimizador θ̂;
- su Hessiano es H(θ) = Dᵀ W(θ) D + Λ, con W = diag(p_i (1 − p_i)), y cumple λ_min(Λ) I ≼ H(θ) ≼ (¼ ‖D‖₂² + λ_max(Λ)) I.

*Demostración.*

1. **Gradiente y Hessiano.** Con ℓ(η) = log(1 + e^η) − yη se tiene ℓ'(η) = σ(η) − y y ℓ''(η) = σ(η)(1 − σ(η)). Como η = Dθ, por la regla de la cadena:
   - ∇L(θ) = Dᵀ(σ(Dθ) − y) + Λθ;
   - H(θ) = Dᵀ W D + Λ, con W_ii = σ(η_i)(1 − σ(η_i)).
2. **Cotas de W.** Para todo η finito, 0 < σ(η)(1 − σ(η)) ≤ ¼. Entonces, para todo v ∈ ℝᵖ:
   - vᵀ Dᵀ W D v = Σ_i W_ii (d_iᵀ v)² ≥ 0, es decir Dᵀ W D ≽ 0;
   - vᵀ Dᵀ W D v ≤ ¼ ‖Dv‖² ≤ ¼ ‖D‖₂² ‖v‖².
3. **Definición positiva.** Λ es diagonal con entradas λ_j > 0 (S3), así que vᵀ Λ v ≥ λ_min(Λ)‖v‖² > 0 para v ≠ 0. Sumando con el paso 2: λ_min(Λ)‖v‖² ≤ vᵀ H(θ) v ≤ (¼ ‖D‖₂² + λ_max(Λ))‖v‖². En particular, H(θ) ≻ 0 para todo θ.
4. **Convexidad estricta.** Un Hessiano definido positivo en todo ℝᵖ implica que L es estrictamente convexa; de hecho, λ_min(Λ)-fuertemente convexa.
5. **Coercividad y existencia.** Como ℓ ≥ 0, se tiene L(θ) ≥ ½ λ_min(Λ) ‖θ‖² → ∞ cuando ‖θ‖ → ∞. Los conjuntos de nivel {L ≤ L(θ⁰)} son entonces cerrados y acotados, es decir, compactos, y la función continua L alcanza su mínimo en ellos.
6. **Unicidad.** Una función estrictamente convexa tiene a lo sumo un minimizador: si hubiera dos, θ₁ ≠ θ₂, entonces L((θ₁ + θ₂)/2) < (L(θ₁) + L(θ₂))/2 = mín L, lo cual es una contradicción. ∎

**Corolario 1 (convergencia global de Newton).**
- L es m-fuertemente convexa, con m = λ_min(Λ). Su Hessiano está acotado por M_H = ¼ ‖D‖₂² + λ_max(Λ) y es Lipschitz: la tercera derivada de ℓ está acotada por 1/(6√3).
- Por el teorema de convergencia del método de Newton con búsqueda lineal de retroceso (Boyd y Vandenberghe, 2004, §9.5.3), las iteraciones θ^{t+1} = θ^t + t_k Δ^t, con Δ^t = −H(θ^t)⁻¹ ∇L(θ^t) y t_k elegido por retroceso de Armijo, convergen a θ̂ desde cualquier θ⁰.
- La convergencia tiene una fase amortiguada de número acotado de pasos y luego una fase cuadrática.
- **Implementación:**
  - El IRLS de la clase acepta el paso cuando L no aumenta, dividiendo t a la mitad hasta 10⁻¹⁰. Es una regla más débil que Armijo, pero garantiza un descenso monótono (Lema 1).
  - Para cuando el cambio relativo de L es < 10⁻⁷.
  - La dirección es de descenso: ∇Lᵀ Δ = −∇Lᵀ H⁻¹ ∇L < 0 si ∇L ≠ 0, porque H⁻¹ ≻ 0.
- **Verificación numérica** (pruebas `test_hessiano_definido_positivo_y_optimo` y `test_stacking_lineal_coincide_con_optimizador_independiente`):
  - en el óptimo, max |∇L| < 10⁻⁴;
  - la solución coincide con L-BFGS de SciPy hasta 10⁻⁴;
  - λ_min(H) > 0.

**Lema 1 (descenso monótono).** La sucesión L(θ^t) que produce `irls` es no creciente.
- *Prueba:* el paso solo se acepta si L(θ + tΔ) ≤ L(θ); si no, se conserva θ.
- Se verifica en `test_perdida_desciende_monotonamente` para λ_Γ ∈ {0,1; 10; 10³} y en el historial de Home Credit (`resultados/hc/meta_A4.json`). ∎

**Corolario 2 (el stacking lineal es el caso límite).**
- Sea θ̂(λ) el minimizador con λ_Γ = λ_c = λ y sea L₀ = L(θ_lin, 0), donde θ_lin es el stacking lineal ajustado.
- Por optimalidad, ½ λ (‖Γ̂‖² + ‖ĉ‖²) ≤ L(θ̂(λ)) ≤ L₀. Entonces ‖Γ̂‖, ‖ĉ‖ ≤ √(2L₀/λ) → 0 cuando λ → ∞.
- La función objetivo restringida a (b, w) converge a la del stacking lineal, que es estrictamente convexa. Por continuidad del argmin de funciones estrictamente convexas, (b̂, ŵ) → θ_lin.
- **Conclusión:** con λ_Γ, λ_c → ∞, el #2 se reduce al stacking lineal (ablación A2).
- Con solo λ_Γ → ∞ (c libre) queda el stacking lineal más el desplazamiento cᵀũ(x).
- Se verifica en `test_lambda_gamma_infinito_es_stacking_lineal`: con λ = 10¹² la diferencia máxima del logit es < 10⁻⁶. ∎

## 3. Pseudocódigo formal

```
Algoritmo StackingDesacuerdo.fit
Entradas: X (n×q) sin NaN; y ∈ {c0, c1}ⁿ; miembros E_1..E_M; J ≥ 2; λ_w, λ_Γ, λ_c, λ_b > 0; tol, T_max; semilla
Salidas:  θ̂ ∈ ℝᵖ, (μ, s, ν, τ), modelos miembro {E_k^(j)}
 1. Validar entradas (finitas, 2 clases, λ > 0); y01 ← 1[y = c1]
 2. Partir {1..n} en J pliegues estratificados (semilla)
 3. Para j = 1..J y k = 1..M:  E_k^(j) ← fit(E_k, X[−j], y[−j]);  m_ik ← margen(E_k^(j), x_i) para i ∈ pliegue j
    (con entrada = "margenes", m ← X y se omiten 2–3)
 4. μ_k ← media_i m_ik;  s_k ← desv_i m_ik (s_k := 1 si s_k = 0);  z_ik ← (m_ik − μ_k)/s_k
 5. u_i ← (sd_k z_ik, |media_k z_ik|, IQR_k z_ik);  ν, τ ← media y desv de u;  ũ_i ← (u_i − ν)/τ
 6. D0 ← [1 | Z];  θ_lin ← IRLS(D0, y01, diag(λ_b, λ_w 1_M))                       (stacking lineal)
 7. D ← [1 | Z | Z ⊗ Ũ | Ũ];  Λ ← diag(λ_b, λ_w 1_M, λ_Γ 1_{3M}, λ_c 1_3)
 8. θ̂ ← IRLS(D, y01, Λ, θ⁰ = (θ_lin, 0))
 9. Devolver θ̂ y las estadísticas de estandarización

Procedimiento IRLS(D, y, Λ, θ⁰)
 1. θ ← θ⁰;  f ← L(θ)
 2. Para t = 1..T_max:
 3.    p ← σ(Dθ);  W ← diag(p ⊙ (1 − p))
 4.    H ← DᵀWD + Λ  (por bloques de 65 536 filas);  g ← Dᵀ(y − p) − Λθ      (= −∇L)
 5.    Δ ← H⁻¹ g     (sistema p×p, H ≻ 0)
 6.    α ← 1;  mientras L(θ + αΔ) > f y α ≥ 10⁻¹⁰:  α ← α/2
 7.    si L(θ + αΔ) ≤ f:  θ ← θ + αΔ
 8.    si |f − L(θ)| / |f| < tol: parar;   f ← L(θ)
 9. Devolver θ

Predicción: z(x) ← (promedio_j margen(E_k^(j), x) − μ_k)/s_k;  ũ(x) con (ν, τ);  P(y = c1 | x) = σ(d(x)ᵀ θ̂)
```

## 4. Complejidad

**Teórica** (q variables de entrada; C_k(n) = coste de ajustar el miembro k con n filas):

| Paso | Tiempo | Memoria |
|---|---|---|
| Cross-fitting de los miembros | Σ_k J · C_k(n (J−1)/J), más la predicción OOF | La de los miembros |
| Estandarización y u(x) | O(n M log M) (percentiles por fila) | O(n M) |
| Una iteración de IRLS | **O(n p² + p³)**: Dᵀ W D cuesta n p²; resolver el sistema p×p cuesta p³ | O(n p + p²) |
| Ajuste del meta-aprendiz | O(T (n p² + p³)), con T iteraciones | |
| Inferencia | O(Σ_k J · I_k(n) + n M log M + n p) | |

Para M = 24, p = 100: una iteración cuesta ≈ 2,5·10⁹ operaciones con n = 246 005.

**Medida** (`experiments/b_complejidad.py`, CPU de 1 hilo, NumPy, sobre los márgenes OOF de Home Credit, λ_w = 1, λ_Γ = 10). Detalle en `resultados/b_complejidad.csv` y figura en `figuras/b_complejidad.png`.

| M | p | n = 24 600 | 61 501 | 123 002 | 246 005 | Exponente en n (R²) |
|---|---|---|---|---|---|---|
| 6 | 28 | 0,08 s | 0,21 s | 0,44 s | 0,91 s | 1,064 (0,9999) |
| 12 | 52 | 0,15 s | 0,40 s | 0,83 s | 1,80 s | 1,078 (0,9998) |
| 24 | 100 | 0,34 s | 0,87 s | 1,79 s | 3,77 s | 1,048 (0,9999) |

**Lectura de las mediciones:**
- **El tiempo crece linealmente con n**, como predice O(n p²) con p fijo.
- El IRLS converge en **3 iteraciones** desde el arranque en el stacking lineal: T es pequeño y casi constante.
- En p, el exponente medido del tiempo por iteración es **1,11**, no 2:
  - con p ≤ 100, el producto Dᵀ W D lo hace BLAS de forma muy eficiente;
  - el coste lo dominan la construcción de D y de u(x), que son lineales en p;
  - el término n p² domina solo para p mucho mayor.
- La inferencia del meta-aprendiz es lineal en n (0,96 s para 246 mil filas). En la práctica, el coste total lo dominan los miembros.

## 5. Limitación que ataca la regla y evidencia honesta

**La limitación.** El stacking lineal usa los mismos pesos w_k para todos los clientes. Cuando la biblioteca discrepa en un cliente, la información de **qué tan de acuerdo están los miembros** no entra en la combinación. El #2 la incorpora haciendo que w_k(x) dependa de ũ(x).

**La evidencia.**
- En Home Credit la limitación es **pequeña**. Con el arnés de `derivados_bstacking`, el #2 empata con el stacking lineal: ΔAUC de prueba = +0,00003, IC BCa [−0,00018; +0,00022], p de Holm = 1.
- La reproducción con la clase nueva, sin fuga en la estandarización, está en `resultados/hc/` (fase D).
- **Causa probable:**
  - Los 24 márgenes de HC están muy correlacionados: son 20 familias de boosting sobre las mismas 787 variables.
  - Además, n = 246 mil filas permite estimar bien los pesos globales.
  - Γ casi no encuentra varianza que explicar, y Optuna elige λ_Γ grandes (de 10² a 7·10³ en los pliegues).
- En los conjuntos adicionales la ablación A4 frente a A2 dice si cambia con bibliotecas y tamaños distintos. Los resultados están en `RESUMEN.md` y en `book/07_evaluacion_ampliada.ipynb`.

## Referencias

- Boyd, S. y Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press, §9.5.
- Sill, J., Takács, G., Mackey, L. y Lin, D. (2009). Feature-weighted linear stacking. arXiv:0911.0460.
- Wolpert, D. (1992). Stacked generalization. *Neural Networks* 5(2).
- Breiman, L. (1996). Stacked regressions. *Machine Learning* 24(1).
