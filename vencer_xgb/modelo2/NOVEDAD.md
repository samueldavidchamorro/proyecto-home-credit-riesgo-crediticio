# Revisión de literatura y declaración de novedad del modelo #2 (sección 5.2 y Cuadro 1 de la guía)

**Modelo:** stacking logístico cuyos pesos por miembro dependen del cliente a través del desacuerdo entre los propios miembros:

- w_k(x) = w_k + Γ_kᵀ ũ(x);
- ũ(x) = desviación estándar, |media| e IQR de los 24 márgenes estandarizados.

**Problema:** probabilidad de impago en crédito de consumo (Home Credit), clasificación binaria con AUC.

## 1. Matriz de novedad

| Base | Cadena de búsqueda | Fecha | Result. | Revis. | Relev. | Observación |
|---|---|---|---|---|---|---|
| Scopus | pesos locales o incertidumbre en el ensamble × crédito (sesión del 23-11-2026) | 2026-11-23 | 16 | 16 | 0 | Ninguno pondera miembros por su desacuerdo mutuo; hay selección dinámica por vecindario y pesos globales |
| Web of Science | ídem | 2026-11-23 | 7 | 7 | 0 | Subconjunto de lo hallado en Scopus |
| Scopus | AUC o *stagewise* en el espacio de modelos × crédito | 2026-11-23 | 1 | 1 | 0 | No aplica al #2 (era para el #5/#7) |
| Web of Science | ídem | 2026-11-23 | 1 | 1 | 0 | ídem |
| Scopus | encogimiento jerárquico de pesos de stacking (general) | 2026-11-23 | 4 | 4 | 1 | Yao et al. (2022), Bayesian hierarchical stacking |
| arXiv (1) | `stacking ensemble weights depend on model disagreement` | 2026-11-25 | 10* | 10 | 2 | Ray y Reich (pesos según la incertidumbre de cada componente, influenza); arXiv 2602.11379, *Regularized Ensemble Forecasting for Learning Weights from Historical and Current Forecasts* (pesos según la desviación del consenso, pronósticos de expertos) |
| arXiv (2) | `credit scoring stacking uncertainty-aware ensemble weighting` | 2026-11-25 | 10* | 10 | 1 | STRIKE (2604.17622), stacking por grupos de variables; ninguno usa el desacuerdo entre miembros como modulador de pesos |
| arXiv (3) | `feature-weighted linear stacking` | 2026-11-25 | 10* | 10 | 3 | FWLS (0911.0460), NN-Stacking (1906.09735), Yao et al. (2101.08954) |
| arXiv (4) | `dynamic ensemble selection credit scoring classifier competence` | 2026-11-25 | 10* | 10 | 2 | Abdoli et al. (2010.08930), 14 técnicas de selección dinámica en crédito; META-DES (1810.01270) |
| arXiv (5) | `stacking meta-features prediction dispersion ensemble variance weights default prediction` | 2026-11-25 | 10* | 10 | 1 | Mohammad y Meherab (2602.12469): media, desviación, rango e interacciones de los miembros como columnas extra de un meta-aprendiz ridge, con pesos globales |
| arXiv (6, español) | `apilamiento ensamble ponderación desacuerdo riesgo de crédito impago` | 2026-11-25 | 10* | 10 | 0 | Solo trabajos de ensambles genéricos en crédito (2603.18927, 2509.22381) |
| Google Scholar / web | `"hierarchical stacking" OR "feature-weighted linear stacking" credit scoring default prediction` | 2026-11-25 | 10* | 10 | 0 | Stacking estándar en crédito (Raimundo y Bravo 2024; MDPI Mathematics 2025, 13(21):3451); ninguno con pesos dependientes del cliente |

\* **Limitación de la búsqueda en arXiv.** El buscador nativo de arXiv (`arxiv.org/search`) y su API (`export.arxiv.org`) rechazaron la consulta automatizada por `robots.txt`. Por eso las cadenas (1) a (6) se lanzaron con un buscador web restringido al dominio `arxiv.org`. Se revisaron los 10 primeros resultados de cada una (título y resumen; texto completo en los 4 más cercanos), pero no se dispone del total de coincidencias que reportaría arXiv. Antes de la entrega conviene repetir las seis cadenas en `arxiv.org/search` a mano y registrar los totales.

## 2. Búsqueda por citación (*snowballing*)

**Hacia atrás desde Sill et al. (2009, FWLS) y Yao et al. (2022, Bayesian Analysis 17(4):1043–1071):**
- Wolpert (1992), *Stacked generalization*.
- Breiman (1996), *Stacked regressions*: pesos globales no negativos.
- LeBlanc y Tibshirani (1996).
- Ting y Witten (1999), MLR sobre probabilidades de clase.
- Todorovski y Džeroski (2003), *meta decision trees*: el árbol meta usa propiedades de la distribución predicha por cada miembro (por ejemplo, su entropía y su probabilidad máxima) para **elegir** un miembro.
- Džeroski y Ženko (2004), stacking con árboles de modelo multirespuesta.
- Yao et al. (2018), stacking de distribuciones predictivas bayesianas.
- STREAM (*Stacking Recommendation Engines with Additional Meta-Features*, la referencia [2] de Sill et al.) y las soluciones del premio Netflix: meta-rasgos exógenos como el número de calificaciones del usuario.

**Hacia adelante:** se buscaron trabajos que citan a FWLS y a Yao et al. y que mencionan crédito, impago o *credit scoring*.
- Lo encontrado aplica FWLS o el stacking jerárquico a recomendación, epidemiología, series de tiempo y combinación de LLM: 2108.08723, 2201.07849, 2203.06158, 2509.04203, 1405.0546.
- **No se halló ninguno en riesgo de crédito.**
- Los trabajos de crédito con pesos dinámicos que aparecieron usan otro mecanismo:
  - selección dinámica por vecindario: Melo Junior et al. 2020; Abdoli et al. 2020;
  - enrutamiento disperso de expertos: CAKE-CS, Khalili et al. 2026;
  - pesos globales por entropía (Li y Chen 2021) o por desempeño (2603.18927).

**Repositorios y benchmarks afines:**
- DESlib (implementaciones de KNORA y META-DES);
- `sklearn.ensemble.StackingClassifier` (stacking lineal);
- AutoGluon (stacking multinivel con pesos globales).

Ninguno implementa pesos modulados por el desacuerdo de los miembros.

## 3. Tabla de diferenciación (9 métodos afines, por familia algorítmica)

| Método | Familia | Qué hace | Qué conserva el #2 | Qué es nuevo en el #2 | Por qué no resuelve la limitación |
|---|---|---|---|---|---|
| **FWLS** (Sill, Takács, Mackey y Lin, 2009; arXiv 0911.0460) | Stacking con pesos dependientes de meta-rasgos | w_k(x) = Σ_m α_km f_m(x) con meta-rasgos **exógenos** del ejemplo (p. ej., número de calificaciones); regresión lineal con pérdida cuadrática | La forma bilineal: pesos lineales en meta-rasgos, ajuste convexo en un paso | Meta-rasgos **endógenos**: el desacuerdo entre los propios miembros (sd, \|media\|, IQR de los márgenes). Pérdida logística con penalizaciones L2 separadas para w y Γ, y término cᵀu. Convexidad estricta demostrada e IRLS | Necesita elegir a mano meta-rasgos del dominio; no usa la información de qué tan de acuerdo están los miembros en cada cliente. Pérdida cuadrática, no logística. **El #2 es un caso particular de la familia FWLS**: la contribución está en la elección de los meta-rasgos y en la formulación logística, no en la forma bilineal |
| **Džeroski y Ženko (2004)**, *Is combining classifiers with stacking better than selecting the best one?* (Machine Learning 54) | Stacking con meta-aprendiz no lineal | Árboles de modelo multirespuesta sobre las probabilidades de clase de los miembros | Meta-aprendiz sobre las salidas de los miembros | Combinación lineal en los márgenes con pesos suaves por cliente, y Hessiano y unicidad garantizados | El árbol parte el espacio de meta-rasgos de forma discreta y no pondera explícitamente por desacuerdo |
| **Bayesian hierarchical stacking** (Yao, Pirš, Vehtari y Gelman, 2022) | Stacking bayesiano con pesos dependientes de x | Pesos en el símplex = softmax de funciones lineales de las **variables de entrada**, con encogimiento jerárquico; puntuación logarítmica de densidades predictivas | Pesos que varían con el ejemplo y encogimiento hacia pesos comunes (en el #2, λ_Γ → ∞ ⇒ stacking lineal) | Los pesos dependen del desacuerdo y no de x. Estimación penalizada (MAP gaussiano) en vez de MCMC, y escala de 246 mil filas | Exige elegir qué variables de entrada modulan los pesos y es costoso (MCMC); no se ha aplicado a crédito |
| **NN-Stacking** (Coscrato, Inácio e Izbicki, 2020; arXiv 1906.09735) | FWLS con red neuronal | Coeficientes de stacking = salida de una red neuronal de las variables | Pesos dependientes del ejemplo | Mecanismo convexo, sin red y con solución única | Usa una red neuronal (prohibida por el Cuadro 1), no es convexo y no usa el desacuerdo |
| **Li y Chen (2021)**, *Entropy method of constructing a combined model…*, JORS 72(5):1099–1109 | Ponderación global por entropía | Pesos de LR y ANN fijados por el método de la entropía; lo comparan contra stacking | Combinación de varios modelos de crédito | Pesos por cliente | Los pesos son globales, iguales para todos los clientes: es la limitación que ataca el #2 |
| **CAKE-CS** (Khalili, Saleh Sedghpour, Jahanbakht y Hosseini, 2026; MAKE 8(10):308) | Mezcla de expertos con enrutamiento + stacking con cross-fitting | Expertos heterogéneos, enrutamiento disperso, stacking con cross-fitting, calibración e incertidumbre, en 11 carteras de crédito | Cross-fitting y calibración | El desacuerdo se usa como **modulador de pesos** dentro de una logística convexa, no como salida de incertidumbre ni como compuerta | El enrutamiento depende de las variables y de una compuerta aprendida (no convexa); la incertidumbre se reporta, no se usa para ponderar |
| **KNORA** (Ko, Sabourin y Britto, 2008; Pattern Recognition 41(5)) | Selección dinámica de ensambles | Para cada consulta elige los miembros que aciertan en sus k vecinos de validación | Que la combinación cambie de un cliente a otro | Sin vecinos ni particiones del espacio: pesos suaves y paramétricos que se ajustan una sola vez | La competencia local depende de la distancia en 787 dimensiones, con coste O(n) por consulta. En HC la variante propia `des` quedó por debajo (OOF 0,7859) |
| **Melo Junior et al. (2020)**, ESWA 152:113351 (RMkNN) | Selección dinámica para crédito desbalanceado | Redefine la región local (reduce la clase mayoritaria) para la selección dinámica en crédito | Aplicación a crédito y atención al desbalance | Ídem a KNORA | Sigue siendo vecindario + selección discreta y no pondera por acuerdo entre miembros |
| **Ding et al. (2025)** | (Referencia heredada de la búsqueda del 23-11-2026) | **No se pudo verificar** qué trabajo exacto es: las búsquedas de esta sesión no devolvieron un «Ding et al. 2025» sobre pesos de ensamble en crédito | – | – | Queda pendiente de confirmar con el registro de Scopus del 23-11-2026 antes de citarlo |
| *Trabajos cercanos hallados en esta revisión* | | | | | |
| Ray y Reich (2018; arXiv 1703.10936), densidades de influenza | Stacking de densidades con pesos dependientes de covariables | Pesos = softmax de árboles impulsados sobre covariables, **incluida una medida de incertidumbre de cada componente** | Que la incertidumbre de los componentes module los pesos | Desacuerdo **entre** miembros en vez de incertidumbre propia de cada uno; modelo logístico convexo para clasificación binaria | Otro problema (densidades, temporadas); no convexo (boosting) |
| Mohammad y Meherab (2025; arXiv 2602.12469) | Stacking regularizado con meta-rasgos de ensamble | Agrega media, mediana, desviación, rango y los productos μσ y rσ como columnas de un ridge/lasso | Usar estadísticas del ensamble como información | En el #2 esas estadísticas **multiplican** a cada margen (Γ_k, un efecto por miembro), es decir, los pesos dependen del cliente | Con columnas extra los pesos siguen siendo globales; es regresión, no clasificación |

## 4. Limitación identificada y evidencia

**La limitación.** El stacking lineal (bstacking) asigna los mismos pesos w_k a todos los clientes. Cuando los miembros discrepan mucho en un cliente, la información de **quién** discrepa y **cuánto** se pierde.

**La hipótesis de diseño.** El peso relativo de un miembro debería cambiar con el grado de acuerdo:
- en zonas de consenso, los miembros son intercambiables;
- en zonas de desacuerdo, conviene apoyarse en los que históricamente aciertan cuando hay desacuerdo.

**Evidencia en Home Credit (piloto, `derivados_bstacking`).**
- El #2 iguala al stacking lineal: ΔAUC de prueba = +0,00003, IC BCa [−0,00018; +0,00022].
- En HC, la limitación existe pero es **pequeña**: los 24 márgenes están muy correlacionados.
- Se reporta así. Los conjuntos adicionales (fase E) verifican si cambia con bibliotecas menos correlacionadas.

## 5. Declaración de novedad (formato del PDF)

> Al mejor de nuestro conocimiento y según la búsqueda descrita (Scopus y Web of Science el 23-11-2026; arXiv, por un buscador web restringido al dominio, y Google Scholar el 25-11-2026; búsqueda por citación desde FWLS y Bayesian hierarchical stacking), **no se encontraron estudios que apliquen a la predicción de impago de crédito un stacking logístico cuyos pesos por miembro sean funciones lineales del desacuerdo entre los propios miembros** (desviación estándar, |media| y rango intercuartílico de sus márgenes estandarizados).
>
> Los trabajos más cercanos son:
> - **FWLS** (Sill et al., 2009): misma forma bilineal, pero con meta-rasgos exógenos y pérdida cuadrática. El #2 es un caso particular de esa familia.
> - **Ray y Reich (2018):** pesos según la incertidumbre de cada componente, en densidades de influenza.
> - **Yao et al. (2022):** pesos dependientes de las variables de entrada, con encogimiento bayesiano.
> - **Mohammad y Meherab (2025):** estadísticas del ensamble como columnas, con pesos globales.
> - **En crédito:** selección dinámica por vecindario (KNORA, Melo Junior et al., 2020) y pesos globales (Li y Chen, 2021).
>
> El #2 se diferencia de cada uno en que:
> 1. el modulador de los pesos es el desacuerdo endógeno de la biblioteca;
> 2. la pérdida es logística penalizada y estrictamente convexa, con solución única e IRLS con descenso monótono demostrado;
> 3. contiene al stacking lineal como caso límite (λ_Γ, λ_c → ∞), lo que permite contrastar el aporte de Γ con una ablación exacta.

**Riesgo para R1 (dicho con honestidad).**
- Como la forma bilineal ya existe (FWLS), un evaluador puede considerar al #2 una **instancia** de FWLS. Su novedad estaría entonces en la aplicación y en la elección de los meta-rasgos.
- El Cuadro 1 no acepta la novedad que es solo de aplicación.
- El argumento a favor es el mecanismo, aceptado expresamente por el Cuadro 1 («pesos según … la incertidumbre»):
  - meta-rasgos endógenos de desacuerdo;
  - formulación logística con prueba de convexidad;
  - ablación exacta.
- Su fuerza depende de que la ablación Γ muestre un aporte medible (ver RESUMEN.md, fase E).
