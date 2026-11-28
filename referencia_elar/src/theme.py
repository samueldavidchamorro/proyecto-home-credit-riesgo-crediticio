"""Sistema visual del dashboard: paleta, tipografia y plantillas de Plotly.

Direccion estetica: *el expediente de credito*. Papel de libro mayor, tinta
oscura y una tinta violeta de sello reservada para ELAR-R. Las mismas variables
viven en ``assets/style.css`` (como propiedades CSS) y aqui (como plantillas de
Plotly), para que los graficos y la pagina cambien juntos entre claro y oscuro.

Reglas de color (metodo de la skill ``dataviz``):

* **Identidad.** ELAR-R lleva siempre el color de foco (violeta). XGBoost, el
  rival a batir, va en tinta. Los demas modelos, en un gris de contexto.
* **Mora.** El naranja se reserva para quien incumple y para lo que sube el riesgo.
* **Polaridad.** Divergente azul <-> naranja con punto medio gris. El violeta y el
  azul nunca comparten grafico (se confunden con daltonismo).
* **Estado.** Verde / ambar / rojo solo para la decision, siempre con texto.

La paleta paso ``validate_palette.js`` en los dos modos contra estas superficies
(violeta y naranja: peor par con daltonismo dE 29.1 en claro y 26.0 en oscuro).
"""
from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

RAIZ = Path(__file__).resolve().parents[1]

FUENTE = "Archivo, 'Segoe UI', system-ui, sans-serif"
FUENTE_TEXTO = "Newsreader, Georgia, 'Times New Roman', serif"
GOOGLE_FONTS = ("https://fonts.googleapis.com/css2?"
                "family=Archivo:ital,wdth,wght@0,62..125,100..900;1,62..125,100..900&"
                "family=Newsreader:ital,opsz,wght@0,6..72,200..800;1,6..72,200..800&display=swap")

PALETA = {
    "claro": dict(
        papel="#eef2ee", superficie="#fbfcfa", superficie2="#f3f6f2",
        tinta="#141c22", tinta2="#46525c", tinta3="#66727c",
        linea="#d5dcd6", eje="#b4beb8",
        foco="#6250d6", foco_suave="#e9e6fb", mora="#eb6834", frio="#2a78d6",
        referencia="#26323c", neutro="#88939b", medio="#e6e9e4",
        bien="#0ca30c", aviso="#fab219", serio="#ec835a", critico="#d03b3b"),
    "oscuro": dict(
        papel="#0e1413", superficie="#161d1c", superficie2="#1c2524",
        tinta="#e9eeea", tinta2="#b9c3be", tinta3="#8a9690",
        linea="#283230", eje="#3a4744",
        foco="#9085e9", foco_suave="#26234a", mora="#d95926", frio="#3987e5",
        referencia="#dfe6e2", neutro="#6f7b76", medio="#2a3331",
        bien="#0ca30c", aviso="#fab219", serio="#ec835a", critico="#d03b3b"),
}

# Rampas de un solo matiz (magnitud): de casi-superficie al color pleno.
# Se quedan en la mitad cercana a la superficie para que el texto de las celdas
# (siempre en tinta) conserve buen contraste en cualquier celda.
SECUENCIAL = {
    "claro": ["#f6f5fd", "#e9e6fb", "#dcd7f7", "#cdc6f3", "#bdb4ee", "#aba0e9"],
    "oscuro": ["#1a1a2d", "#22203f", "#2b2858", "#363070", "#423c85", "#4f489b"],
}
NEUTRA = {
    "claro": ["#f6f8f5", "#e8ece7", "#d9dfda", "#c9d1cc", "#b9c2bd", "#a9b3ae"],
    "oscuro": ["#192120", "#202a28", "#283331", "#313d3a", "#3b4844", "#46534f"],
}

# Sin "responsive": con el, Dash descarta la altura de cada figura. El ancho se
# reajusta al cambiar la ventana desde assets/scroll.js (Plotly.Plots.resize).
CONFIG_GRAFICO = {"displayModeBar": False}

CONJUNTOS = {"german_credit": "German credit", "taiwan_default": "Taiwan default",
             "bank_marketing": "Bank marketing", "home_credit": "Home Credit"}

GRUPOS = {"tipo_contrato": "Contrato", "tipo_ingreso": "Ingreso", "edad": "Edad",
          "falta_ext_source_1": "EXT_SOURCE_1", "falta_ext_source_3": "EXT_SOURCE_3"}

_NOMBRES_RESPALDO = {"xgboost": "XGBoost", "catboost": "CatBoost", "elar": "ELAR-R (modelo original)",
                     "lightgbm": "LightGBM", "logistica": "Regresión logística", "svm": "SVM (Nystroem RBF)",
                     "random_forest": "Random forest", "arbol": "Árbol de decisión", "knn": "KNN",
                     "naive_bayes": "Naive Bayes"}


@functools.lru_cache(maxsize=1)
def nombres_modelos() -> dict:
    """Nombres legibles: los de la columna ``nombre`` de ``tabla_lideres.csv``."""
    try:
        t = pd.read_csv(RAIZ / "entrega_persona3" / "tabla_lideres.csv", encoding="utf-8-sig")
        nombres = dict(zip(t["modelo"], t["nombre"]))
    except Exception:
        nombres = dict(_NOMBRES_RESPALDO)
    nombres["elar_r"] = nombres.get("elar", "ELAR-R (modelo original)")
    return nombres


def nombre_modelo(clave: str, corto: bool = True) -> str:
    """``'elar'`` -> ``'ELAR-R'`` (corto) o ``'ELAR-R (modelo original)'``."""
    n = nombres_modelos().get(clave, clave)
    return n.split(" (")[0] if corto else n


def es_elar(clave: str) -> bool:
    return str(clave).startswith("elar")


def color_modelo(clave: str, tema: str = "claro") -> str:
    """Foco para ELAR-R, tinta para XGBoost y gris de contexto para el resto."""
    c = PALETA[tema]
    return c["foco"] if es_elar(clave) else (c["referencia"] if clave == "xgboost" else c["neutro"])


def divergente(tema: str, frio: str = "frio", medio: str = "medio") -> list:
    """Escala divergente con punto medio gris. ``frio='foco'`` para 'ELAR-R mejor / peor';
    ``medio='neutro'`` para marcas sueltas, que necesitan contraste con la superficie."""
    c = PALETA[tema]
    return [[0.0, c[frio]], [0.5, c[medio]], [1.0, c["mora"]]]


def _plantilla(tema: str) -> go.layout.Template:
    c = PALETA[tema]
    eje = dict(gridcolor=c["linea"], linecolor=c["eje"], zerolinecolor=c["eje"], zerolinewidth=1,
               ticks="outside", tickcolor=c["eje"], ticklen=4, automargin=True,
               tickfont=dict(size=12, color=c["tinta3"]), title=dict(font=dict(size=12, color=c["tinta3"]), standoff=8))
    return go.layout.Template(layout=dict(
        font=dict(family=FUENTE, size=13, color=c["tinta2"]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[c["foco"], c["mora"], c["referencia"], c["neutro"]],
        margin=dict(l=8, r=16, t=16, b=8),
        xaxis=eje, yaxis=eje,
        hoverlabel=dict(bgcolor=c["superficie"], bordercolor=c["eje"], align="left",
                        font=dict(family=FUENTE, size=13, color=c["tinta"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12, color=c["tinta2"]), itemsizing="constant"),
        # transicion global: los graficos cambian de estado, no parpadean
        transition=dict(duration=500, easing="cubic-in-out"),
        hovermode="closest", dragmode=False, separators=".,",
    ))


def registrar_plantillas() -> None:
    pio.templates["expediente_claro"] = _plantilla("claro")
    pio.templates["expediente_oscuro"] = _plantilla("oscuro")


def plantilla(tema: str) -> str:
    return "expediente_oscuro" if tema == "oscuro" else "expediente_claro"


def pct(x: float, decimales: int = 1) -> str:
    """``0.0807`` -> ``'8.07 %'`` (con espacio de no separacion, para que el signo no salte de linea)."""
    return f"{100 * x:.{decimales}f}\u00a0%"


def tema_valido(tema) -> str:
    return "oscuro" if tema == "oscuro" else "claro"


registrar_plantillas()
