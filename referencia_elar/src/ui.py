"""Piezas de interfaz que comparten las tres paginas (tarjetas KPI, paneles con
titulo-conclusion, sellos y contadores)."""
from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html

from . import theme as th

FIGURA_INICIAL = {"layout": {"paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
                             "xaxis": {"visible": False}, "yaxis": {"visible": False}, "height": 320}}


def contador(valor: float, decimales: int = 0, sufijo: str = "", vivo: bool = False, clase: str = "") -> html.Span:
    """Numero que ``assets/scroll.js`` anima. El texto ya trae el valor final, por si no hay JavaScript."""
    extra = {"data-valor": valor, "data-decimales": decimales, "data-sufijo": sufijo}
    if vivo:
        extra["data-vivo"] = "1"
    return html.Span(f"{valor:,.{decimales}f}{sufijo}", className=f"contador {clase}".strip(), **extra)


def kpi(rotulo: str, valor, nota=None, destacado: bool = False, pildora=None) -> html.Div:
    """Tarjeta de una cifra. ``destacado`` (borde luminoso) se reserva para ELAR-R."""
    return html.Div(className="kpi" + (" destacado" if destacado else ""), children=[
        html.Span(rotulo, className="kpi-rotulo"),
        html.Span(valor, className="kpi-valor"),
        html.Span(pildora, className="pildora") if pildora else None,
        html.Span(nota, className="kpi-nota") if nota else None,
    ])


def panel(id_base: str, clase: str = "", extra=None) -> html.Section:
    """Panel de un grafico: titulo-conclusion, nota con la fuente y la figura.
    Los tres se llenan desde un callback (ids ``<id>-titulo``, ``<id>-nota`` y ``<id>-fig``)."""
    return html.Section(className=f"panel {clase}".strip(), children=[
        html.H3(id=f"{id_base}-titulo"),
        html.P(id=f"{id_base}-nota", className="nota"),
        extra,
        dcc.Graph(id=f"{id_base}-fig", config=th.CONFIG_GRAFICO, figure=FIGURA_INICIAL, responsive=False),
    ])


def sello(texto: str, clase: str = "", icono: str | None = None) -> html.Span:
    return html.Span(className=f"sello {clase}".strip(), children=[
        html.Span(icono, className="sello-icono", **{"aria-hidden": "true"}) if icono else None, texto])


def alerta_error(e: Exception, que: str = "esta sección") -> dbc.Alert:
    """La app nunca se rompe: un fallo se muestra como aviso, con su causa."""
    return dbc.Alert([html.Strong(f"No se pudo mostrar {que}. "), f"{type(e).__name__}: {e}"], color="danger")


def seguro(funcion, que: str = "esta sección"):
    """Ejecuta ``funcion()`` y, si falla, devuelve un aviso en lugar de propagar el error."""
    try:
        return funcion()
    except Exception as e:                      # noqa: BLE001
        return alerta_error(e, que)


def nd(que: str, motivo: str) -> html.Div:
    """Estado compacto de dato no disponible: dice que falta y por que, sin ocupar un panel entero."""
    return html.Div(className="nd", role="note", children=[
        html.Span("N/D", className="nd-sello"),
        html.Div([html.Strong(que), html.Span(" " + motivo)], className="nd-texto")])


def ecuacion(tex: str) -> html.Div:
    r"""Ecuacion en modo display: bloque propio, centrado y con aire.

    Dash dibuja ``$$...$$`` en linea (fracciones pequenas, indices al lado); con
    ``\displaystyle`` dentro de un bloque se ve como una ecuacion de libro."""
    return html.Div(dcc.Markdown("$\\displaystyle " + tex + "$", mathjax=True), className="ecuacion")


def texto_md(md: str) -> dcc.Markdown:
    """Parrafo con matematica en linea (``$...$``)."""
    return dcc.Markdown(md, mathjax=True, className="formula")
