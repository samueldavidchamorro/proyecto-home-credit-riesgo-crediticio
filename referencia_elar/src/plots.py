"""Graficos del dashboard. Cada funcion recibe DataFrames (o diccionarios ya
leidos) y devuelve una figura de Plotly con la plantilla del tema activo.

Convenciones (skill ``dataviz``):

* El titulo-conclusion vive en el HTML del panel, no dentro de la figura, para
  que el texto se ajuste al ancho. Las funciones ``titulo_*`` lo redactan con las
  cifras de la tabla, no a mano.
* ELAR-R en violeta, XGBoost en tinta, el resto en gris. Naranja = mora.
* El AUC se compara con puntos (posicion), no con barras truncadas; las barras
  siempre nacen en cero.
* Cada tooltip dice de que archivo sale el numero.
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import theme as th


def _fig(tema: str, alto: int = 320, **layout) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template=th.plantilla(tema), height=alto, **layout)
    return fig


def figura_vacia(tema: str, mensaje: str, alto: int = 320) -> go.Figure:
    """Figura sin datos, con una explicacion en lugar de un grafico roto."""
    c = th.PALETA[tema]
    fig = _fig(tema, alto, xaxis=dict(visible=False), yaxis=dict(visible=False))
    fig.add_annotation(text=mensaje, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(size=14, color=c["tinta3"]), align="center")
    return fig


def _intervalo(texto) -> tuple:
    try:
        lo, hi = ast.literal_eval(str(texto))
        return float(lo), float(hi)
    except Exception:
        return np.nan, np.nan


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


# =============================================================================
# Tabla de lideres
# =============================================================================
def titulo_forest(lideres: pd.DataFrame) -> str:
    d = lideres.dropna(subset=["elar_menos_modelo"]).copy()
    ic = d["ic95_bca"].map(_intervalo)
    d["lo"], d["hi"] = [a for a, _ in ic], [b for _, b in ic]
    mejores = [th.nombre_modelo(m) for m in d.loc[d["hi"] < 0, "modelo"]]
    empates = [th.nombre_modelo(m) for m in d.loc[(d["lo"] <= 0) & (d["hi"] >= 0), "modelo"]]
    supera = int((d["lo"] > 0).sum())
    return (f"ELAR-R empata con {' y '.join(empates)}; solo {' y '.join(mejores)} lo supera"
            f" y él supera a los otros {supera}")


def forest_diferencias(lideres: pd.DataFrame, tema: str = "claro") -> go.Figure:
    """Diferencia de AUC (ELAR-R menos cada modelo) con su IC 95 % BCa.

    Dos paneles con escalas distintas y rotuladas: las diferencias con los
    modelos de boosting son diez veces menores que con los clasicos y en una
    sola escala no se verian."""
    c = th.PALETA[tema]
    d = lideres.dropna(subset=["elar_menos_modelo"]).copy()
    ic = d["ic95_bca"].map(_intervalo)
    d["lo"], d["hi"] = [a for a, _ in ic], [b for _, b in ic]
    d["nombre"] = d["modelo"].map(th.nombre_modelo)
    d["color"] = np.where(d["lo"] > 0, c["foco"], np.where(d["hi"] < 0, c["referencia"], c["neutro"]))
    d["lectura"] = np.where(d["lo"] > 0, "ELAR-R supera", np.where(d["hi"] < 0, "El modelo supera a ELAR-R", "Empate: el intervalo incluye el cero"))
    cerca = d[d["elar_menos_modelo"].abs() < 0.006]
    lejos = d[d["elar_menos_modelo"].abs() >= 0.006]
    fig = make_subplots(rows=2, cols=1, row_heights=[len(cerca) + 0.8, len(lejos) + 0.8], vertical_spacing=0.2,
                        subplot_titles=("Modelos de boosting (escala ampliada)", "Modelos clásicos"))
    for fila, parte in ((1, cerca), (2, lejos)):
        fig.add_trace(go.Scatter(
            x=parte["elar_menos_modelo"], y=parte["nombre"], mode="markers",
            marker=dict(size=11, color=parte["color"], line=dict(width=2, color=c["superficie"])),
            error_x=dict(type="data", symmetric=False, array=parte["hi"] - parte["elar_menos_modelo"],
                         arrayminus=parte["elar_menos_modelo"] - parte["lo"], color=c["tinta3"], thickness=1.5, width=5),
            customdata=np.stack([parte["ic95_bca"], parte["lectura"]], axis=1),
            hovertemplate="<b>%{y}</b><br>ELAR-R − modelo: %{x:+.4f} de AUC<br>IC 95 % BCa: %{customdata[0]}"
                          "<br>%{customdata[1]}<br>Fuente: tabla_lideres.csv<extra></extra>",
            showlegend=False), row=fila, col=1)
        for _, r in parte.iterrows():
            fig.add_annotation(x=1.0, xref="paper", xanchor="left", xshift=10, y=r["nombre"], yref=f"y{fila if fila > 1 else ''}",
                               text=f"<b>{r['elar_menos_modelo']:+.4f}</b>  {r['ic95_bca']}", showarrow=False,
                               font=dict(size=12, color=c["tinta2"]), align="left")
        fig.add_vline(x=0, line=dict(color=c["tinta3"], width=1, dash="dot"), row=fila, col=1)
        fig.update_yaxes(autorange="reversed", showgrid=False, row=fila, col=1)
    fig.update_xaxes(tickformat="+.3f", range=[-0.0062, 0.0031], row=1, col=1)
    fig.update_xaxes(tickformat="+.2f", range=[-0.008, float(lejos["hi"].max()) * 1.08], row=2, col=1,
                     title_text="ELAR-R − modelo, en AUC fuera de muestra (a la derecha del cero gana ELAR-R)")
    fig.update_layout(template=th.plantilla(tema), height=430, margin=dict(l=8, r=190, t=34, b=8))
    for a in fig.layout.annotations[:2]:                       # titulos de los paneles, a la izquierda
        a.update(x=0, xanchor="left", font=dict(size=12, color=c["tinta3"]))
    return fig


# =============================================================================
# Validacion: conjuntos adicionales, calibracion y robustez
# =============================================================================
def _rangos(matriz: pd.DataFrame) -> pd.DataFrame:
    """Puesto de cada modelo dentro de cada conjunto (1 = mejor AUC)."""
    return matriz.rank(axis=1, ascending=False)


def titulo_auc_conjuntos(matriz: pd.DataFrame) -> str:
    medio = _rangos(matriz).mean().sort_values()
    mejor = medio.index[0]
    gana = [th.CONJUNTOS.get(k, k) for k in matriz.index if matriz.loc[k].idxmax() == mejor]
    return (f"{th.nombre_modelo(mejor)} tiene el mejor rango medio ({medio.iloc[0]:.2f}) "
            f"y es el primero en {' y '.join(gana) if gana else 'ningún conjunto'}")


def heatmap_auc_conjuntos(matriz: pd.DataFrame, tema: str = "claro") -> go.Figure:
    """AUC de los 10 modelos en los 4 conjuntos. El color es el puesto dentro de
    cada conjunto (las escalas de AUC no son comparables entre conjuntos)."""
    c = th.PALETA[tema]
    rangos = _rangos(matriz)
    orden = rangos.mean().sort_values().index
    z, auc = rangos[orden].T, matriz[orden].T
    mejor = auc.eq(auc.max())
    texto = auc.map(lambda v: f"{v:.4f}").where(~mejor, auc.map(lambda v: f"<b>{v:.4f}</b>"))
    fig = _fig(tema, 400, margin=dict(l=8, r=92, t=30, b=8))
    fig.add_trace(go.Heatmap(
        z=z.to_numpy(), x=[th.CONJUNTOS.get(k, k) for k in z.columns], y=[th.nombre_modelo(m) for m in z.index],
        text=texto.to_numpy(), texttemplate="%{text}", textfont=dict(size=12, color=c["tinta"]),
        colorscale=[[i / 5, col] for i, col in enumerate(reversed(th.SECUENCIAL[tema]))],
        zmin=1, zmax=len(orden), showscale=False, xgap=2, ygap=2,
        hovertemplate="<b>%{y}</b> en %{x}<br>AUC: %{text}<br>Puesto: %{z:.0f} de " + str(len(orden))
                      + "<br>Fuente: matriz_auc_conjuntos.csv<extra></extra>"))
    for m in orden:
        fig.add_annotation(x=1.0, xref="paper", xanchor="left", xshift=12, y=th.nombre_modelo(m), showarrow=False,
                           text=f"<b>{rangos[m].mean():.2f}</b>" if th.es_elar(m) else f"{rangos[m].mean():.2f}",
                           font=dict(size=12, color=c["foco"] if th.es_elar(m) else c["tinta2"]))
    fig.add_annotation(x=1.0, xref="paper", xanchor="left", xshift=12, y=1.0, yref="paper", yanchor="bottom",
                       text="Rango medio", showarrow=False, font=dict(size=11, color=c["tinta3"]))
    fig.update_xaxes(side="top", showgrid=False, ticks="")
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="")
    return fig


def heatmap_pvalores(pruebas: pd.DataFrame, posthoc: pd.DataFrame, tema: str = "claro") -> go.Figure:
    """Significancia de ELAR-R frente a cada modelo: por conjunto (Wilcoxon con
    Holm) y entre los 4 conjuntos (post hoc de Friedman con Holm). El color dice
    hacia que lado va la diferencia; la intensidad, que tan pequeno es p."""
    orden = [m for m in th.nombres_modelos() if m in set(pruebas["benchmark"])]
    cols = [k for k in th.CONJUNTOS if k in set(pruebas["conjunto"])]
    z, texto, extra = [], [], []
    for m in orden:
        fz, ft, fe = [], [], []
        for k in cols:
            r = pruebas[(pruebas["conjunto"] == k) & (pruebas["benchmark"] == m)]
            if r.empty:
                fz.append(None), ft.append(""), fe.append("")
                continue
            r = r.iloc[0]
            signo = 1 if r["dif_media"] < 0 else -1               # +1 = ELAR-R peor (naranja)
            fz.append(signo * min(-np.log10(max(r["p_wilcoxon_holm"], 1e-12)), 3.0))
            ft.append(_p(r["p_wilcoxon_holm"]) + ("*" if r["p_wilcoxon_holm"] < 0.05 else ""))
            fe.append(f"ELAR-R − modelo: {r['dif_media']:+.4f} ({'peor' if signo > 0 else 'mejor'})"
                      f"<br>t corregida de Nadeau-Bengio con Holm: p = {_p(r['p_nb_holm'])}"
                      f"<br>DeLong por repetición: {int(r['delong_rep_sig_favor_elar'])} a favor y "
                      f"{int(r['delong_rep_sig_contra_elar'])} en contra, de 5<br>Fuente: pruebas_por_conjunto.csv")
        r = posthoc[posthoc["modelo"] == m]
        if not r.empty:
            r = r.iloc[0]
            signo = 1 if r["rango_elar"] > r["rango_modelo"] else -1
            fz.append(signo * min(-np.log10(max(r["p_holm"], 1e-12)), 3.0))
            ft.append(_p(r["p_holm"]) + ("*" if r["p_holm"] < 0.05 else ""))
            fe.append(f"Rango medio: ELAR-R {r['rango_elar']:.2f}, modelo {r['rango_modelo']:.2f}"
                      "<br>Fuente: posthoc_entre_conjuntos.csv")
        z.append(fz), texto.append(ft), extra.append(fe)
    x = [th.CONJUNTOS[k] for k in cols] + ["Los 4 conjuntos"]
    fig = _fig(tema, 380, margin=dict(l=8, r=16, t=30, b=8))
    fig.add_trace(go.Heatmap(
        z=z, x=x, y=[th.nombre_modelo(m) for m in orden], text=texto, customdata=extra, texttemplate="%{text}",
        textfont=dict(size=12), colorscale=th.divergente(tema, "foco"), zmin=-3, zmax=3, zmid=0, showscale=False,
        xgap=2, ygap=2, hoverongaps=False,
        hovertemplate="<b>ELAR-R frente a %{y}</b>, %{x}<br>p ajustado por Holm: %{text}<br>%{customdata}<extra></extra>"))
    fig.update_xaxes(side="top", showgrid=False, ticks="")
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="")
    return fig


def confiabilidad(curvas: pd.DataFrame, modelo: str, tema: str = "claro") -> go.Figure:
    """Diagrama de confiabilidad: probabilidad predicha frente a frecuencia observada."""
    c = th.PALETA[tema]
    d = curvas[curvas["modelo"] == modelo]
    tope = float(max(d["p_media"].max(), d["frecuencia"].max(), 0.1)) * 1.06
    fig = _fig(tema, 340, xaxis=dict(title="Probabilidad predicha (media del tramo)", range=[0, tope], tickformat=".0%"),
               yaxis=dict(title="Frecuencia observada de mora", range=[0, tope], tickformat=".0%"))
    fig.add_trace(go.Scatter(x=[0, tope], y=[0, tope], mode="lines", name="Calibración perfecta",
                             line=dict(color=c["tinta3"], width=1, dash="dot"), hoverinfo="skip"))
    estilos = {"crudo": ("Sin calibrar", c["neutro"], "dash"),
               "isotonica": ("Isotónica", c["foco"] if th.es_elar(modelo) else c["referencia"], "solid")}
    for variante, (nombre, color, trazo) in estilos.items():
        v = d[d["variante"] == variante].sort_values("p_media")
        if v.empty:
            continue
        fig.add_trace(go.Scatter(
            x=v["p_media"], y=v["frecuencia"], mode="lines+markers", name=nombre, customdata=v["n"],
            line=dict(color=color, width=2, dash=trazo), marker=dict(size=8, color=color, line=dict(width=2, color=c["superficie"])),
            hovertemplate=f"<b>{nombre}</b><br>Predicha: %{{x:.1%}}<br>Observada: %{{y:.1%}}<br>n = %{{customdata:,}}"
                          "<br>Fuente: curvas_calibracion.csv<extra></extra>"))
    return fig


def titulo_ece(cal: pd.DataFrame) -> str:
    t = cal.pivot(index="modelo", columns="variante", values="ece")
    peores = t["crudo"].dropna().sort_values(ascending=False).head(3)
    return (f"Sin calibrar, {', '.join(th.nombre_modelo(m) for m in peores.index)} se desvían "
            f"entre {peores.min():.2f} y {peores.max():.2f}; con la isotónica todos quedan bajo {t['isotonica'].max():.3f}")


def ece_antes_despues(cal: pd.DataFrame, tema: str = "claro") -> go.Figure:
    """Error de calibracion esperado (ECE): crudo frente a isotonico, por modelo.
    Eje logaritmico rotulado: los valores van de 0.001 a 0.32."""
    c = th.PALETA[tema]
    t = cal.pivot(index="modelo", columns="variante", values="ece")
    orden = [m for m in th.nombres_modelos() if m in t.index]
    t = t.loc[orden]
    y = [th.nombre_modelo(m) for m in orden]
    fig = _fig(tema, 360, xaxis=dict(type="log", title="ECE en la prueba, 15 tramos (escala logarítmica; menos es mejor)",
                                     tickvals=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3], ticktext=["0.001", "0.003", "0.01", "0.03", "0.1", "0.3"],
                                     range=[np.log10(0.0007), np.log10(0.5)]),
               yaxis=dict(autorange="reversed", showgrid=False))
    xs, ys = [], []
    for nombre, (m, r) in zip(y, t.iterrows()):
        if pd.notna(r.get("crudo")):
            xs += [r["crudo"], r["isotonica"], None]
            ys += [nombre, nombre, None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=c["eje"], width=2), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=t["crudo"], y=y, mode="markers", name="Sin calibrar",
                             marker=dict(size=10, color=c["superficie"], line=dict(width=2, color=c["neutro"])),
                             hovertemplate="<b>%{y}</b><br>ECE sin calibrar: %{x:.4f}<br>Fuente: calibracion.csv<extra></extra>"))
    fig.add_trace(go.Scatter(x=t["isotonica"], y=y, mode="markers", name="Isotónica",
                             marker=dict(size=11, color=[th.color_modelo(m, tema) for m in orden], line=dict(width=2, color=c["superficie"])),
                             hovertemplate="<b>%{y}</b><br>ECE con isotónica: %{x:.4f}<br>Fuente: calibracion.csv<extra></extra>"))
    return fig


def titulo_conformal(conf: pd.DataFrame) -> str:
    return (f"La cobertura real va de {th.pct(conf['cobertura'].min())} a {th.pct(conf['cobertura'].max())} frente al "
            f"{th.pct(conf['nominal'].iloc[0], 0)} nominal, y entre {th.pct(conf['dobles'].min(), 0)} y {th.pct(conf['dobles'].max(), 0)} "
            "de los casos quedan como inciertos")


def conformal(conf: pd.DataFrame, tema: str = "claro") -> go.Figure:
    """Prediccion conforme al 90 %: cobertura empirica y proporcion de casos con las dos clases."""
    c = th.PALETA[tema]
    orden = [m for m in th.nombres_modelos() if m in set(conf["modelo"])]
    d = conf.set_index("modelo").loc[orden]
    y = [th.nombre_modelo(m) for m in orden]
    colores = [th.color_modelo(m, tema) for m in orden]
    nominal = float(d["nominal"].iloc[0])
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.08, column_widths=[0.45, 0.55],
                        subplot_titles=(f"Cobertura en la prueba (línea: {th.pct(nominal, 0)})", "Casos inciertos"))
    fig.add_trace(go.Scatter(
        x=d["cobertura"], y=y, mode="markers", showlegend=False,
        marker=dict(size=11, color=colores, line=dict(width=2, color=c["superficie"])),
        customdata=np.stack([d["cobertura_clase1"], d["cobertura_clase0"]], axis=1),
        hovertemplate="<b>%{y}</b><br>Cobertura: %{x:.1%}<br>Entre quienes incumplen: %{customdata[0]:.1%}"
                      "<br>Entre quienes pagan: %{customdata[1]:.1%}<br>Fuente: conformal.csv<extra></extra>"), row=1, col=1)
    fig.add_vline(x=nominal, line=dict(color=c["tinta3"], width=1, dash="dot"), row=1, col=1)
    fig.add_trace(go.Bar(
        x=d["dobles"], y=y, orientation="h", showlegend=False, marker=dict(color=colores, cornerradius=4),
        text=[th.pct(v, 0) for v in d["dobles"]], textposition="outside", cliponaxis=False, textfont=dict(size=11, color=c["tinta2"]),
        hovertemplate="<b>%{y}</b><br>Casos inciertos: %{x:.1%}<br>Fuente: conformal.csv<extra></extra>"), row=1, col=2)
    fig.update_xaxes(tickformat=".0%", range=[0.86, 1.005], row=1, col=1)
    fig.update_xaxes(tickformat=".0%", range=[0, 1.0], row=1, col=2)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=6)
    fig.update_layout(template=th.plantilla(tema), height=380, bargap=0.38, margin=dict(l=8, r=28, t=40, b=8))
    for a in fig.layout.annotations[:2]:
        a.update(font=dict(size=12, color=c["tinta3"]))
    return fig


def titulo_robustez(rob: pd.DataFrame) -> str:
    r = rob.set_index("modelo")
    veces = r.loc["elar", "seg_ajuste_60k"] / r.loc["xgboost", "seg_ajuste_60k"]
    return (f"Entre los cuatro modelos de mayor AUC, ELAR-R es el más estable "
            f"(desviación entre semillas {r.loc['elar', 'semillas_de']:.4f}) y tarda {veces:.1f} veces lo que XGBoost")


def robustez(rob: pd.DataFrame, tema: str = "claro") -> go.Figure:
    """Cuatro medidas de robustez, cada una con su propio eje desde cero."""
    c = th.PALETA[tema]
    orden = [m for m in th.nombres_modelos() if m in set(rob["modelo"])]
    r = rob.set_index("modelo").loc[orden]
    y = [th.nombre_modelo(m) for m in orden]
    colores = [th.color_modelo(m, tema) for m in orden]
    medidas = [("semillas_de", 1, "Desviación entre 10 semillas", ".4f"),
               ("ruido_etiquetas_invertidas_0.1", -1, "AUC perdido con 10 % de etiquetas invertidas", ".4f"),
               ("ruido_sigma_entradas_0.5", -1, "AUC perdido con ruido σ = 0.5", ".4f"),
               ("seg_ajuste_60k", 1, "Segundos de ajuste (60 mil filas)", ",.0f")]
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.035, subplot_titles=[m[2] for m in medidas])
    for i, (col, signo, titulo, fmt) in enumerate(medidas, start=1):
        x = signo * r[col]
        fig.add_trace(go.Bar(
            x=x, y=y, orientation="h", marker=dict(color=colores, cornerradius=4, line=dict(width=0)),
            text=[("" if pd.isna(v) else format(v, fmt)) for v in x], textposition="outside", cliponaxis=False,
            textfont=dict(size=11, color=c["tinta2"]),
            hovertemplate=f"<b>%{{y}}</b><br>{titulo}: %{{x:{fmt}}}<br>Fuente: robustez_resumen.csv<extra></extra>",
            showlegend=False), row=1, col=i)
        tope = float(np.nanmax(np.abs(x)))
        fig.update_xaxes(range=[min(0.0, float(np.nanmin(x)) * 1.6), tope * 1.38], showticklabels=False, showgrid=False,
                         ticks="", zeroline=True, row=1, col=i)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", ticklabelstandoff=8)
    fig.update_layout(template=th.plantilla(tema), height=390, bargap=0.38, margin=dict(l=8, r=28, t=40, b=8))
    for a in fig.layout.annotations:
        a.update(font=dict(size=11.5, color=c["tinta3"]), xanchor="left", x=a.x - 0.11, align="left")
    return fig


# =============================================================================
# EDA
# =============================================================================
def dumbbell_subgrupos(err: pd.DataFrame, activos: set | None = None, tema: str = "claro") -> go.Figure:
    """AUC de ELAR-R y de XGBoost en cada subgrupo de la prueba. ``activos`` son
    los pares (grupo, nivel) que coinciden con los filtros; el resto se atenua."""
    c = th.PALETA[tema]
    d = err.copy()
    d["etiqueta"] = d["grupo"].map(th.GRUPOS).fillna(d["grupo"]) + ": " + d["nivel"].astype(str)
    d["activo"] = [(g, n) in activos for g, n in zip(d["grupo"], d["nivel"])] if activos else True
    d["sig"] = np.where(d["delong_p_holm"] < 0.05, "diferencia significativa", "diferencia no significativa")
    fig = _fig(tema, 30 * len(d) + 70, margin=dict(l=8, r=16, t=34, b=8),
               xaxis=dict(title="AUC en la prueba", tickformat=".2f"),
               yaxis=dict(autorange="reversed", showgrid=False, categoryorder="array", categoryarray=list(d["etiqueta"])))
    for activo, opacidad in ((True, 1.0), (False, 0.28)):
        p = d[d["activo"] == activo]
        if p.empty:
            continue
        xs, ys = [], []
        for _, r in p.iterrows():
            xs += [r["auc_elar"], r["auc_xgboost"], None]
            ys += [r["etiqueta"], r["etiqueta"], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=c["eje"], width=2), opacity=opacidad,
                                 hoverinfo="skip", showlegend=False))
        datos = np.stack([p["n"], p["tasa_mora"], p["dif_elar_menos_xgb"], p["delong_p_holm"].map(_p), p["sig"]], axis=1)
        for col, clave, nombre in (("auc_xgboost", "xgboost", "XGBoost"), ("auc_elar", "elar", "ELAR-R")):
            fig.add_trace(go.Scatter(
                x=p[col], y=p["etiqueta"], mode="markers", name=nombre, opacity=opacidad, showlegend=bool(activo),
                marker=dict(size=11, color=th.color_modelo(clave, tema), line=dict(width=2, color=c["superficie"])),
                customdata=datos,
                hovertemplate=f"<b>%{{y}}</b><br>{nombre}: AUC %{{x:.4f}}<br>n = %{{customdata[0]:,}}, mora %{{customdata[1]:.1%}}"
                              "<br>ELAR-R − XGBoost: %{customdata[2]:+.4f}<br>DeLong con Holm: p = %{customdata[3]} (%{customdata[4]})"
                              "<br>Fuente: errores_subgrupo.csv<extra></extra>"))
    return fig


def histograma_target(h: pd.DataFrame, info: dict, tema: str = "claro") -> go.Figure:
    """Distribucion de una variable entre quienes pagan y quienes incumplen, como
    porcentaje de cada grupo (los grupos son de tamano muy distinto)."""
    c = th.PALETA[tema]
    bordes = np.asarray(info["bordes"], float) * info.get("factor", 1.0)
    centros = (bordes[:-1] + bordes[1:]) / 2
    orden = np.argsort(centros)
    eje = info["etiqueta"] + (f" ({info['unidad']})" if info.get("unidad") else "")
    fig = _fig(tema, 320, hovermode="x unified", xaxis=dict(title=eje),
               yaxis=dict(title="% de cada grupo", ticksuffix=" %", rangemode="tozero"))
    for target, nombre, color, relleno in ((0, "Paga", c["neutro"], True), (1, "Incumple", c["mora"], False)):
        n = h[h["target"] == target].set_index("bin")["n"].reindex(range(len(centros)), fill_value=0).to_numpy()
        total = max(int(n.sum()), 1)
        fig.add_trace(go.Scatter(
            x=centros[orden], y=(100 * n / total)[orden], mode="lines", name=f"{nombre} (n = {total:,})", line_shape="hvh",
            line=dict(color=color, width=2), fill="tozeroy" if relleno else None,
            fillcolor="rgba(136,147,155,0.22)" if relleno else None, customdata=n[orden],
            hovertemplate=f"{nombre}: %{{y:.1f}} % (%{{customdata:,}} solicitudes)<extra></extra>"))
    return fig


def tasa_mora_categorias(t: pd.DataFrame, tasa_global: float, tema: str = "claro") -> go.Figure:
    """Tasa de mora por nivel de una variable categorica, ordenada de mayor a menor."""
    c = th.PALETA[tema]
    d = t.assign(tasa=100 * t["n_mora"] / t["n"].clip(lower=1)).sort_values("tasa", ascending=False)
    fig = _fig(tema, max(240, 30 * len(d) + 70), bargap=0.36,
               xaxis=dict(title="Tasa de mora", ticksuffix=" %", rangemode="tozero"), yaxis=dict(autorange="reversed", showgrid=False))
    fig.add_trace(go.Bar(
        x=d["tasa"], y=d["nivel"], orientation="h", marker=dict(color=c["mora"], cornerradius=4),
        text=[f"{v:.1f} %" for v in d["tasa"]], textposition="outside", cliponaxis=False, textfont=dict(size=11, color=c["tinta2"]),
        customdata=np.stack([d["n"], d["n_mora"]], axis=1), showlegend=False,
        hovertemplate="<b>%{y}</b><br>Mora: %{x:.2f} %<br>%{customdata[1]:,} de %{customdata[0]:,} solicitudes"
                      "<br>Fuente: dashboard_data/eda_categorias.csv<extra></extra>"))
    fig.add_vline(x=100 * tasa_global, line=dict(color=c["tinta3"], width=1, dash="dot"),
                  annotation_text=f"Selección: {100 * tasa_global:.1f} %", annotation_position="top",
                  annotation_font=dict(size=11, color=c["tinta3"]))
    fig.update_xaxes(range=[0, float(max(d["tasa"].max(), 100 * tasa_global)) * 1.22])
    return fig


def faltantes(f: pd.DataFrame, tema: str = "claro", fuente: str = "dashboard_data/eda_faltantes.csv") -> go.Figure:
    """Porcentaje de valores faltantes de las variables con mas huecos."""
    c = th.PALETA[tema]
    d = f.sort_values("pct", ascending=False).head(12)
    corto = [v if len(v) <= 30 else v[:29] + "…" for v in d["variable"]]
    fig = _fig(tema, max(240, 26 * len(d) + 70), bargap=0.36,
               xaxis=dict(title="Valores faltantes", ticksuffix=" %", range=[0, 108]), yaxis=dict(autorange="reversed", showgrid=False))
    fig.add_trace(go.Bar(
        x=d["pct"], y=corto, orientation="h", marker=dict(color=c["referencia"], cornerradius=4), customdata=d["variable"],
        text=[f"{v:.0f} %" for v in d["pct"]], textposition="outside", cliponaxis=False, textfont=dict(size=11, color=c["tinta2"]),
        showlegend=False, hovertemplate=f"<b>%{{customdata}}</b><br>Faltantes: %{{x:.1f}} %<br>Fuente: {fuente}<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=c["tinta3"], width=1, dash="dot"), annotation_text="50 %",
                  annotation_position="top", annotation_font=dict(size=11, color=c["tinta3"]))
    return fig


def correlaciones(corr: pd.DataFrame, etiquetas: dict | None = None, tema: str = "claro") -> go.Figure:
    """Correlacion de Spearman entre las variables principales y la mora."""
    nombres = [(etiquetas or {}).get(k, k) for k in corr.index]
    fig = _fig(tema, 30 * len(corr) + 150, margin=dict(l=8, r=16, t=16, b=8))
    fig.add_trace(go.Heatmap(
        z=corr.to_numpy(), x=nombres, y=nombres, text=corr.round(2).to_numpy(), texttemplate="%{text:.2f}",
        textfont=dict(size=11), colorscale=th.divergente(tema), zmin=-1, zmax=1, zmid=0, showscale=False, xgap=2, ygap=2,
        hovertemplate="<b>%{y}</b> con <b>%{x}</b><br>Spearman: %{z:.3f}<br>Fuente: dashboard_data/eda_correlaciones.csv<extra></extra>"))
    fig.update_xaxes(showgrid=False, ticks="", tickangle=-40)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="")
    return fig


# =============================================================================
# Modelos servidos: ROC, PR, confusion y SHAP
# =============================================================================
def _curvas(curvas: dict, tema: str, x: str, y: str, medida: str, ejes: tuple) -> go.Figure:
    c = th.PALETA[tema]
    fig = _fig(tema, 360, xaxis=dict(title=ejes[0], range=[0, 1], tickformat=".0%"),
               yaxis=dict(title=ejes[1], range=[0, 1.02], tickformat=".0%"))
    orden = sorted(curvas, key=lambda m: (th.es_elar(m), m == "xgboost"))      # ELAR-R y XGBoost se dibujan encima
    for m in orden:
        v = curvas[m]
        destacado = th.es_elar(m) or m == "xgboost"
        fig.add_trace(go.Scatter(
            x=v[x], y=v[y], mode="lines", name=f"{th.nombre_modelo(m)} ({v[medida]:.3f})",
            line=dict(color=th.color_modelo(m, tema), width=2.5 if destacado else 1.5), opacity=1.0 if destacado else 0.75,
            hovertemplate=f"<b>{th.nombre_modelo(m)}</b><br>{ejes[0]}: %{{x:.1%}}<br>{ejes[1]}: %{{y:.1%}}"
                          f"<br>n = {v['n']:,}<br>Fuente: dashboard_data/curvas.json<extra></extra>"))
    fig.update_layout(legend=dict(orientation="v", x=1.0, xanchor="right", y=0.02, yanchor="bottom", traceorder="reversed",
                                  bgcolor=c["superficie"]))
    return fig


def curvas_roc(curvas: dict, tema: str = "claro") -> go.Figure:
    fig = _curvas(curvas, tema, "fpr", "tpr", "auc", ("Falsos positivos", "Verdaderos positivos"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=th.PALETA[tema]["tinta3"], width=1, dash="dot"),
                             hoverinfo="skip", showlegend=False))
    return fig


def curvas_pr(curvas: dict, tema: str = "claro") -> go.Figure:
    fig = _curvas(curvas, tema, "recall", "precision", "ap", ("Recall", "Precisión"))
    fig.update_layout(legend=dict(y=0.98, yanchor="top"))
    return fig


def matriz_confusion(v: dict, tema: str = "claro", coste_fn: int = 10) -> go.Figure:
    """Matriz de confusion con el umbral de coste (un falso negativo pesa ``coste_fn`` falsos positivos)."""
    k = v["confusion"]
    z = np.array([[k["tn"], k["fp"]], [k["fn"], k["tp"]]], float)
    pct = 100 * z / z.sum(axis=1, keepdims=True)
    nombres = [["Aprobado y pagó", "Rechazado y habría pagado (falso positivo)"],
               ["Aprobado e incumplió (falso negativo)", "Rechazado e incumplió"]]
    texto = [[f"<b>{int(z[i, j]):,}</b><br>{pct[i, j]:.1f} %" for j in range(2)] for i in range(2)]
    fig = _fig(tema, 300, margin=dict(l=8, r=16, t=30, b=8))
    fig.add_trace(go.Heatmap(
        z=pct, x=["Predice que paga", "Predice que incumple"], y=["Pagó", "Incumplió"], text=texto, customdata=nombres,
        texttemplate="%{text}", textfont=dict(size=14, color=th.PALETA[tema]["tinta"]), zmin=0, zmax=100, showscale=False,
        xgap=2, ygap=2,
        colorscale=[[i / 5, col] for i, col in enumerate(th.NEUTRA[tema])],
        hovertemplate="<b>%{customdata}</b><br>%{z:.1f} % de su fila<br>Fuente: dashboard_data/curvas.json<extra></extra>"))
    fig.update_xaxes(side="top", showgrid=False, ticks="")
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="")
    return fig


def cascada_shap(items: list, base: float, escala: str, tema: str = "claro", fuente: str = "") -> go.Figure:
    """Cascada horizontal desde el valor base hasta la prediccion del modelo.

    ``items`` es una lista de pares (etiqueta, contribucion). Naranja sube el
    riesgo y azul lo baja. Las barras nacen en el valor base (linea punteada),
    no en cero: en escala logit el cero no significa nada."""
    c = th.PALETA[tema]
    aportes = [v for _, v in items]
    total = base + sum(aportes)
    acumulado = base + np.cumsum([0.0] + aportes)
    lo, hi = float(acumulado.min()), float(acumulado.max())
    margen = 0.2 * max(hi - lo, 1e-6)
    etiquetas = [e for e, _ in items] + ["Predicción del modelo"]
    fig = _fig(tema, 34 * len(etiquetas) + 96, margin=dict(l=8, r=24, t=30, b=8), showlegend=False,
               xaxis=dict(title=f"Escala {escala}", range=[lo - margen, hi + margen], zeroline=False),
               yaxis=dict(autorange="reversed", showgrid=False))
    fig.add_trace(go.Waterfall(
        orientation="h", base=base, measure=["relative"] * len(items) + ["total"], y=etiquetas, x=aportes + [0.0],
        text=[f"{v:+.3f}" for v in aportes] + [f"{total:+.3f}"], textposition="outside", cliponaxis=False,
        textfont=dict(size=11.5, color=c["tinta2"]), connector=dict(line=dict(color=c["eje"], width=1)),
        increasing=dict(marker=dict(color=c["mora"])), decreasing=dict(marker=dict(color=c["frio"])),
        totals=dict(marker=dict(color=c["referencia"])),
        hovertemplate="<b>%{y}</b><br>%{text} en escala " + escala + (f"<br>{fuente}" if fuente else "") + "<extra></extra>"))
    fig.add_vline(x=base, line=dict(color=c["tinta3"], width=1, dash="dot"), annotation_text=f"Valor base {base:+.3f}",
                  annotation_position="top", annotation_font=dict(size=11, color=c["tinta3"]))
    return fig


def shap_global(sg: dict, tema: str = "claro", n_top: int = 12) -> go.Figure:
    """Enjambre agregado: una marca por veintil del valor de cada variable, en la
    posicion de su SHAP medio. El color va del valor bajo (azul) al alto (naranja)."""
    c = th.PALETA[tema]
    variables = sg["variables"][:n_top]
    fig = _fig(tema, 34 * len(variables) + 90, margin=dict(l=8, r=84, t=16, b=8),
               xaxis=dict(title=f"SHAP medio en escala {sg.get('escala', 'logit')} (a la derecha sube el riesgo)"),
               yaxis=dict(tickvals=list(range(len(variables))), ticktext=[v["etiqueta"] for v in variables],
                          autorange="reversed", showgrid=False, range=[-0.6, len(variables) - 0.4]),
               showlegend=False)
    xs, ys, cs, tx = [], [], [], []
    for i, v in enumerate(variables):
        if v["tipo"] == "numerica":
            for p in v["puntos"]:
                xs.append(p["phi"]), ys.append(i + (p["q"] - 0.5) * 0.56), cs.append(p["q"])
                tx.append(f"<b>{v['etiqueta']}</b><br>Valor típico del tramo: {p['x']:,.3g}<br>SHAP medio: {p['phi']:+.3f}"
                          f"<br>80 % central: {p['p10']:+.3f} a {p['p90']:+.3f}")
        else:
            for j, p in enumerate(v["puntos"]):
                fig.add_trace(go.Scatter(
                    x=[p["phi"]], y=[i + (j / max(len(v["puntos"]) - 1, 1) - 0.5) * 0.56], mode="markers",
                    marker=dict(size=9, color=c["superficie"], line=dict(width=2, color=c["neutro"])),
                    hovertemplate=f"<b>{v['etiqueta']}</b>: {p['nivel']}<br>SHAP medio: {p['phi']:+.3f}<br>n = {p['n']:,}<extra></extra>"))
        fig.add_annotation(x=1.0, xref="paper", xanchor="left", xshift=10, y=i, showarrow=False,
                           text=f"{v['media_abs']:.3f}", font=dict(size=12, color=c["tinta2"]))
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers", text=tx, hovertemplate="%{text}<extra></extra>",
        marker=dict(size=9, color=cs, colorscale=th.divergente(tema, medio="neutro"), cmin=0, cmax=1,
                    line=dict(width=1, color=c["superficie"]))))
    fig.add_annotation(x=1.0, xref="paper", xanchor="left", xshift=10, y=1.0, yref="paper", yanchor="bottom",
                       text="Media |SHAP|", showarrow=False, font=dict(size=11, color=c["tinta3"]))
    fig.add_vline(x=0, line=dict(color=c["tinta3"], width=1, dash="dot"))
    return fig


# =============================================================================
# Rediseno por rubrica: importancia del EDA, sobreajuste y diferencia critica
# =============================================================================
def importancia_variables(sg: dict, n_top: int = 8, tema: str = "claro") -> go.Figure:
    """Barras de |SHAP| medio de XGBoost: el criterio con que el EDA elige sus variables."""
    c = th.PALETA[tema]
    v = sg["variables"][:n_top]
    fig = _fig(tema, 30 * len(v) + 80, bargap=0.34, showlegend=False, margin=dict(l=8, r=40, t=10, b=8),
               xaxis=dict(title="Media de |SHAP| en escala logit", rangemode="tozero"),
               yaxis=dict(autorange="reversed", showgrid=False))
    fig.add_trace(go.Bar(
        x=[x["media_abs"] for x in v], y=[f"{k + 1}. {x['etiqueta']}" for k, x in enumerate(v)], orientation="h",
        marker=dict(color=c["referencia"], cornerradius=4), text=[f"{x['media_abs']:.3f}" for x in v],
        textposition="outside", cliponaxis=False, textfont=dict(size=11, color=c["tinta2"]),
        customdata=[x["variable"] for x in v],
        hovertemplate="<b>%{y}</b><br>Columna: %{customdata}<br>Media |SHAP|: %{x:.4f}"
                      "<br>Fuente: dashboard_data/shap_global.json<extra></extra>"))
    return fig


def degradacion(dist: pd.DataFrame, tema: str = "claro") -> go.Figure:
    """Diagnostico de sobreajuste: AUC de la validacion externa (media de pliegues, con su
    desviacion) frente al AUC en la prueba, que no participo en ninguna decision."""
    c = th.PALETA[tema]
    d = dist.sort_values("auc_prueba", ascending=True).copy()
    d["nombre"] = d["modelo"].map(th.nombre_modelo)
    fig = _fig(tema, 30 * len(d) + 90, margin=dict(l=8, r=16, t=34, b=8),
               xaxis=dict(title="AUC", tickformat=".2f"), yaxis=dict(showgrid=False, categoryorder="array",
                                                                   categoryarray=list(d["nombre"])))
    xs, ys = [], []
    for _, r in d.iterrows():
        xs += [r["auc_externo_media"], r["auc_prueba"], None]
        ys += [r["nombre"], r["nombre"], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=c["eje"], width=2), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=d["auc_externo_media"], y=d["nombre"], mode="markers", name="Validación externa (media ± DE de 5 pliegues)",
        marker=dict(size=10, color=c["superficie"], line=dict(width=2, color=c["neutro"])),
        error_x=dict(type="data", array=d["auc_externo_de"], color=c["neutro"], thickness=1.2, width=4),
        customdata=d["auc_externo_de"],
        hovertemplate="<b>%{y}</b><br>Validación externa: %{x:.4f} ± %{customdata:.4f}<br>Fuente: distribucion.csv<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=d["auc_prueba"], y=d["nombre"], mode="markers", name="Prueba (61,503 solicitudes, abierta una vez)",
        marker=dict(size=11, color=[th.color_modelo(m, tema) for m in d["modelo"]], line=dict(width=2, color=c["superficie"])),
        customdata=d["degradacion"],
        hovertemplate="<b>%{y}</b><br>Prueba: %{x:.4f}<br>Prueba − validación: %{customdata:+.4f}"
                      "<br>Fuente: distribucion.csv<extra></extra>"))
    return fig


def diagrama_cd(matriz: pd.DataFrame, cd: float, tema: str = "claro") -> go.Figure:
    """Diagrama de diferencia critica (Demsar, 2006) dibujado con los rangos medios de
    ``matriz_auc_conjuntos.csv``. Una barra une modelos cuya diferencia de rango medio
    es menor que la diferencia critica de Nemenyi: no se distinguen entre si."""
    c = th.PALETA[tema]
    rangos = _rangos(matriz).mean().sort_values()
    k = len(rangos)
    nombres = [th.nombre_modelo(m) for m in rangos.index]
    # grupos maximos de modelos no separables (cada grupo empieza en i y llega hasta el ultimo j con r_j - r_i < cd)
    grupos = []
    for i in range(k):
        j = max(jj for jj in range(i, k) if rangos.iloc[jj] - rangos.iloc[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in grupos):
            grupos.append((i, j))
    alto = 120 + 26 * k
    fig = _fig(tema, alto, showlegend=False, margin=dict(l=8, r=8, t=40, b=8),
               xaxis=dict(range=[0.4, k + 0.6], side="top", dtick=1, title="Rango medio en los 4 conjuntos (1 = mejor)",
                          showgrid=False, zeroline=False),
               yaxis=dict(visible=False, range=[k + 0.8, -0.6 - 0.45 * len(grupos)]))
    for n, (a, b) in enumerate(grupos):
        y = -0.35 - 0.42 * n
        fig.add_trace(go.Scatter(x=[rangos.iloc[a] - 0.05, rangos.iloc[b] + 0.05], y=[y, y], mode="lines",
                                 line=dict(color=c["tinta2"], width=5), hoverinfo="skip"))
    for i, (m, r) in enumerate(rangos.items()):
        color = th.color_modelo(m, tema)
        fig.add_trace(go.Scatter(x=[r, r], y=[0, i + 0.6], mode="lines", line=dict(color=c["eje"], width=1), hoverinfo="skip"))
        derecha = r > (k + 1) / 2                         # en la mitad derecha la etiqueta va a la izquierda del punto
        fig.add_trace(go.Scatter(
            x=[r], y=[i + 0.6], mode="markers+text", cliponaxis=False,
            text=[f"{nombres[i]} ({r:.2f})  " if derecha else f"  {nombres[i]} ({r:.2f})"],
            textposition="middle left" if derecha else "middle right",
            textfont=dict(size=12.5, color=c["tinta"] if th.es_elar(m) else c["tinta2"]),
            marker=dict(size=10, color=color, line=dict(width=2, color=c["superficie"])),
            hovertemplate=f"<b>{nombres[i]}</b><br>Rango medio: {r:.2f}<br>Fuente: matriz_auc_conjuntos.csv<extra></extra>"))
    x0 = 1.0
    fig.add_trace(go.Scatter(x=[x0, x0 + cd], y=[k + 0.4, k + 0.4], mode="lines+text", line=dict(color=c["mora"], width=3),
                             text=["", f"  CD de Nemenyi = {cd:.2f}"], textposition="middle right",
                             textfont=dict(size=12, color=c["tinta2"]), hoverinfo="skip"))
    return fig
