"""
graficos.py — Common plotting utilities (no TensorFlow): Spanish month labels, line breaks
in months without data, and the results figures of the project (Spanish labels).
"""
import pandas as pd

MESES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def eje_meses(ax, cada=2):
    """Monthly x axis with Spanish labels: ene-25, mar-25, …"""
    import matplotlib.dates as mdates
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=cada))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: f"{MESES_ES[mdates.num2date(x).month - 1]}-{mdates.num2date(x):%y}"))


def con_huecos(serie, freq="MS"):
    """Reindexes to a regular frequency: months without data become NaN and the line breaks
    (instead of crossing the gap diagonally as if there were data)."""
    return serie.asfreq(freq)


def sombrear_huecos(ax, serie, texto, freq="MS"):
    """Shades the stretches without data within the range of the series and labels them."""
    s = serie.asfreq(freq)
    falta = s.isna().to_numpy()
    i, n, primero = 0, len(s), True
    while i < n:
        if falta[i]:
            j = i
            while j + 1 < n and falta[j + 1]:
                j += 1
            ini = s.index[i - 1] if i > 0 else s.index[i]       # from the last month with data…
            fin = s.index[j + 1] if j + 1 < n else s.index[j]   # …to the next one with data
            ax.axvspan(ini, fin, color="0.85", alpha=0.5, lw=0)
            if primero:
                ax.text(ini + (fin - ini) / 2, 0.04, texto, transform=ax.get_xaxis_transform(),
                        ha="center", fontsize=7, color="0.35")
                primero = False
            i = j + 1
        else:
            i += 1



# ----------------------------------------------------------------------------
# Results figures from the CSV files written by the notebooks (no models needed)
# ----------------------------------------------------------------------------
COLORES_RED = {"TFT": "#1f6fb4", "TIDE": "#c2571a", "LSTM": "#7b4fa8"}   # checked for colour-vision deficiency (CVD)
NOMBRE_RED = {"TFT": "TFT", "TIDE": "TiDE", "LSTM": "LSTM", "MLP": "MLP"}
GRIS = "#9a9a9a"


def _p(v):
    return "p < 0.001" if v < 0.001 else f"p = {v:.3f}" if v < 0.1 else f"p = {v:.2f}"


def figura_comparadores(dir_ca, ruta=None):
    """Ensemble MAPE of the comparators (left) and MAPE on special days of the ablation
    (right). TFT highlighted; the Diebold-Mariano p-value above each bar."""
    import matplotlib.pyplot as plt
    comp = pd.read_csv(dir_ca / "comparadores_prueba.csv", index_col=0)
    dmc = pd.read_csv(dir_ca / "comparadores_DM.csv", index_col=0)
    abl = pd.read_csv(dir_ca / "ablacion_prueba.csv", index_col=0)
    dma = pd.read_csv(dir_ca / "ablacion_DM.csv", index_col=0)
    orden = ["TFT"] + [i for i in comp.index if i != "TFT"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, tabla, col, dm, titulo in (
            (a, comp.loc[orden], "MAPE_% ensamble", dmc, "Comparadores: MAPE del ensamble (prueba 2026)"),
            (b, abl, "MAPE_dias_especiales ensamble", dma, "Ablación: MAPE en los 13 días especiales")):
        ref = tabla.index[0] if ax is b else "TFT"
        colores = ["#1f6fb4" if i == ref else GRIS for i in tabla.index]
        etiquetas = [NOMBRE_RED.get(i, i) for i in tabla.index]
        barras = ax.bar(etiquetas, tabla[col], color=colores, width=0.6)
        for barra, i in zip(barras, tabla.index):
            txt = f"{barra.get_height():.2f} %"
            if i in dm.index:
                txt += f"\n{_p(dm.loc[i, 'valor_p'])}"
            ax.annotate(txt, (barra.get_x() + barra.get_width() / 2, barra.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color="0.2")
        ax.set_ylim(0, tabla[col].max() * 1.32)
        ax.set_title(titulo, fontsize=10); ax.set_ylabel("MAPE (%)")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3)
    fig.text(0.5, -0.02, "Valor p: Diebold-Mariano con corrección HLN frente a la TFT (completa).",
             ha="center", fontsize=8, color="0.35")
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=200, bbox_inches="tight")
    return fig


def figura_robustez(dir_rob, umbral=80.0, escenario="alto", ruta=None):
    """Projected gross peak (worst weather year) with the TFT, TiDE or LSTM projection
    network inside the same hybrid with ETS: the alert year does not change."""
    import matplotlib.pyplot as plt
    picos = {}
    for f in sorted(dir_rob.glob("robustez_*_picos.csv")):
        t = pd.read_csv(f, header=[0, 1], index_col=0)
        for red in t.columns.get_level_values(0).unique():
            picos.setdefault(red, t[(red, escenario)])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    estilos = {"TFT": "-", "TIDE": "--", "LSTM": ":"}
    for red, s in picos.items():
        ax.plot(s.index, s, estilos.get(red, "-"), color=COLORES_RED.get(red, GRIS), lw=2,
                label=NOMBRE_RED.get(red, red))
    ax.axhline(umbral, color="0.4", lw=1, ls="--")
    ax.text(s.index[0], umbral + 0.6, f"alerta temprana ({umbral:.0f} MVA)", fontsize=8, color="0.3")
    cruces = {r: next((a for a, v in s.items() if v >= umbral), None) for r, s in picos.items()}
    anios = sorted({a for a in cruces.values() if a})
    if len(anios) == 1:
        ax.axvline(anios[0], color="0.6", lw=0.8)
        ax.text(anios[0] - 0.15, ax.get_ylim()[0] + 1, f"cruce: {anios[0]}\n(las tres redes)",
                ha="right", fontsize=8, color="0.3")
    ax.set_xlim(s.index[0] - 0.3, s.index[-1] + 0.3)
    ax.set_ylabel("Pico bruto de 15 min (MVA)")
    ax.set_title(f"Robustez del híbrido: pico anual, escenario {escenario}, según la red de proyección",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=200, bbox_inches="tight")
    return fig


def figura_verificacion_k(dir_proy, umbral=80.0, escenario="alto", ruta=None):
    """Top: peak with k against the simulated median and P90 (bootstrap of validation
    errors). Bottom: probability of exceeding the alert per year."""
    import matplotlib.pyplot as plt
    v = pd.read_csv(dir_proy / "verificacion_k_bootstrap.csv")
    a = v[v["escenario"] == escenario].set_index("anio")
    fig, (s1, s2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    s1.plot(a.index, a["pico_k"], "o-", color="#1f6fb4", lw=2, ms=4, label="pico con k (estimación central)")
    s1.errorbar(a.index + 0.15, a["pico_sim_P50"], yerr=[[0] * len(a), a["pico_sim_P90"] - a["pico_sim_P50"]],
                fmt="s", color="#c2571a", ms=4, capsize=2, lw=1, label="simulación: mediana y P90")
    s1.axhline(umbral, color="0.4", lw=1, ls="--")
    s1.text(a.index[0], umbral + 0.6, f"alerta temprana ({umbral:.0f} MVA)", fontsize=8, color="0.3")
    s1.set_ylabel("Pico bruto (MVA)"); s1.legend(fontsize=8, loc="upper left"); s1.grid(alpha=0.3)
    s1.set_title(f"Verificación del factor k por simulación, escenario {escenario}", fontsize=10)
    barras = s2.bar(a.index, a["prob_alerta_%"], color="#1f6fb4", width=0.6)
    for b_, p_ in zip(barras, a["prob_alerta_%"]):
        if p_ > 0:
            s2.annotate(f"{p_:.0f} %", (b_.get_x() + b_.get_width() / 2, p_), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=8, color="0.2")
    s2.set_ylim(0, 118); s2.set_ylabel("P(pico > alerta) (%)"); s2.grid(axis="y", alpha=0.3)
    s2.set_xticks(a.index); s2.tick_params(axis="x", labelsize=8)
    for ax in (s1, s2):
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=200, bbox_inches="tight")
    return fig
