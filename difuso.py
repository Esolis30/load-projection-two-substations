"""
difuso.py — Loading risk index with Mamdani fuzzy logic.

Translates the projection results into a risk level (0 = low, 1 = high) that a planner or
the regulator understands directly. It uses only the tables already saved by
proyeccion.py (it does not load the network and needs no GPU).

Inputs, per scenario and year (15-min peak, worst weather year):
  1. cargabilidad   = gross peak / total ONAF2 capacity             (p.u.; loading)
  2. dependencia_fv = (gross peak − net peak) / gross peak          (fraction of the peak
                                                                      hidden by PV)
  3. incertidumbre  = (high peak − medium peak) / medium peak       (spread between
                                                                      scenarios; the same for
                                                                      the three in a year)
Output: risk ∈ [0, 1] → category bajo / medio / alto (low / medium / high).

Mamdani (1975): fuzzification with trapezoidal functions, AND = minimum, aggregation =
maximum, centroid defuzzification. The functions are anchored on the utility's criterion: loading
is "high" with membership 1 from 80 % (early alert) and "low" with membership 1 up to the
firm N-1 capacity of the substation (entradas_para). Linguistic labels are kept in Spanish.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C


def trap(x, a, b, c, d):
    """Trapezoid a ≤ b ≤ c ≤ d (triangle if b = c). Membership in [0, 1]."""
    x = np.asarray(x, dtype=float)
    sube = np.where(b > a, (x - a) / max(b - a, 1e-12), 1.0)
    baja = np.where(d > c, (d - x) / max(d - c, 1e-12), 1.0)
    return np.clip(np.minimum(np.minimum(sube, 1.0), baja), 0.0, 1.0) * ((x >= a) & (x <= d))


# Membership functions (a, b, c, d)
ENTRADAS = {
    "cargabilidad": {"baja": (0, 0, 0.50, 0.65), "media": (0.50, 0.65, 0.65, 0.80),
                     "alta": (0.65, 0.80, 2.0, 2.0)},
    "dependencia_fv": {"baja": (0, 0, 0.05, 0.10), "media": (0.05, 0.10, 0.10, 0.20),
                       "alta": (0.10, 0.20, 1.0, 1.0)},
    "incertidumbre": {"baja": (0, 0, 0.05, 0.15), "media": (0.05, 0.15, 0.15, 0.30),
                      "alta": (0.15, 0.30, 5.0, 5.0)},
}
SALIDA = {"bajo": (0, 0, 0.15, 0.40), "medio": (0.20, 0.50, 0.50, 0.80),
          "alto": (0.60, 0.85, 1.0, 1.0)}
CORTES = (0.35, 0.65)            # index < 0.35 low; 0.35–0.65 medium; > 0.65 high

# Rules: (loading, PV dependence, uncertainty) → risk; None = any.
# Base: loading × PV dependence table. High uncertainty raises one level.
REGLAS = [
    ("baja", "baja", None, "bajo"),
    ("baja", "media", None, "bajo"),
    ("baja", "alta", None, "medio"),
    ("media", "baja", None, "medio"),
    ("media", "media", None, "medio"),
    ("media", "alta", None, "alto"),
    ("alta", None, None, "alto"),
    ("baja", None, "alta", "medio"),
    ("media", None, "alta", "alto"),
]


def entradas_para(sub=C.SUBESTACION, etapa=C.ETAPA_CAPACIDAD):
    """
    Input functions adjusted to the substation: loading is "low" with membership 1 while the
    load does not exceed the firm N-1 capacity (one TX less), r = firm / total.
    S-HC: r = 0.50, the same as ENTRADAS. S-WR: r ≈ 0.46.
    """
    from proyeccion import capacidades
    cap = capacidades(sub, etapa)
    r = round(cap["firme_N1"] / cap["total"], 3)
    e = {k: dict(v) for k, v in ENTRADAS.items()}
    e["cargabilidad"]["baja"] = (0, 0, r, r + 0.15)
    e["cargabilidad"]["media"] = (r, r + 0.15, r + 0.15, 0.80)
    return e


def indice(cargabilidad, dependencia_fv, incertidumbre, y=np.linspace(0, 1, 501),
           entradas=None):
    """Risk index (centroid) and firing strength of each rule for one combination."""
    entradas = entradas or ENTRADAS
    x = {"cargabilidad": cargabilidad, "dependencia_fv": dependencia_fv,
         "incertidumbre": incertidumbre}
    mu = {v: {t: float(trap(x[v], *p)) for t, p in fs.items()} for v, fs in entradas.items()}
    agregada = np.zeros_like(y)
    fuerzas = []
    for c, f, i, s in REGLAS:
        w = min(mu["cargabilidad"][c] if c else 1.0, mu["dependencia_fv"][f] if f else 1.0,
                mu["incertidumbre"][i] if i else 1.0)
        fuerzas.append(w)
        agregada = np.maximum(agregada, np.minimum(w, trap(y, *SALIDA[s])))
    r = float((agregada * y).sum() / agregada.sum()) if agregada.sum() > 0 else 0.0
    return r, fuerzas


def categoria(r):
    return "bajo" if r < CORTES[0] else ("medio" if r <= CORTES[1] else "alto")


def entradas_desde_proyeccion(carpeta, sub=C.SUBESTACION, etapa=C.ETAPA_CAPACIDAD):
    """Reads pico_bruto_resumen.csv and pico_neto_resumen.csv (worst weather year)."""
    from proyeccion import capacidades
    carpeta = Path(carpeta)
    b = pd.read_csv(carpeta / "pico_bruto_resumen.csv", header=[0, 1], index_col=0)["peor_clima"]
    n = pd.read_csv(carpeta / "pico_neto_resumen.csv", header=[0, 1], index_col=0)["peor_clima"]
    cap = capacidades(sub, etapa)["total"]
    inc = ((b["alto"] - b["medio"]) / b["medio"]).clip(lower=0)
    filas = []
    for esc in b.columns:
        for anio in b.index:
            filas.append({"escenario": esc, "anio": int(anio),
                          "pico_bruto": b.loc[anio, esc], "pico_neto": n.loc[anio, esc],
                          "cargabilidad": b.loc[anio, esc] / cap,
                          "dependencia_fv": (b.loc[anio, esc] - n.loc[anio, esc]) / b.loc[anio, esc],
                          "incertidumbre": inc.loc[anio]})
    return pd.DataFrame(filas)


def evaluar_tabla(t, entradas=None):
    """Adds index, category and the dominant rule to each row."""
    t = t.copy()
    res = [indice(r.cargabilidad, r.dependencia_fv, r.incertidumbre, entradas=entradas)
           for r in t.itertuples()]
    t["riesgo"] = [r for r, _ in res]
    t["categoria"] = t["riesgo"].map(categoria)
    t["regla_dominante"] = [int(np.argmax(f)) + 1 for _, f in res]
    return t


def grafica_riesgo(t, ruta=None):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axhspan(0, CORTES[0], color="C2", alpha=0.08)
    ax.axhspan(CORTES[0], CORTES[1], color="C1", alpha=0.08)
    ax.axhspan(CORTES[1], 1, color="C3", alpha=0.08)
    colores = {"bajo": "C2", "medio": "C0", "alto": "C3"}
    for esc, g in t.groupby("escenario"):
        ax.plot(g["anio"], g["riesgo"], "o-", color=colores.get(esc), label=f"escenario {esc}")
    ax.set_ylim(0, 1); ax.set_ylabel("índice de riesgo (Mamdani)")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlim(t["anio"].min() - 0.5, t["anio"].max() + 0.5)
    for y, txt in ((CORTES[0] / 2, "riesgo bajo"), (sum(CORTES) / 2, "riesgo medio"),
                   ((1 + CORTES[1]) / 2, "riesgo alto")):
        ax.text(t["anio"].min() - 0.4, y, txt, va="center", ha="left", fontsize=8, color="0.35",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_title(f"{C.SUBESTACION['nombre']} — índice difuso de riesgo de cargabilidad")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3); plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


def grafica_superficie(incertidumbre=0.15, ruta=None, entradas=None, t=None,
                       escenarios=("alto", "medio")):
    """
    Decision map: for each combination of loading (x axis) and PV dependence (y axis), the
    colour is the risk given by the rules, with the uncertainty fixed.
    Three zones (low / medium / high) and, if table t is given, the path of the substation
    year by year in the selected scenarios.
    """
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cg = np.linspace(0.3, 1.0, 141)
    fv = np.linspace(0.0, 0.30, 121)
    Z = np.array([[indice(c, f, incertidumbre, entradas=entradas)[0] for c in cg] for f in fv])
    cmap = ListedColormap(["#a8d5a2", "#ffe08a", "#f4a3a3"])
    norm = BoundaryNorm([0, CORTES[0], CORTES[1], 1], cmap.N)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.contourf(cg, fv * 100, Z, levels=[0, CORTES[0], CORTES[1], 1], cmap=cmap, norm=norm)
    for x, y, txt in ((0.38, 4, "RIESGO BAJO"), (0.62, 6, "RIESGO\nMEDIO"), (0.88, 24, "RIESGO ALTO")):
        ax.text(x, y, txt, ha="center", va="center", fontsize=10, color="0.25", weight="bold")
    ax.axvline(0.80, color="C3", ls="--", lw=1)
    ax.text(0.805, 29, "80 %\nalerta temprana", fontsize=7, color="C3", va="top")
    if t is not None:
        estilos = {"alto": ("C3", "o"), "medio": ("C0", "s"), "bajo": ("C2", "^")}
        for esc in escenarios:
            g = t[t["escenario"] == esc].sort_values("anio")
            col, mk = estilos.get(esc, ("k", "o"))
            ax.plot(g["cargabilidad"], g["dependencia_fv"] * 100, "-", color=col, lw=1.2)
            ax.plot(g["cargabilidad"], g["dependencia_fv"] * 100, mk, color=col, ms=5,
                    label=f"{C.ACTIVA}, escenario {esc}")
            for _, r in g[g["anio"].isin([g["anio"].min(), 2031, 2035, 2038, g["anio"].max()])].iterrows():
                ax.annotate(str(int(r["anio"])), (r["cargabilidad"], r["dependencia_fv"] * 100),
                            xytext=(4, 4), textcoords="offset points", fontsize=7, color=col)
        ax.legend(fontsize=8, loc="upper left")
    ax.set_xlabel("cargabilidad bruta (pico / capacidad total ONAF2)")
    ax.set_ylabel("dependencia FV (% del pico que esconde la FV)")
    ax.set_title(f"Mapa de decisión del índice difuso (fondo con incertidumbre = {incertidumbre:.0%})",
                 fontsize=10)
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


def correr_difuso(carpeta_proyeccion=None, carpeta=None):
    """Reads the projection, evaluates the index and saves the table and plots."""
    base = Path(carpeta_proyeccion or C.DIR_SALIDA / C.SUBESTACION["nombre"] / "proyeccion")
    carpeta = Path(carpeta or base.parent / "difuso")
    carpeta.mkdir(parents=True, exist_ok=True)
    ent = entradas_para()
    t = evaluar_tabla(entradas_desde_proyeccion(base), ent)
    t.to_csv(carpeta / "indice_riesgo.csv", index=False)
    piv = t.pivot(index="anio", columns="escenario", values="riesgo")
    print("Risk index (0 = low, 1 = high):\n", piv.round(2).to_string())
    print("\nCategory:\n", t.pivot(index="anio", columns="escenario",
                                     values="categoria").to_string())
    grafica_riesgo(t, carpeta / "indice_riesgo.png")
    grafica_superficie(ruta=carpeta / "superficie_decision.png", entradas=ent, t=t)
    return t
