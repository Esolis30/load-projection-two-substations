# -*- coding: utf-8 -*-
"""
config.py — All project parameters in one place.

To switch substation only ACTIVA (section 2) is changed and the session restarted.
The two substations are coded S_HC (high-income residential and commercial) and S_WR
(working-class residential with a rail traction load). Everything specific to each one
(files, nameplate, load transfers found in its diagnosis) lives in its SUBESTACIONES block,
read from datos/sitio_local.py (confidential) or from sitio_ejemplo.py (placeholder).
(Descriptions stored as data, e.g. the text of each transfer period, are kept in Spanish.)
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# 1. PATHS  (change DIR_DATOS to the folder on your PC, e.g. r"C:\Thesis\data")
# ----------------------------------------------------------------------------
# Paths are computed from the folder of this file, so they work the same in Spyder,
# a terminal or Colab regardless of the current directory.
try:
    DIR_PROYECTO = Path(__file__).resolve().parent
except NameError:                     # in case it runs in an interpreter without __file__
    DIR_PROYECTO = Path.cwd()
DIR_DATOS = DIR_PROYECTO / "datos"    # folder with the input files
DIR_SALIDA = DIR_PROYECTO / "salidas" # models, scalers and figures are saved here

# ----------------------------------------------------------------------------
# 2. SUBSTATION
# ----------------------------------------------------------------------------
# Load transfers with other substations. There is no log: the stretches detected in the
# data (daily residual and break point) are ASSUMED to be transfers.
#   periodos_excluidos  → temporary; removed from training (start, end, description)
#   periodos_marcados   → temporary ones that fall in validation/test: NOT removed (the
#                         network adapts through the last week), but flagged in
#                         'traspaso_marcado' so that the ETS does not mistake them for lower
#                         consumption per customer
#   eventos_red         → single days with a transfer or trip that cleaning did not remove
#                         entirely; they only leave the bootstrap and the historical peaks
#   cambios_permanentes → the load left and did not come back; in the ETS the earlier
#                         history is expressed in the CURRENT network by subtracting the
#                         estimated step (date, description)
# They are filled AFTER looking at the cleaning plot and the diagnosis of each substation.
# The site data of each substation (input files, nameplate, transfer periods) are
# confidential: they are read from datos/sitio_local.py when it exists (next to the data,
# never published) and otherwise from the public placeholder sitio_ejemplo.py.
import importlib.util as _ilu

_RUTA_SITIO = DIR_DATOS / "sitio_local.py"
_ruta = _RUTA_SITIO if _RUTA_SITIO.exists() else DIR_PROYECTO / "sitio_ejemplo.py"
_spec = _ilu.spec_from_file_location(_ruta.stem, _ruta)
_sitio = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_sitio)
SUBESTACIONES = _sitio.SUBESTACIONES
SITIO_REAL = _RUTA_SITIO.exists()     # False → placeholders only (the code imports, but
                                      # there are no files or nameplates to run with)

ACTIVA = "S_WR"                       # ← "S_HC" or "S_WR"
SUBESTACION = SUBESTACIONES[ACTIVA]
# Shortcuts used by the rest of the code (always for the active substation)
PERIODOS_EXCLUIDOS = SUBESTACION["periodos_excluidos"]
PERIODOS_MARCADOS = SUBESTACION["periodos_marcados"]
CAMBIOS_PERMANENTES = SUBESTACION["cambios_permanentes"]

# How the transformer number is read from IDSOCKET (spaces are removed first).
# An IDSOCKET without "TX1"/"TX2" (e.g. a feeder meter) is discarded.
PATRON_TX = r"TX([12])"

# Power that is modelled and compared with the nameplate (MVA):
#   "kVA" → S = √(kW² + kVAr²)  (recommended: nameplate capacity is in MVA)
#   "kW"  → active power
POTENCIA = "kVA"

# Behind-the-meter PV. The network learns the GROSS LOAD (the load there would be without
# PV) so that it does not extrapolate with a PV capacity that grows beyond the training
# range; PV is subtracted afterwards (in evaluation and in the projection scenarios).
#   PV generation (kW) = PR_FV × installed capacity (kW) × GHI / 1000
# PR_FV = performance ratio (IEC 61724-1). Base 0.70; sensitivity 0.55 and 0.85
# (range measured on rooftop PV in tropical climates). Not a goal of the project:
# only a step towards the projection, and its sensitivity is reported.
CARGA_BRUTA = True
PR_FV = 0.70               # 0.55 / 0.70 / 0.85 tie in validation
PR_FV_SENSIBILIDAD = [0.55, 0.70, 0.85]
FP_REFERENCIA = 0.983      # measured median power factor: PV kW → equivalent kVA

# Date format of the meter CSV files: month/day/year hour:min
FORMATO_FECHA_CSV = "%m/%d/%Y %H:%M"
# NASA POWER comes in UTC; Panama is UTC-5 all year (no daylight saving time)
DESFASE_METEO_HORAS = -5

# ----------------------------------------------------------------------------
# 3. RESOLUTION AND CLEANING
# ----------------------------------------------------------------------------
# Model resolution. Cleaning is ALWAYS done at 15 min (switching operations are clearly
# visible there); then, with "1h", each hour is averaged and the 15-min maximum of each
# hour (carga_max15) is also kept for the peak factor.
#   "1h"    → recommended for the projection (native hourly weather, ~4x faster)
#   "15min" → short-term forecast at meter resolution
FRECUENCIA = "1h"
PASOS_POR_DIA = {"15min": 96, "1h": 24}[FRECUENCIA]
FECHA_INICIO = "2022-01-01 00:00"
FECHA_FIN = "2026-08-31 23:45"        # up to Aug-2026: NASA POWER has not yet published the
                                      # Sep–Oct 2026 irradiance (it arrives with a delay)

MAX_HUECO_INTERPOLAR = 4              # 15-min steps (4 = 1 h): short gaps are interpolated
UMBRAL_CERO_KW = 100.0                # below this the meter is considered "at zero"
# Anomaly detection on the sum: robust deviation against the weekly profile
VENTANA_PERFIL_SEMANAS = 3            # median of the same instant of the week ±3 weeks
UMBRAL_Z_ROBUSTO = 5.0                # |z| > 5 → anomaly
EXCLUIR_ANOM_ALTA = True              # short rises = transfers from another substation → excluded

# The transfers found in the diagnosis (excluded, flagged and permanent changes) belong
# to each substation: they are in its SUBESTACIONES block (section 2).

# ----------------------------------------------------------------------------
# 4. PANAMA CALENDAR (check against MEDUCA and the decrees of each year)
# ----------------------------------------------------------------------------
# Seasons for the peak factor: dry (Dec–Apr) and rainy (May–Nov)
MESES_ESTACION_SECA = [12, 1, 2, 3, 4]

# Approximate school holidays of the public system (start, end) inclusive.
VACACIONES_ESCOLARES = [
    ("2021-12-17", "2022-03-06"), ("2022-12-16", "2023-03-05"),
    ("2023-12-15", "2024-03-03"), ("2024-12-13", "2025-03-02"),
    ("2025-12-12", "2026-03-01"), ("2026-12-11", "2027-02-28"),
    # mid-year breaks (approx.)
    ("2022-06-06", "2022-06-10"), ("2022-09-05", "2022-09-09"),
    ("2023-06-05", "2023-06-09"), ("2023-09-04", "2023-09-08"),
    ("2024-05-27", "2024-05-31"), ("2024-09-02", "2024-09-06"),
    ("2025-05-26", "2025-05-30"), ("2025-09-01", "2025-09-05"),
    ("2026-05-25", "2026-05-29"), ("2026-08-31", "2026-09-04"),
]

# ----------------------------------------------------------------------------
# 5. TIME SPLIT (no mixing: the future never enters training)
# ----------------------------------------------------------------------------
# Training 2022–2024 (2 years of national holidays), full 2025 validation (all seasons,
# for early stopping) and 2026 test (Jan–Aug; complete load and weather).
FIN_ENTRENAMIENTO = "2024-12-31 23:45"
FIN_VALIDACION = "2025-12-31 23:45"   # test = 2026

# ----------------------------------------------------------------------------
# 6. WINDOWS
# ----------------------------------------------------------------------------
DIAS_HISTORIA = 7                     # encoder: 1 week back (at 15 min, use 2)
DIAS_HORIZONTE = 1                    # decoder: day-ahead forecast
PASOS_HISTORIA = DIAS_HISTORIA * PASOS_POR_DIA      # 168 at 1 h  (192 at 15 min with 2 days)
PASOS_HORIZONTE = DIAS_HORIZONTE * PASOS_POR_DIA    # 24 at 1 h   (96 at 15 min)
HORAS_ENTRE_VENTANAS = 1                            # one training window per hour
PASO_VENTANA_ENTRENO = max(1, HORAS_ENTRE_VENTANAS * PASOS_POR_DIA // 24)
PASO_VENTANA_EVAL = PASOS_POR_DIA                   # one window per day (00:00)

# ----------------------------------------------------------------------------
# 7. MODEL AND TRAINING
# ----------------------------------------------------------------------------
# Scaling of the target (load per customer u):
#   "local"  → per-window normalisation: in each window u is divided by its mean over the
#              7 history days; the network learns the relative SHAPE of the next day and the
#              level comes from the recent history (in the projection it comes from the ETS).
#              Prevents the network from "remembering" the 2022–2024 level (level changes
#              from PV, transfers and new customers). Similar to DeepAR mean scaling / RevIN.
#   "global" → z-score with the training mean and standard deviation (alternative, E1).
ESCALADO = "local"                    # each window scaled by its own level
CUANTILES = [0.1, 0.5, 0.9]
D_MODELO = 32                         # hidden size (16–32 because of limited data)
N_CABEZAS = 4                         # attention heads
DROPOUT = 0.15
USAR_GRN = True                       # True = full TFT: one GRN per variable in the VSN
                                      # False = linear projection only (≈3x faster on CPU)
TASA_APRENDIZAJE = 1e-3
TAMANO_LOTE = 128                     # CPU: 64–128 | Colab GPU: 256
EPOCAS_MAX = 60
PACIENCIA = 8                         # early stopping
SEMILLA = 42

# ----------------------------------------------------------------------------
# 8. PROJECTION — MONTHLY LEVEL (ETS)   → ets.py
# ----------------------------------------------------------------------------
MIN_HORAS_VALIDAS_MES = 0.90          # a month enters the ETS if ≥ 90 % of its hours are valid
PERIODO_ESTACIONAL = 12               # months
ANIO_FIN_PROYECCION = 2040
N_SIMULACIONES = 1000                 # paths for the uncertainty bands
CORTES_BACKTEST = ["2023-12-31", "2024-12-31"]   # train up to here and project the rest
# ETS variants that compete in the backtests (additive error):
#   "sin_tendencia" = ETS(A,N,A)  level + seasonality (no trend)
#   "amortiguada"   = ETS(A,Ad,A) the trend slows down (factor φ) (damped)
#   "lineal"        = ETS(A,A,A)  the trend continues unchanged forever (reference, linear)
VARIANTES_ETS = ["sin_tendencia", "amortiguada", "lineal"]
# LEVEL scenarios for 2027–2035 (approach, variant). The backtests give errors of 2–3 %
# up to ~32 months for all trend variants, but they diverge afterwards: the long horizon
# depends on an assumption, which is made explicit:
#   bajo (low)     = A linear: consumption per customer keeps falling at the 2022–2026 rate
#   medio (medium) = B linear: total load keeps growing as in 2022–2026
#   alto (high)    = A damped: the fall in consumption per customer slows down (φ) and the
#                    load grows with customers (conservative adequacy criterion)
ESCENARIOS_NIVEL = {
    "bajo": ("A", "lineal"),
    "medio": ("B", "lineal"),
    "alto": ("A", "amortiguada"),
}
# Customers: observed net additions per year (Dec→Dec); low = minimum, medium = mean,
# high = maximum. Projected as constant additions from the last month with data.
ESCENARIO_CLIENTES = "medio"

# ----------------------------------------------------------------------------
# 9. THE NETWORK: COMPARATORS, ABLATION AND PROJECTION MODE   → experimentos.py, proyeccion.py
# ----------------------------------------------------------------------------
SEMILLAS_ROBUSTEZ = [42, 7, 123]      # seeds of each variant (mean ± sd and ensemble)
ARQUITECTURAS = ["lstm", "mlp", "tide"]   # neural comparators of the TFT
ABLACIONES = ["cultural", "clima", "rezago"]   # groups that are removed (datos.GRUPOS_ABLACION)
# Hourly projection 2026-09 → 2040: ETS level × shape from the projection network
ANIOS_CLIMA = [2022, 2023, 2024, 2025]          # each observed weather year = one scenario
ESCENARIO_FV = "medio"                # PV capacity: yearly additions min / mean / max
CORTE_PRUEBA_PICO = "2024-12-31"      # ETS + network with data up to here → peak 2025–Aug 2026
# Loading with the utility's criterion: TOTAL substation capacity at ONAF2 (all TX).
# Crossing 80 % issues the EARLY ALERT: feeder reconfiguration or load transfer to another
# substation must be planned. The firm N-1 capacity is reported only as a complement.
# N-1 within the substation: the utility does not overload the remaining TX in an emergency; the
# excess over the firm capacity (one TX) is TRANSFERRED at medium voltage to neighbouring
# substations. Hours without N-1 and the required transfer in MVA (peak − firm) are reported.
ETAPA_CAPACIDAD = "ONAF2"
CAPACIDAD_PRINCIPAL = "total"         # "total" (utility criterion) or "firme_N1"
UMBRALES_CARGABILIDAD = {
    0.8: "alerta temprana: reconfigurar circuitos o traspasar carga a otra S/E",
    1.0: "límite ONAF2",
}
