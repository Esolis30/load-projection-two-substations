# -*- coding: utf-8 -*-
"""
sitio_ejemplo.py — Public PLACEHOLDER for the site data of the two substations.

The real values (input file names, transformer nameplates, load-transfer periods found in
the diagnosis and meter details) are confidential. To run the code with your own data, copy
this file as datos/sitio_local.py, next to your data files, and fill it in: config.py loads
datos/sitio_local.py when it exists and this placeholder otherwise.

Substation codes used in the paper:
    S_HC  high-income residential and commercial area (shopping malls, abundant rooftop PV)
    S_WR  working-class residential area that also supplies a rail traction load

Each period is (start, end, description); each single event is (date, description).
"""

SUBESTACIONES = {}

SUBESTACIONES["S_HC"] = {
    "nombre": "S_HC",
    "id_estatico": 0,                     # 0 = S-HC, 1 = S-WR (for the global model)
    # Yearly meter files (csv with ';' or xlsx), columns DATETIME, IDSOCKET, SERIALNO, KW, KVAR
    "archivos_tx": ["S_HC_2022.csv", "S_HC_2023.csv", "S_HC_2024.csv",
                    "S_HC_2025.csv", "S_HC_2026.csv"],
    # NASA POWER hourly export (UTC) for the substation location; several files are joined
    "archivo_meteo": ["S_HC_nasa_power_2025.csv", "S_HC_nasa_power_2026.csv"],
    # Workbook with monthly customers per feeder and monthly PV capacity per transformer
    "archivo_clientes": "clientes_y_fv.xlsx",
    "hoja_clientes": "Clientes_circuito",
    "archivo_gd": "clientes_y_fv.xlsx",
    "hoja_gd": "Serie_Mensual_TX",
    "nombre_gd": "S_HC",                  # substation name as written in the PV workbook
    # Nameplate (MVA) at ONAN / ONAF1 / ONAF2 for each transformer: FILL IN
    "placa_mva": {"TX1": (None, None, None), "TX2": (None, None, None)},
    "periodos_excluidos": [],             # temporary transfers removed from training
    "periodos_marcados": [],              # temporary transfers in validation/test (flagged)
    "eventos_red": [],                    # one-day transfers or trips not removed by cleaning
    "cambios_permanentes": [],            # load that left the substation and did not return
}

SUBESTACIONES["S_WR"] = {
    "nombre": "S_WR",
    "id_estatico": 1,
    # Files written by herramientas/preparar_medidor.py
    "archivos_tx": ["S_WR_2022_preparado.csv", "S_WR_2023_preparado.csv",
                    "S_WR_2024_preparado.csv", "S_WR_2025_preparado.csv",
                    "S_WR_2026_preparado.csv"],
    "archivo_meteo": ["S_WR_nasa_power_2025.csv", "S_WR_nasa_power_2026.csv"],
    "archivo_clientes": "clientes_y_fv.xlsx",
    "hoja_clientes": "Clientes_circuito",
    "archivo_gd": "clientes_y_fv.xlsx",
    "hoja_gd": "Serie_Mensual_TX",
    "nombre_gd": "S_WR",
    "placa_mva": {"TX1": (None, None, None), "TX2": (None, None, None)},
    # Step threshold (kW) on special days; scale it with the load so that the false-alarm
    # rate matches the other substation (99.91st percentile of |ΔS| at 15 min)
    "salto_escalon_kw": 5000.0,
    "periodos_excluidos": [],
    "periodos_marcados": [],
    "eventos_red": [],
    "cambios_permanentes": [],
    # Rail traction load (herramientas/correccion_traccion.py): constant load M at the peak
    "traccion": {"M_mw": 0.0, "sensibilidad_mw": []},
    # Meter preparation (herramientas/preparar_medidor.py): raw files per year, meter
    # serial numbers and IDs, SCADA exports used to fill gaps, rows to discard and the
    # calibration window of the phase-C correction
    "preparacion": {
        "prefijo_salida": "S_WR",
        "nombre_medidor": "S_WR",
        "archivos": {},                   # {year: ["subfolder/file.csv", ...]}
        "serie": {"TX1": "", "TX2": ""},
        "idsocket": {"TX1": "S_WR_TX1", "TX2": "S_WR_TX2"},
        "scada": {"TX1": [], "TX2": []},
        "excluir_medidor": [],
        "calibracion": ("YYYY-MM-DD", "YYYY-MM-DD 23:45"),
    },
}
