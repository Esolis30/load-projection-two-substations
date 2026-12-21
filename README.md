# Neural networks to compare and project the load of two distribution substations in Panama

Code of the paper *"Neural Networks to Compare and Project the Load of Two Distribution
Substations with Contrasting Consumption Habits in Panama"* (E. Solís, Universidad Tecnológica de Panamá).

Day-ahead forecasting and long-term projection of the 15-min load of two substations with a
Temporal Fusion Transformer (TFT) and the comparators LSTM, TiDE, MLP and a classical
regression, exponential smoothing (ETS) for the monthly level, an extreme-value factor for the
peak, and a Mamdani fuzzy risk index. The substations are coded as in the paper:

| Code | Area served |
|---|---|
| `S_HC` | high-income residential and commercial area (shopping malls, abundant rooftop PV) |
| `S_WR` | working-class residential area that also supplies a rail traction load |

## Data
The load data were provided by a distribution utility in Panama and are **not included** in
this repository because of operational confidentiality; they are available from the author
upon reasonable request and with the permission of the utility. Weather data come from NASA
POWER (https://power.larc.nasa.gov).

The site data of each substation (input file names, transformer nameplates, load-transfer
periods found in the diagnosis, meter details and the traction load) are confidential too.
`sitio_ejemplo.py` shows their structure with placeholder values. To run the code with your
own data, put the files in a `datos/` folder next to `config.py`, copy `sitio_ejemplo.py` as
`datos/sitio_local.py` and fill it in: `config.py` loads `datos/sitio_local.py` when it exists
and the placeholder otherwise.

## Structure
| File | Content |
|---|---|
| `config.py` | paths, active substation (`ACTIVA`) and all settings |
| `sitio_ejemplo.py` | structure of the site data of each substation (placeholders) |
| `datos.py` | reading, 15-min cleaning, hourly resampling, input variables |
| `ventanas.py` | 168 h → 24 h windows (`tf.data`) |
| `modelo.py` | TFT and comparators (LSTM, TiDE, MLP), pinball loss |
| `evaluacion.py` | metrics, conformal intervals, ensemble, Diebold–Mariano test |
| `experimentos.py` | one complete run per network, seed and variant |
| `ets.py` | monthly level: interventions, weather normalization, scenarios |
| `proyeccion.py` | level × hourly shape → annual peaks, factor k, alert, N-1 |
| `difuso.py` | Mamdani risk index |
| `graficos.py` | plotting utilities |
| `01_pronostico.ipynb` | day-ahead forecast (TFT, 5 seeds, ensemble, conformal bands) |
| `02_comparadores_ablacion.ipynb` | comparators and ablation |
| `03_proyeccion.ipynb` | projection network, ETS, peaks, loading, fuzzy index |
| `herramientas/preparar_medidor.py` | puts the raw S-WR meter files into the input format, with the phase-C correction (run once) |
| `herramientas/regresion_clasica_pronostico.py` | classical regression benchmark, forecasting mode |
| `herramientas/regresion_clasica_proyeccion.py` | classical regression benchmark, projection mode |
| `herramientas/comparacion_pico_tft_lstm.py` | daily-peak error of the TFT and LSTM projection networks by hour and day type |
| `herramientas/correccion_traccion.py` | rail traction correction of the S-WR projection |

Function, variable and file names are in Spanish (*datos* data, *salidas* outputs, *corrida* run,
*semilla* seed, *pronóstico* forecast, *proyección* projection, *prueba* test, *validación*
validation, *carga bruta/neta* gross/net load, *clientes* customers, *FV* PV, *traspaso* load
transfer, *pico* peak, *cargabilidad* loading, *ensamble* ensemble, *ablación* ablation,
*sitio* site, *tracción* traction).

## Running
Python ≥ 3.10; `pip install -r requirements.txt`. The notebooks were run in Google Colab with a GPU
(NVIDIA T4), in the order 01 → 02 → 03; the scripts in `herramientas/` run after them.
Set `ACTIVA` in `config.py` to choose the substation. Results are written to `salidas/<SUBSTATION>/`.
