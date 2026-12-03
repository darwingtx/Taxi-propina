# Taxi-propina: ¿el pasajero deja una propina generosa?

Parcial de Aprendizaje de Máquinas (grupo de 3). Entrenamos un clasificador que predice si un pasajero que **paga con tarjeta** deja una propina **≥ 25 % de la tarifa**, siguiendo los 11 pasos del diagrama de la clase.

## Datos: 3 meses (enero, febrero y marzo de 2026)

Usamos los viajes de **NYC Green Taxi de enero, febrero y marzo de 2026** (datos oficiales de la TLC). Ya están en `datos/crudos/`, así que no hay que descargar nada.

| Archivo | Filas | Pagos con tarjeta | % propina ≥ 25 % (tarjeta) |
|---|---|---|---|
| `green_tripdata_2026-01.parquet` | 40,272 | 26,230 | 41.6 % |
| `green_tripdata_2026-02.parquet` | 37,373 | 24,119 | 40.2 % |
| `green_tripdata_2026-03.parquet` | 44,208 | 28,604 | 41.4 % |
| **Total** | **121,853** | **78,953** | |
| `taxi_zone_lookup.csv` | tabla de zonas (LocationID → Borough, Zone, service_zone) | | |

Las cifras de la tabla salen de los archivos crudos, antes de limpiar. Las clases están razonablemente balanceadas (alrededor de 41 % / 59 %).

Fuente: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page · [Diccionario de datos](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_green.pdf)

**Ojo, en los datos reales:** cada archivo trae algunos viajes fuera de su mes. Enero tiene viajes desde el 27/12/2025, y marzo tiene uno con fecha de 2009. Hay que filtrar al rango del 01/01/2026 al 31/03/2026.

## Target

```python
propina_generosa = (tip_amount / fare_amount >= 0.25).astype(int)   # solo payment_type == 1
```

- Solo **pagos con tarjeta** (`payment_type == 1`): las propinas en efectivo no quedan registradas.
- **Fuga de datos:** `tip_amount` y `total_amount` (que ya incluye la propina) **no pueden ser features**.

## Reparto

| Parte | Quién | Pasos del diagrama | Notebook | Entrega |
|---|---|---|---|---|
| 1 | Integrante 1 | 1. Datos crudos · 2. Limpieza | `notebooks/01_datos_y_limpieza.ipynb` | `datos/datos_limpios.parquet` |
| 2 | Integrante 2 | 3. Transformación · 4. Feature engineering · 5. Concatenación · 6. Datos preparados | `notebooks/02_transformacion_features.ipynb` | `datos/datos_preparados.parquet` |
| 3 | Integrante 3 | 7. División · 8. Entrenamiento · 9. Validación · 10. Prueba · 11. Análisis | `notebooks/03_modelado.ipynb` | métricas y gráficas en `figuras/` |

Cada notebook ya tiene la celda que carga sus datos y la lista de tareas.

### Lo que cada parte le entrega a la siguiente

**`datos/datos_limpios.parquet`** (Parte 1 → Parte 2)
- Los 3 meses concatenados (`pd.concat`, axis=0), más una columna `mes` (1, 2, 3).
- Solo tarjeta, solo fechas entre el 01/01 y el 31/03/2026, sin nulos en las columnas que se usan.
- Columnas nuevas: `duracion_min`, `borough_origen`, `borough_destino`, `destino_aeropuerto`, `propina_generosa`.

**`datos/datos_preparados.parquet`** (Parte 2 → Parte 3)
- Solo columnas **numéricas**, **sin nulos**, más la columna `propina_generosa`.
- **Sin** `tip_amount` ni `total_amount`.
- Sin escalar: el escalado lo hace la Parte 3 dentro de un `Pipeline` después de dividir los datos, para que no haya fuga.

## Cómo correrlo

```bash
pip install -r requirements.txt
jupyter lab
```

Los notebooks se corren en orden: 01 → 02 → 03. Cada uno lee los archivos con rutas relativas a `notebooks/`. El 03 también se puede abrir en Google Colab: su primera celda clona el repo.

**App interactiva** (elige un viaje de prueba al azar y el modelo predice en vivo si dejará propina generosa):

```bash
streamlit run web/app.py
```

El informe y las diapositivas se generan a partir de lo que guardan los notebooks en `figuras/`:

```bash
pip install weasyprint python-pptx pillow
python informe/generar.py
```

## Reglas para mantenerlo simple

- **Modelos:** primero Dummy, Regresión logística y Random Forest con 12 variables. Después se compararon 8 modelos con 25 variables (ver el notebook 03).
- **Transformación:** `log1p` en distancia, tarifa y duración, y `StandardScaler`.
- **División:** 75 % entrenamiento / 25 % prueba, estratificada, con `random_state=42`. La validación se hace con validación cruzada de 5 pliegues dentro del entrenamiento.
- **Todo número, gráfica o conclusión del informe debe salir de una celda ejecutada.** Nada de cifras escritas a mano.
- Antes de hacer push: *Reiniciar y ejecutar todo*, y que el notebook corra sin errores.

## Estructura

```
datos/crudos/      datos originales (no se modifican)
datos/             datos_limpios.parquet, datos_preparados.parquet
notebooks/         01, 02, 03
figuras/           gráficas y tablas que van al informe
informe/           informe.pdf, presentacion.pptx y generar.py
web/               app.py (app interactiva con Streamlit)
```
