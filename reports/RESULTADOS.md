# Resultados

Preparación: `historial-causal-v2`. Los mapas de emisión se generan con boosting. El bosque se compara retrospectivamente en prueba.

Generado por `python -m incendios evaluar`. Todas las métricas se calculan sobre la malla completa (185.072 celdas por semana, prior real).

- **Captura X %**: de las celdas que tuvieron fuego, qué parte cayó en el X % de celdas de mayor riesgo de su semana.
- **Área para 50 % / 80 %**: qué parte del territorio hay que señalar cada semana para capturar esa parte del fuego.
- **PR-AUC y ROC-AUC**: ordenan todas las celdas-semana a la vez (miden también el acierto en el tiempo).

## Validación 2022–2023: comparación de algoritmos

| Modelo | ROC-AUC | PR-AUC | Captura 1 % | Captura 5 % | Captura 10 % | Área para 50 % | Área para 80 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Boosting operativo (500 m) | 0,933 | 0,016 | 15,6 % | 39,6 % | 57,7 % | 7,6 % | 20,8 % |
| Regresión logística, operativo | 0,917 | 0,016 | 12,8 % | 35,1 % | 54,7 % | 8,8 % | 21,1 % |
| Bosque aleatorio, operativo | 0,936 | 0,016 | 14,6 % | 40,2 % | 59,0 % | 7,4 % | 19,8 % |
| Regresión logística, estacional | 0,907 | 0,011 | 9,5 % | 28,9 % | 47,0 % | 10,9 % | 23,3 % |
| Bosque aleatorio, estacional | 0,922 | 0,010 | 9,9 % | 32,7 % | 51,9 % | 9,5 % | 23,8 % |
| Boosting estacional (500 m) | 0,921 | 0,010 | 9,2 % | 30,8 % | 50,2 % | 9,9 % | 23,3 % |
| Recurrencia histórica | 0,890 | 0,008 | 7,9 % | 25,7 % | 42,6 % | 12,5 % | 29,0 % |
| Por provincia (enfoque anterior) | 0,843 | 0,003 | 1,5 % | 7,8 % | 16,3 % | 30,1 % | 49,1 % |

## Prueba 2024–2025: resultado final

| Modelo | ROC-AUC | PR-AUC | Captura 1 % | Captura 5 % | Captura 10 % | Área para 50 % | Área para 80 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bosque aleatorio, operativo | 0,946 | 0,018 | 13,2 % | 39,9 % | 61,7 % | 7,1 % | 17,2 % |
| Boosting operativo (500 m) | 0,947 | 0,018 | 14,2 % | 38,3 % | 62,0 % | 7,3 % | 16,2 % |
| Boosting estacional (500 m) | 0,938 | 0,010 | 8,6 % | 31,9 % | 55,8 % | 8,7 % | 18,7 % |
| Bosque aleatorio, estacional | 0,938 | 0,009 | 6,1 % | 30,4 % | 55,1 % | 8,8 % | 19,5 % |
| Recurrencia histórica | 0,913 | 0,006 | 6,2 % | 27,3 % | 48,2 % | 10,4 % | 22,3 % |
| Por provincia (enfoque anterior) | 0,880 | 0,003 | 1,9 % | 9,5 % | 19,0 % | 27,5 % | 45,3 % |

### Precisión y focos nuevos (prueba)

| Modelo | Precisión top 1 % | Precisión top 1 % (±1 celda) | Focos nuevos, captura 5 % | Focos nuevos, captura 10 % |
|---|---:|---:|---:|---:|
| Bosque aleatorio, operativo | 0,60 % | 2,58 % | 21,2 % | 39,8 % |
| Boosting operativo (500 m) | 0,64 % | 2,75 % | 16,9 % | 38,1 % |
| Boosting estacional (500 m) | 0,39 % | 1,84 % | 26,4 % | 44,4 % |
| Bosque aleatorio, estacional | 0,28 % | 1,53 % | 23,8 % | 43,7 % |
| Recurrencia histórica | 0,28 % | 1,31 % | 23,8 % | 38,1 % |
| Por provincia (enfoque anterior) | 0,08 % | 0,52 % | 8,9 % | 17,9 % |

Foco nuevo: celda con fuego sin ningún foco a menos de ~2,75 km en las cuatro semanas anteriores.

La evaluación de focos nuevos conserva el orden de prioridad de la malla completa. El [contraste semanal de validación y prueba](tablas/comparacion_focos_nuevos.csv) incluye la diferencia entre boosting operativo y recurrencia, con un intervalo por remuestreo de semanas.

## Vegetación y vías en las celdas de validación

![Detecciones por mil celdas-semana según vegetación y presencia de vías](figuras/vegetacion_y_vias_validacion.png)

El cruce usa la vegetación natural de MapBiomas del año de cada semana y una red vial descargada después de la validación. Describe el entorno y la frecuencia observada. Las probabilidades de los mapas se calculan sin estas dos capas. [Consultar conteos y denominadores](tablas/vegetacion_y_vias_validacion.csv).

### Clases de riesgo, modo operativo (prueba)

| Clase | Probabilidad desde | % de celdas-semana | % del fuego | Frecuencia observada |
|---|---:|---:|---:|---:|
| Muy bajo | 0,00 % | 79,175 | 6,2 | 0,004 % |
| Bajo | 0,03 % | 12,095 | 9,4 | 0,035 % |
| Moderado | 0,10 % | 4,743 | 12,7 | 0,121 % |
| Alto | 0,30 % | 2,957 | 36,0 | 0,551 % |
| Muy alto | 1,00 % | 1,029 | 35,5 | 1,562 % |

### Clases de riesgo, modo estacional (prueba)

| Clase | Probabilidad desde | % de celdas-semana | % del fuego | Frecuencia observada |
|---|---:|---:|---:|---:|
| Muy bajo | 0,00 % | 73,902 | 5,2 | 0,003 % |
| Bajo | 0,03 % | 15,236 | 10,9 | 0,032 % |
| Moderado | 0,10 % | 6,007 | 12,5 | 0,094 % |
| Alto | 0,30 % | 3,428 | 33,2 | 0,438 % |
| Muy alto | 1,00 % | 1,427 | 38,3 | 1,212 % |

## Nivel de las probabilidades

Razón entre las celdas con fuego esperadas (suma de probabilidades) y las observadas: 1 es el nivel exacto, más de 1 es sobrestimar. Menor pérdida logarítmica es mejor.

| Años | Modo | Probabilidad | Observadas | Esperadas | Esperadas / observadas | Pérdida logarítmica |
|---|---|---|---:|---:|---:|---:|
| validación | operativo | Del modelo, corregida por el muestreo (la que se usa) | 13.410 | 11.072 | 0,83 | 0,00460 |
| validación | estacional | Del modelo, corregida por el muestreo (la que se usa) | 13.410 | 9.951 | 0,74 | 0,00481 |
| validación | referencia | Tasa base constante | 13.410 | 13.410 | 1,00 | 0,00591 |
| prueba | operativo | Del modelo, corregida por el muestreo (la que se usa) | 8.197 | 9.527 | 1,16 | 0,00294 |
| prueba | operativo | Recalibrada con isotónica sobre 2022–2023 (descartada) | 8.197 | 11.734 | 1,43 | 0,00298 |
| prueba | estacional | Del modelo, corregida por el muestreo (la que se usa) | 8.197 | 11.947 | 1,46 | 0,00308 |
| prueba | estacional | Recalibrada con isotónica sobre 2022–2023 (descartada) | 8.197 | 16.252 | 1,98 | 0,00321 |
| prueba | referencia | Tasa base constante | 8.197 | 8.197 | 1,00 | 0,00393 |

## Prueba por zona, temporada y año

### Boosting operativo (500 m)

| Grupo | Celdas con fuego | Tasa base | ROC-AUC | Captura 5 % | Captura 10 % | Área para 50 % |
|---|---:|---:|---:|---:|---:|---:|
| Trópico | 6.565 | 0,105 % | 0,939 | 22,7 % | 35,2 % | 16,5 % |
| Región Metropolitana | 236 | 0,026 % | 0,813 | 21,2 % | 25,4 % | 30,4 % |
| Valles, Cono Sur y Andina | 1.396 | 0,013 % | 0,900 | 45,1 % | 55,8 % | 6,8 % |
| Con relieve | 8.197 | 0,045 % | 0,947 | 38,3 % | 61,9 % | 7,3 % |
| Temporada (jul–nov) | 7.782 | 0,108 % | 0,913 | 38,6 % | 62,7 % | 7,2 % |
| Resto del año | 415 | 0,004 % | 0,829 | 33,5 % | 47,2 % | 10,6 % |
| 2024 | 4.525 | 0,053 % | 0,949 | 38,5 % | 59,4 % | 7,7 % |
| 2025 | 3.672 | 0,038 % | 0,945 | 38,0 % | 65,1 % | 6,9 % |

### Boosting estacional (500 m)

| Grupo | Celdas con fuego | Tasa base | ROC-AUC | Captura 5 % | Captura 10 % | Área para 50 % |
|---|---:|---:|---:|---:|---:|---:|
| Trópico | 6.565 | 0,105 % | 0,926 | 15,1 % | 27,5 % | 20,1 % |
| Región Metropolitana | 236 | 0,026 % | 0,805 | 12,7 % | 16,5 % | 31,2 % |
| Valles, Cono Sur y Andina | 1.396 | 0,013 % | 0,888 | 39,4 % | 51,6 % | 9,3 % |
| Con relieve | 8.197 | 0,045 % | 0,938 | 31,9 % | 55,8 % | 8,7 % |
| Temporada (jul–nov) | 7.782 | 0,108 % | 0,896 | 32,1 % | 56,5 % | 8,5 % |
| Resto del año | 415 | 0,004 % | 0,803 | 28,7 % | 41,2 % | 13,3 % |
| 2024 | 4.525 | 0,053 % | 0,937 | 27,2 % | 49,1 % | 10,2 % |
| 2025 | 3.672 | 0,038 % | 0,942 | 37,7 % | 63,9 % | 7,1 % |

## Ablación (validación): el modelo operativo sin cada grupo de variables

| Variante | PR-AUC | Cambio PR-AUC | Captura 5 % | Cambio captura 5 % | Captura 10 % |
|---|---:|---:|---:|---:|---:|
| sin_fuego_dias | 0,014 | -0,002 | 36,8 % | -2,8 % | 54,9 % |
| sin_fuego_reciente | 0,014 | -0,002 | 37,0 % | -2,6 % | 56,5 % |
| sin_historial | 0,015 | -0,001 | 34,5 % | -5,1 % | 54,5 % |
| completo | 0,016 | 0,000 | 39,6 % | 0,0 % | 57,7 % |
| sin_clima_antecedente | 0,017 | 0,001 | 39,0 % | -0,6 % | 57,2 % |
| sin_clima_normal | 0,018 | 0,001 | 39,8 % | 0,2 % | 57,7 % |
| sin_epoca | 0,018 | 0,002 | 38,9 % | -0,7 % | 57,7 % |
| sin_terreno | 0,019 | 0,002 | 37,8 % | -1,8 % | 56,7 % |

## Importancia por permutación (muestra de prueba)

La tabla incluye grupos presentes en la muestra y excluidos del ajuste. Para esos grupos, la caída cero es consecuencia de la exclusión. Su posible aportación con ediciones históricas verificadas queda por medir.

### Modo operativo

| Grupo de variables | Caída del PR-AUC al barajarlo |
|---|---:|
| Fuego reciente | 0,134 |
| Historial de fuego | 0,133 |
| Fuego de los últimos días | 0,068 |
| Época del año | 0,029 |
| Clima normal | 0,024 |
| Relieve | 0,019 |
| Clima antecedente | 0,004 |
| Cobertura de suelo | 0,000 |
| Quemas previas (MODIS) | 0,000 |
| Deforestación (Hansen) | 0,000 |
| Uso del suelo (MapBiomas) | 0,000 |
| Población (WorldPop) | 0,000 |
| Caminos (OpenStreetMap) | 0,000 |

### Modo estacional

| Grupo de variables | Caída del PR-AUC al barajarlo |
|---|---:|
| Historial de fuego | 0,229 |
| Época del año | 0,123 |
| Relieve | 0,059 |
| Cobertura de suelo | 0,000 |
| Quemas previas (MODIS) | 0,000 |
| Deforestación (Hansen) | 0,000 |
| Población (WorldPop) | 0,000 |
| Uso del suelo (MapBiomas) | 0,000 |
| Caminos (OpenStreetMap) | 0,000 |
| Clima normal | -0,004 |

## Acierto en el tiempo (prueba)

Correlación semanal entre celdas con fuego observadas y esperadas: modo operativo 0,75; modo estacional 0,72.
