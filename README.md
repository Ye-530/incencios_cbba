# Riesgo de incendios en Cochabamba a 500 m

Sistema de machine learning que, dada una fecha, entrega el mapa de riesgo de incendio del
departamento de Cochabamba para esa semana, en celdas de unos 500 m, siguiendo CRISP-DM.

**Trabajar en Jupyter:** abra el [cuaderno inicial del proyecto](notebooks/01_problema/00_problema_y_recorrido.ipynb). Desde allí puede recorrer las seis fases de CRISP-DM, ejecutar el análisis, entrenar candidatos y generar un mapa.

[Monografía con resultados y figuras](docs/monografia/Monografia_Cochabamba.pdf) · [Perfil y árbol de problemas](docs/monografia/Perfil_Cochabamba.pdf)

**Tabla minable antes del entrenamiento.** El [cuaderno de preparación](notebooks/03_preparacion/02_preparacion.ipynb) une las fuentes por celda y semana y escribe la tabla en `data/processed/muestra/`. Cada fila tiene sus predictores en `muestra_X.npy` y su etiqueta, semana, año y posición en la malla en `muestra_meta.npz`. Ambos archivos comparten el orden de filas. El diccionario de columnas está en `muestra_info.json`. El [cuaderno de modelado](notebooks/04_modelado/03_modelado.ipynb) abre esa tabla y la divide por años.

- **Modo estacional:** cualquier fecha futura. Usa relieve, historial de focos hasta el
  año anterior, época del año y referencias climáticas estacionales.
- **Modo operativo:** la semana que empieza. Suma el clima ERA5-Land hasta el martes anterior y los focos hasta el domingo,
  incluido el fuego de viernes a domingo, que es el que más anticipa la semana.
- **Actualización semanal:** baja los datos nuevos, reentrena si cambiaron las fuentes y predice
  la semana; ver [Actualización semanal](#actualización-semanal).

La edición cartográfica y los códigos de la leyenda se declaran en [el manifiesto de MapBiomas Bolivia](incendios/mapbiomas_bolivia.json). El contorno urbano registra el activo y la clase utilizados. Cambiar la edición o la clase en el manifiesto regenera el contorno. Para 2025, la fracción urbana coincide celda por celda con el producto anual. Para 2024 el catálogo ofrece dos ediciones (3 y 4). El contorno procede de la edición 4 y se interpreta por separado de las fracciones anuales archivadas.

En el visor, la capa de vegetación natural y el contorno urbano se dibujan sobre toda la malla. El mapa, la leyenda y la ficha identifican el año de MapBiomas utilizado. Para una fecha futura se muestra como referencia el último año disponible. El panel también muestra las últimas fechas con registros en los archivos locales de clima y de focos por satélite.

El mapa semanal se genera con **boosting operativo**. En 98 semanas de prueba de 2024–2025 localizó el **38,32 %** de las celdas-semana con detección al priorizar el 5 % de la malla por semana. El bosque operativo alcanzó el **39,92 %** en la comparación retrospectiva. Para medir un cambio de algoritmo después de conocer esta prueba hacen falta semanas nuevas. [Comparación y gráfica](notebooks/05_evaluacion/04_evaluacion.ipynb).

En focos nuevos, el boosting operativo capturó el **16,92 %** en prueba, frente al **23,77 %** de la recurrencia y el **26,45 %** del boosting estacional. La diferencia puntual frente a la recurrencia fue positiva en validación, con un intervalo que incluye cero, y negativa en prueba. [Comparación semanal](notebooks/05_evaluacion/05_errores_y_calibracion.ipynb).

La reconstrucción para el 30 de noviembre contiene tres prioridades con actividad diurna recurrente en Quillacollo. [Revisión de las celdas y de la clasificación provisional de FIRMS](docs/experimentos/revision-fuentes-2026-12-03.md).

## Comparar candidatos para la vigilancia semanal

`python -m incendios seleccionar` compara los mapas operativos guardados de 2022–2023 en la malla completa.
Para un presupuesto semanal del 5 % del territorio, informa la captura total y la de focos nuevos, la
relación entre celdas esperadas y observadas, y diferencias frente al GBM con 4.000 remuestreos pareados
de semanas. Los intervalos describen variación entre semanas y pueden ser optimistas si varias semanas
pertenecen a un mismo episodio de fuego.

`python -m incendios seleccionar --red --cultivos` añade dos ensayos retrospectivos (2020–2021 y
2022–2023). Compara un GBM de tres semillas, un bosque aleatorio, una red neuronal tabular de 32 unidades
y el GBM con distancia a zonas agrícolas de MapBiomas. La distancia se calcula en celdas desde áreas
con al menos 25 % de cobertura agrícola. El ensayo aplica dos años de desfase; la fecha efectiva de
publicación de cada edición debe verificarse para una implantación operativa.

Cada ensayo entrena con los años anteriores, todas las filas de la muestra preparada para esos años. Evalúa todos
los positivos y la muestra guardada de negativos con pesos por semana. Estos resultados aproximan la captura
en toda la malla. Las variantes comparten filas, fechas y exclusiones. Los pilotos usan parámetros fijos y excluyen las capas sin edición histórica verificable, salvo la distancia agrícola en su ensayo exploratorio. Los modelos operativos se conservan durante los ensayos.
Para reproducirlos, las matrices de Git LFS deben estar descargadas (`git lfs pull`).



## Estructura

Sigue la convención de [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/):
los datos van dentro del proyecto y cada cosa tiene su carpeta.

```
incendios_cochabamba/
├── data/
│   ├── raw/            datos originales, tal como llegaron; el proyecto nunca los modifica
│   ├── external/       lo que baja `python -m incendios descargar`
│   ├── interim/        cachés: se pueden borrar y se rehacen solos
│   └── processed/      muestra de entrenamiento y predicciones de validación y prueba
├── models/             modelos entrenados
├── reports/            RESULTADOS.md, tablas, figuras, mapas, visor y predicciones semanales
├── notebooks/          análisis, preparación, entrenamiento, evaluación y emisión
├── incendios/          el paquete: malla, rásteres, focos, clima, variables, modelos, métricas…
│   └── pasos/          un módulo por comando (auditar, preparar, modelar, evaluar, predecir…)
├── tests/              pruebas automáticas
├── docs/               metodología, experimentos, bibliografía y monografía
├── credenciales.json   sus claves (no se comparte; está fuera de git)
└── pyproject.toml      dependencias e instalación
```

## Instalación (una vez)

Con Python 3.10 o posterior, desde la carpeta del proyecto:

```
python -m venv .venv
.venv\Scripts\activate             (Windows)
source .venv/bin/activate          (Linux o Mac)
python -m pip install -e ".[descargas]"
python -m incendios diagnostico
```

`pip install -e` instala las dependencias y deja el proyecto disponible desde cualquier carpeta;
`[descargas]` agrega los paquetes para bajar datos mejorados (sin eso: `pip install -e .`).

El diagnóstico dice qué claves, paquetes y datos hay, y qué falta.

- **PowerShell no deja activar el entorno** ("la ejecución de scripts está deshabilitada"): ejecute una
  vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, o no lo active y use su Python directo:
  `.venv\Scripts\python -m incendios diagnostico`.
- **PyCharm:** elija como intérprete `.venv\Scripts\python.exe` (Windows) o `.venv/bin/python`. Para
  ejecutar con el botón Run: *Run > Edit Configurations > + > Python*, cambie *Script* por *Module*,
  escriba `incendios` y, en *Script parameters*, el comando (por ejemplo `diagnostico`). Sin parámetros
  muestra la lista de comandos.

## Comandos

Todo se ejecuta igual en Windows, Linux o Mac: `python -m incendios <comando>`, con el entorno
activado. `python -m incendios` solo muestra la lista; `python -m incendios <comando> -h`, las opciones.
Cada comando es un archivo de `incendios/pasos/` que también se puede ejecutar directo, por ejemplo
`python incendios/pasos/predecir.py --fecha 2027-09-15` o, en PyCharm, clic derecho > Run (con el
proyecto instalado con `pip install -e`). `diagnostico` es `descargar.py` sin opciones.

| Fase de CRISP-DM | Comando | Qué hace | Tiempo aprox.* |
|---|---|---|---|
| — | `diagnostico` | Claves, paquetes y datos disponibles | segundos |
| — | `descargar --que mejorados` | Baja clima ERA5-Land, capas, caminos y focos nuevos | horas la 1.ª vez |
| 2. Comprensión de los datos | `auditar` | Mide la calidad de cada fuente; tablas y figuras | 1 min |
| 3. Preparación | `preparar` | Malla de 500 m, variables y muestra de entrenamiento | 2 min |
| 4. Modelado | `modelar --busqueda --ablacion` | Compara variantes y algoritmos, entrena los modelos finales | 50 min |
| 5. Evaluación | `evaluar` | Métricas sobre la malla completa, figuras y `RESULTADOS.md` | 17 min |
| 3 a 6, de una vez | `entrenar` | `preparar`, `modelar`, `evaluar` y `visor` seguidos | 50 min |
| 6. Despliegue | `predecir --fecha 2027-09-15` | Mapa de la semana de esa fecha | 1 min |
| 6. Despliegue | `visor` | Visor web `reports/visor_riesgo.html` | 2 min |
| Operación | `semana` | Actualización semanal (ver abajo) | minutos |
| Operación | `programar` | Deja la actualización semanal programada cada lunes | segundos |

\* En una PC de 2 núcleos y 8 GB de RAM, medido antes de que los modelos de prueba y los finales
promediaran tres semillas (25-nov-2026). Eso suma ocho GBM a `modelar` y hace más lenta la importancia
por permutación de `evaluar`: cuente con unos 20 a 30 minutos más en `entrenar`. Sin `--busqueda`,
`modelar` usa la variante ya elegida (`models/metadatos/seleccion.json`) y tardaba unos 37 min; sin `--ablacion`,
unos 28 min.

`models/` ya trae los modelos entrenados: puede ir directo a `predecir`. `evaluar` y `visor` necesitan
las predicciones en `data/processed/`. Para recuperar los datos descargados, la muestra de entrenamiento, los modelos y las predicciones desde el repositorio, instale Git LFS y ejecute `git lfs pull` después de clonar. Si las predicciones guardadas son de otro modelo o de otros datos, `modelar`
las vuelve a calcular solo, y `visor` lo avisa. Los modelos guardados dependen de la versión de scikit-learn con que se
entrenaron (`models/metadatos/versiones.json`): si `predecir` avisa o falla, reentrene con `entrenar`.

### Recuperación de archivos grandes

Para generar mapas de la versión descargada se necesitan los datos originales, las descargas y los modelos de despliegue. En un clon creado con `GIT_LFS_SKIP_SMUDGE=1`, se pueden recuperar solo esos objetos con `git lfs pull --include="data/raw/**,data/external/**,models/despliegue/**"`. La caché espacial se reconstruye desde las teselas y se valida por contenido. Para contrastar los mapas archivados, recupere sus GeoTIFF con `git lfs pull --include="reports/semanal/**/*.tif,reports/mapas/actual/**/*.tif"`. La reproducción histórica de la semana del 23 de noviembre requiere también `versiones/emision_2026-11-23/**`. Para volver a preparar o entrenar sin descargar resultados regenerables, use `python -m incendios entrenar --ablacion --rehacer` con los insumos disponibles. Las matrices de entrenamiento y puntuación se reconstruyen localmente. Una eliminación del árbol actual conserva las versiones almacenadas en el historial remoto.

### Predecir

```
python -m incendios predecir --fecha 2027-09-15                    # estacional
python -m incendios predecir --fecha 2026-11-30 --modo operativo   # usa focos anteriores al lunes y clima hasta el corte de publicación
python -m incendios predecir --anio 2027                           # calendario de las 52 semanas
```

Cada predicción escribe en `reports/mapas/`:

- `..._probabilidad.tif` y `..._clase.tif`: GeoTIFF en WGS 84 para abrir en QGIS o ArcGIS.
- `..._top100.csv`: las 100 celdas de mayor riesgo con latitud, longitud, municipio y provincia.
- `....png`: el mapa. `....json`: resumen y avisos.

Clases de riesgo (probabilidad de al menos un foco en la celda durante la semana):

| Clase | Probabilidad semanal |
|---|---|
| Muy alto | 1 % o más |
| Alto | 0,3 % a 1 % |
| Moderado | 0,1 % a 0,3 % |
| Bajo | 0,03 % a 0,1 % |
| Muy bajo | menos de 0,03 % |

La probabilidad media de una celda cualquiera en una semana cualquiera es 0,05 %, y casi ninguna
celda pasa del 5 %: "Muy alto" significa unas 20 veces más riesgo que la media, no que vaya a arder.
`reports/RESULTADOS.md` dice cuántas celdas de cada clase ardieron en los años de prueba.

## Datos

**`data/raw/`** tiene los datos originales (el zip `diplo.zip`), ordenados así:

| Carpeta | Qué tiene | En el zip original |
|---|---|---|
| `data/raw/geo/` | límites del departamento, provincias y municipios | `data/geo/` |
| `data/raw/detecciones_anuales_bolivia/` | focos VIIRS S-NPP 2012–2025 (`viirs-snpp_AAAA_Bolivia.csv`) | `descargas/` |
| `data/raw/terrain/` | teselas de relieve Copernicus DEM | `data/terrain/` |
| `data/external/experimentos/worldcover/` | referencia histórica de 2021, compartida con la reproducción de la emisión y el ensayo de sensibilidad | ESA WorldCover |
| `data/raw/weather/` | clima NASA POWER por provincia | `data/weather/` |
| `data/raw/historicos_cochabamba/` | focos del departamento (solo para la auditoría) | `data/fires/` |

**`data/external/`** recibe todo lo que se baja: focos nuevos (`focos/`), teselas que faltaban
(`terrain/`), clima ERA5-Land y POWER en malla nativa (`weather/`) y capas de Earth
Engine y caminos (`capas/`). Los focos y las teselas se leen de `raw` y `external` juntos; si un
archivo está en las dos, cuenta el de `external`.

### Datos mejorados

La descarga alimenta el inventario y los experimentos. El modelo operativo incorpora el clima y los focos. Las cinco capas territoriales de esta tabla y la cobertura WorldCover se excluyen del modelo desplegado.

| Dato | Fuente | Información disponible | Clave en `credenciales.json` |
|---|---|---|---|
| Clima de 11 km | ERA5-Land, Copernicus CDS | clima de 0,1° en vez de 0,5°: distingue valles, puna y trópico | `copernicus_cds.key` |
| Cicatrices de quema | MODIS MCD64A1, Earth Engine | qué ardió los años anteriores y hace cuántos años | `earth_engine.proyecto` |
| Deforestación | Hansen GFC v1.13, Earth Engine | pérdida de bosque reciente y acumulada | `earth_engine.proyecto` |
| Uso del suelo anual | MapBiomas Bolivia, Earth Engine | bosque, pasto, agricultura y conversión reciente, año por año | `earth_engine.proyecto` |
| Población | WorldPop, Earth Engine | personas en la celda y en su entorno | `earth_engine.proyecto` |
| Caminos | OpenStreetMap, Overpass | distancia a caminos y sendas, densidad de caminos | no necesita |
| Focos recientes | NASA FIRMS | S-NPP hasta su cierre y NOAA-20 después | `firms.map_key` |

FIRMS actualiza cada satélite por separado. Tras el cierre de S-NPP, la tarea semanal comprueba el avance de su producto estándar. `python -m incendios descargar --que focos` también permite revisar pasadas pendientes si el proveedor corrige datos sin cambiar su última fecha publicada.

La serie de MapBiomas conserva la colección 3 v2 hasta 2024 y usa la colección 4 v1 desde 2025. En esta última, el código 92 corresponde a superficie rocosa. El descargador comprueba la edición y la agrupación de clases de cada año antes de reutilizarlo. Los mapas con una fracción de cobertura incompleta se muestran como «sin dato» en las celdas afectadas. [Leyenda de la colección 4](https://bolivia.mapbiomas.org/wp-content/uploads/sites/5/2026/09/Leyenda_Code_Bolivia_Col4.pdf).

1. Complete `credenciales.json` (si no está, copie `credenciales.ejemplo.json` con ese nombre). Para
   Earth Engine va el **ID del proyecto de Google Cloud** registrado en Earth Engine (por ejemplo
   `pruebas-498417`), no una clave `AIza…`. La MAP_KEY de FIRMS es gratuita:
   https://firms.modaps.eosdis.nasa.gov/api/map_key/
2. `python -m incendios descargar --que mejorados --autenticar`. `--autenticar` abre el navegador una
   vez para iniciar sesión en Google (Earth Engine). El clima ERA5-Land de 2012 a hoy son unos 180
   pedidos mensuales que Copernicus atiende en cola: la primera vez tarda horas. Si se corta, vuelva a
   ejecutarlo y sigue donde quedó.
3. `python -m incendios semana` reentrena solo cuando las fuentes cambiaron: guarda la evaluación
   anterior en `reports/anteriores/AAAA-MM-DD/` y escribe `reports/comparacion.md` con el antes y el
   después.

Partes sueltas: `--que clima_era5`, `capas`, `caminos`, `focos`; sin cuenta, `--que teselas` (relieve
y cobertura que falten: con las teselas ya bajadas a `data/external/`, el relieve cubre todo el
departamento, antes solo el 68 %) y `--que clima` (NASA POWER en su malla nativa).

El [cuaderno de preparación](notebooks/03_preparacion/02_preparacion.ipynb) comprueba que cada clave celda-semana sea única y que cada semana pertenezca a un solo período. Antes de entrenar, se puede consultar el [perfil de los 115 predictores](reports/tablas/perfil_tabla_minable.csv), con faltantes, infinitos, extremos y cuartiles separados por entrenamiento, validación y prueba. Estos conteos describen la tabla preparada tras el muestreo semanal.

La tabla minable conserva las capas descargadas para poder auditarlas. En la preparación vigente se excluyen cobertura terrestre, población, caminos, uso del suelo, deforestación y quemas previas de ambos modelos. Las ediciones disponibles no acreditan qué habría conocido el analista antes de cada lunes histórico. El relieve sí se utiliza. El modelo operativo usa ERA5-Land con cinco días de retraso. Por ejemplo, para emitir un lunes, el límite de clima es el martes anterior.

La [huella del entrenamiento](models/metadatos/huella.json) registra la configuración y firmas del contenido meteorológico, de las detecciones y de los conteos nacionales del período de ajuste. Los datos posteriores sirven para predecir. El registro de compatibilidad identifica por SHA-256 los modelos publicados antes de esta mejora. La [selección](models/metadatos/seleccion.json) registra las variables excluidas y el ajuste elegido. Las [decisiones metodológicas](docs/metodologia/decisiones.md) explican los límites de la comparación.

### Comparar corridas

`INCENDIOS_DATOS` cambia la carpeta de datos de entrada (la que tiene `raw/` y `external/`) e
`INCENDIOS_SALIDAS` la carpeta donde va todo lo producido. Para comparar con y sin las mejoras:

```
INCENDIOS_CLIMA=power INCENDIOS_CAPAS=0 INCENDIOS_SALIDAS=corrida_base python -m incendios entrenar
python -m incendios entrenar
python -m incendios comparar --antes corrida_base/reports --despues reports
```

En Windows (PowerShell), defina cada variable antes: `$env:INCENDIOS_CAPAS="0"`. `INCENDIOS_CLIMA`
acepta `auto`, `era5` o `power`.

## Actualización semanal

La tarea creada con `python -m incendios programar` comprueba cada dos horas durante la jornada programada si sigue pendiente el mapa operativo. Al encontrarlo en el registro, termina antes de descargar. Una primera emisión estacional conserva su fecha y su archivo cuando posteriormente se genera el complemento operativo.


```
python -m incendios semana
```

1. Baja los focos nuevos, el clima ERA5-Land de los últimos meses (sin clave de Copernicus, NASA POWER) y,
   si salió un año nuevo, las capas de Earth Engine. Lo que falle se avisa y se sigue con lo que hay.
2. Si los datos ya no son los del entrenamiento (la primera vez que hay ERA5-Land o capas, por ejemplo),
   reentrena: `preparar`, `modelar` con ablación y `evaluar`. Puede tardar más de una hora; pasa solo
   cuando cambian las fuentes, no cada semana.
3. Predice la semana (lunes a domingo) en modo operativo, o estacional si los datos no llegan, y deja en
   `reports/semanal/AAAA-MM-DD/` el GeoTIFF, el PNG, el CSV con las 100 celdas de mayor riesgo y un resumen.
4. Regenera el visor, que agrega el **seguimiento**: lo que el modelo dijo cada semana del año en curso y,
   cuando la semana ya pasó, los focos que hubo.

Opciones: `--sin-descargar` (solo predecir), `--fecha AAAA-MM-DD` (otra semana), `--no-reentrenar`
(solo avisar), `--registro` (copia todo a `reports/semanal/registro.txt`). La primera emisión de cada semana agrega una línea
a `reports/semanal/registro.jsonl`. Al repetir la actualización se conserva esa emisión. La tabla `reports/tablas/seguimiento_mapas_archivados.csv` contrasta los mapas guardados con las detecciones de semanas ya cerradas y distingue las reconstrucciones.

Si el clima se retrasa, la primera entrega puede ser estacional. Al repetir `semana` con los insumos completos, se guarda la emisión operativa en `reports/semanal/complementos/AAAA-MM-DD/`. Ambas conservan su fecha y sus probabilidades. El seguimiento identifica la preparación y los días transcurridos desde el lunes.

WorldPop estima personas por píxel nativo de 3 segundos de arco. El agregado original de Earth Engine pondera cada contribución por la fracción de la celda de salida. Para mostrar habitantes por celda, el visor multiplica ese agregado por la razón de áreas entre ambas mallas (36 en esta malla de 0,005°). Distingue cero, valores inferiores a una décima de habitante y celdas sin datos. [Agregación de píxeles en Earth Engine](https://developers.google.com/earth-engine/guides/resample#reduce-resolution).

Para que corra solo cada lunes a las 07:40: `python -m incendios programar`. En Windows crea la tarea
en el Programador de tareas (la PC tiene que estar encendida a esa hora); en Linux o Mac muestra la
línea para `crontab -e`. Necesita haber instalado el proyecto con `pip install -e` (ver Instalación).

**Satélites.** NASA dejó de producir los focos de S-NPP el 2 de noviembre de 2026 a las 13:00 UTC. El
proyecto usa S-NPP hasta el 1 de noviembre y NOAA-20 desde el 2 (mismo instrumento, 375 m, órbita
parecida); la cadena está en `FUENTES_FOCOS`, en `incendios/config.py`. El modelo se entrenó con S-NPP,
y el cambio de sensor se estudió con una preparación anterior. Las cifras de ese ensayo se conservan en el [registro histórico](docs/experimentos/experimentos-2026-11-25.md). Cuando haya unos años de NOAA-20 propio, se puede reentrenar con
NOAA-20 de punta a punta (`descargar --que focos --noaa20-historico` baja la serie desde 2018).

**Claves.** `credenciales.json` está fuera de git y de los informes; no lo comparta ni lo suba a ningún
lado. Las variables de entorno `CDSAPI_KEY`, `EE_PROYECTO` y `FIRMS_MAP_KEY` lo reemplazan si prefiere no
guardar claves en archivos.

## Qué mide y qué no

- La variable objetivo son **focos de calor VIIRS**: incluyen chaqueos y quemas agrícolas, no solo
  incendios forestales. El 80 % está en el trópico (Chapare y Carrasco).
- Que una celda de 500 m "tenga fuego" en una semana depende mucho de qué satélite pasó mientras el
  fuego estaba activo: en 2024–2025, de las celdas-semana donde S-NPP vio fuego, NOAA-20 (el mismo
  instrumento, 50 minutos después) lo vio en la misma celda y semana solo en el 30 %. Eso pone un techo
  bajo al acierto celda por celda, y explica por qué las mejoras del modelo se miden en décimas.
- Se retiran las **fuentes de calor fijas** (hornos, chimeneas, antorchas de gas): celdas con
  detecciones en 10 o más semanas, casi siempre nocturnas. La lista está en
  `reports/tablas/auditoria_fuentes_fijas.csv`; los umbrales, en `incendios/config.py`.
- El modo estacional no sabe si el año será seco o húmedo: acierta dónde y en qué semanas, pero el
  nivel general puede quedar por encima o por debajo según el año.
- El modelo actual usa clima ERA5-Land, con celdas de unos 11 km: sirve para saber **cuándo**, no
  **dónde**, y sigue siendo mucho más grueso que la celda de 500 m. Sin ese archivo, el proyecto vuelve a
  NASA POWER (celdas de unos 55 km).
- El visor y el análisis descriptivo de vegetación usan cobertura anual de MapBiomas Bolivia. WorldCover 2021 se conserva como referencia del ensayo histórico de sensibilidad. El
  relieve cubre todo el departamento desde que se bajaron las teselas que faltaban.
- El fuego en la región depende sobre todo de la actividad humana: en la importancia por permutación el
  clima aporta poco frente al historial de fuego, la época del año y el fuego reciente.

## Pruebas

```
python -m pip install -e ".[pruebas]"
python -m pytest
```

Incluyen las pruebas contra la fuga de información: alteran focos y clima futuros y comprueban que
las variables de la semana predicha no cambian.
