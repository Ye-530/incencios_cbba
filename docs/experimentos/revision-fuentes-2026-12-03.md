# Revisión de prioridades térmicas de Cochabamba

## Tres prioridades en Quillacollo

Se contrastaron las tres primeras celdas del mapa reconstruido para la semana del 30 de noviembre de 2026 con el histórico VIIRS. En conjunto tienen 38 detecciones, todas diurnas, entre octubre y febrero. De ellas, 29 pasan los filtros de confianza y tipo. La mediana de potencia radiativa por celda oscila entre 4,74 y 5,43 MW. La regla del proyecto exige al menos un 80 % de detecciones nocturnas, por lo que este patrón queda fuera de su alcance. [Conteo, coordenadas y fecha de imagen por celda](../../reports/tablas/revision_prioridades_quillacollo.csv).

En el mosaico óptico se distinguen calles, construcciones y parcelas abiertas. Las imágenes WorldView-3 de Vantor corresponden al 16 de abril y al 4 de octubre de 2023. Permiten describir el entorno. La distancia temporal respecto de las detecciones impide identificar qué las produjo o atribuirlas a una instalación. Se conservan las tres prioridades con esta observación. Para resolver el origen se requiere una observación contemporánea o verificación en terreno. [Imagen del área](https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=-66.266,-17.397,-66.249,-17.385&bboxSR=4326&imageSR=4326&size=850,600&format=jpg&f=image).

### Cobertura y red vial en las tres prioridades

La capa WorldCover 2021 registra un 8,5 %, 12,4 % y 28,2 % de vegetación en las celdas 179183, 179738 y 179737, respectivamente. La superficie construida ocupa un 90,2 %, 87,0 % y 70,8 %. Una vía cartografiada en OpenStreetMap cruza cada celda según la descarga del 24 de noviembre de 2026. La coincidencia espacial describe un entorno mixto y deja abierto el origen de cada detección. Estas cifras documentan la revisión histórica con WorldCover. El [visor](../../reports/visor_riesgo.html) ahora consulta MapBiomas para la cobertura natural y la clase urbana del año que identifica en el mapa. La vegetación natural suma bosque y vegetación natural no boscosa.

## Contraste de la clasificación FIRMS en la celda 186437

El histórico contiene 320 detecciones de tipo 2, todas nocturnas, entre febrero de 2012 y julio de 2026. En el archivo provisional hay cuatro detecciones aceptadas el 31 de agosto, el 21 y el 26 de septiembre y el 12 de octubre de 2026. Cubren tres semanas. El producto casi en tiempo real carece de la columna de tipo y el importador asigna provisionalmente 0. Cuando llega el producto estándar, el tipo puede cambiar.

El 3 de diciembre se consultó el producto estándar de FIRMS. Se pudo emparejar la observación del 31 de agosto por fecha, hora y posición (diferencia inferior a 0,001°). En el producto estándar es de tipo 2, otra fuente terrestre estacionaria. Las tres observaciones posteriores quedaban fuera del período publicado. El resultado confirma una reclasificación y deja tres pendientes. El mapa fechado conserva los insumos utilizados al reconstruirlo. [Datos y productos de NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/download/).
