# Revisión de prioridades térmicas de Cochabamba

## Tres prioridades en Quillacollo

Se contrastaron las tres primeras celdas del mapa reconstruido para la semana del 30 de noviembre de 2026 con el histórico VIIRS. En conjunto tienen 38 detecciones, todas diurnas, entre octubre y febrero. De ellas, 29 pasan los filtros de confianza y tipo. La tabla distingue la primera detección registrada y la primera que supera los filtros. La mediana de potencia radiativa entre las detecciones aceptadas por celda oscila entre 4,74 y 5,43 MW. La regla del proyecto exige al menos un 80 % de detecciones nocturnas, por lo que este patrón queda fuera de su alcance. [Conteo, coordenadas y fecha de imagen por celda](../../reports/tablas/revision_prioridades_quillacollo.csv).

En el mosaico óptico se distinguen calles, construcciones y parcelas abiertas. Las imágenes WorldView-3 de Vantor corresponden al 16 de abril y al 4 de octubre de 2023. Permiten describir el entorno. La distancia temporal respecto de las detecciones impide identificar qué las produjo o atribuirlas a una instalación. Se conservan las tres prioridades con esta observación. Para resolver el origen se requiere una observación contemporánea o verificación en terreno. [Imagen del área](https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=-66.266,-17.397,-66.249,-17.385&bboxSR=4326&imageSR=4326&size=850,600&format=jpg&f=image).

### Cobertura y red vial en las tres prioridades

Con MapBiomas Bolivia 2025, la vegetación natural ocupa el 0,0 %, 0,7 % y 2,6 % de las celdas 179183, 179738 y 179737. La clase urbana ocupa el 99,8 %, 93,0 % y 81,0 %, respectivamente. Una vía cartografiada en OpenStreetMap cruza cada celda según la descarga del 24 de noviembre de 2026. Son referencias espaciales posteriores a parte de las detecciones. Para determinar el origen de una anomalía térmica se necesita evidencia de esa fecha. El [visor](../../reports/visor_riesgo.html) muestra el año de cobertura utilizado en cada ficha.

## Contraste de la clasificación FIRMS en la celda 186437

El histórico contiene 320 detecciones de tipo 2, todas nocturnas, entre febrero de 2012 y julio de 2026. En el archivo provisional hay cuatro detecciones aceptadas el 31 de agosto, el 21 y el 26 de septiembre y el 12 de octubre de 2026. Cubren tres semanas. El producto casi en tiempo real carece de la columna de tipo y el importador asigna provisionalmente 0. Cuando llega el producto estándar, el tipo puede cambiar.

El 3 de diciembre se consultó el producto estándar de FIRMS. Se pudo emparejar la observación del 31 de agosto por fecha, hora y posición (diferencia inferior a 0,001°). En el producto estándar es de tipo 2, otra fuente terrestre estacionaria. Las tres observaciones posteriores quedaban fuera del período publicado. El resultado confirma una reclasificación y deja tres pendientes. El mapa fechado conserva los insumos utilizados al reconstruirlo. [Datos y productos de NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/download/).

### Comprobación del 8 de diciembre en el archivo anual de Bolivia

En la celda 186437, el CSV activo de S-NPP ya contiene la observación estándar del 31 de agosto (05:38 UTC, tipo 2). Las del 21 y 26 de septiembre y el 12 de octubre conservan la versión 2.0NRT y el tipo 0 provisional. La copia archivada del 23 de noviembre permite contrastar las cuatro por fecha, hora y coordenadas.

Al revisar el archivo nacional se recuperaron de esa copia 305 detecciones provisionales del 4 de agosto y 486 del 5 de agosto. Una nueva consulta al producto estándar S-NPP para ambos días devolvió cero registros en el recuadro de Bolivia. La actualización conserva las pasadas provisionales pendientes y vuelve a comprobarlas cuando el catálogo ofrece el producto estándar para esas fechas. Estas cantidades corresponden a detecciones satelitales en el país.

La emisión del 7 de diciembre se conserva tal como se publicó en el commit `8e36607`. En el contraste del 8 de diciembre, tras recuperar las pasadas del 4 y 5 de agosto, 410 de las 185.072 celdas tienen una probabilidad distinta de la guardada en el GeoTIFF. La mayor diferencia absoluta es de 0,00291 puntos porcentuales. Ninguna celda cambia de clase. El corte de entrenamiento es anterior a agosto de 2026 y la firma sigue coincidiendo con la del modelo.

### Recuperación de la pasada nocturna del 6 de agosto

En la revisión del 9 de diciembre se cotejó el archivo anual de S-NPP con la copia archivada antes de la sustitución por el producto estándar. El 6 de agosto se conservaron las 391 detecciones diurnas del estándar y se recuperaron las 293 nocturnas provisionales. Siete registros recuperados caen en Cochabamba. La auditoría actualizada cuenta 332 detecciones en agosto. El registro provisional conserva su versión FIRMS para que pueda revisarse cuando se distribuya el producto estándar de esa pasada.

### Mapas recalculados con la recuperación completa

El 9 de diciembre se comparó el GeoTIFF archivado de cada semana con la predicción obtenida usando los focos recuperados y el mismo boosting operativo. Se contrastaron las 185.072 celdas del departamento.

| Semana | Archivo de referencia | Celdas con probabilidad distinta | Mayor diferencia absoluta (puntos porcentuales) | Celdas que cambiaron de clase |
|---|---|---:|---:|---:|
| 30 de noviembre | Reconstrucción archivada | 156 | 0,01473 | 8 |
| 7 de diciembre | Emisión registrada | 554 | 0,00385 | 0 |

El cuaderno de despliegue escribe los recálculos en `reports/mapas/recalculos/`. Los GeoTIFF de referencia conservan la información que estaba disponible al generarlos. Las observaciones posteriores al entrenamiento cambian los predictores recientes de estas semanas. La tabla minable y las etiquetas utilizadas en la evaluación 2024–2025 coinciden byte a byte con las publicadas antes de esta recuperación.
