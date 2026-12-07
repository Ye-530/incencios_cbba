# Modelos de riesgo de Cochabamba

**Para generar un mapa**, abra el [cuaderno de despliegue](../notebooks/06_despliegue/05_despliegue.ipynb). El cuaderno carga el modelo de la carpeta de despliegue. Un archivo `.joblib` guarda un modelo ajustado o un calibrador en formato binario. Se utiliza desde Python. Las tablas para lectura se encuentran en [resultados](../reports/tablas/).

| Carpeta | Contenido y uso |
|---|---|
| [despliegue](despliegue/) | Los dos modelos finales. El operativo incorpora focos y clima recientes para la semana que comienza. El estacional usa la época y antecedentes para planificación. |
| [validacion](validacion/) | Modelos candidatos ajustados con 2015–2021 y comparados en 2022–2023. Los nombres indican algoritmo y modo. |
| [prueba](prueba/) | Modelos ajustados hasta 2023 y evaluados con observaciones de 2024–2025. Esta carpeta guarda estimadores; las predicciones correspondientes viven en `data/processed/predicciones/prueba/`. |
| [ablacion](ablacion/) | Ajustes de la preparación vigente, evaluados en validación. Solo se retiran grupos con variables utilizadas por el modelo completo. Cada nombre empieza por `sin_` e indica el grupo de variables retirado. |
| [calibracion](calibracion/) | Calibradores ajustados en validación para estudiar si cambian el nivel de las probabilidades. El generador usa la configuración que lleva cada modelo final. |
| [metadatos](metadatos/) | Archivos de texto JSON que describen el entrenamiento y el entorno. |

### Cómo leer los metadatos

- [Selección](metadatos/seleccion.json) registra la variante elegida, las variables excluidas y el número de iteraciones por modo. La lista de búsqueda queda vacía si en esa corrida se usó una configuración predeterminada.
- [Huella](metadatos/huella.json) describe las fuentes, capas y variables que el programa compara para decidir si corresponde reentrenar. Incluye firmas del contenido del clima y de los focos anteriores al corte ISO, además de las capas, límites y teselas usados. Los datos recientes de una semana posterior pueden actualizar el pronóstico sin modificar la tabla histórica.
- [Insumos publicados](metadatos/insumos_publicados.json) vincula los modelos de la corrida archivada con estas firmas. Se utiliza únicamente si los bytes del modelo coinciden con su SHA-256 publicado. Los ajustes nuevos guardan sus firmas directamente.
- [Versiones](metadatos/versiones.json) registra Python y las bibliotecas usadas para guardar los modelos. Sirve para diagnosticar incompatibilidades al abrirlos en otro entorno.

### Qué significan los nombres

`gbm` son árboles entrenados por *gradient boosting*, `bosque` es un bosque aleatorio y `logistica` es una regresión logística. `provincia` identifica la referencia provincial. `operativo` y `estacional` indican qué información puede utilizar el modelo.

**Revisión temporal.** La huella del entrenamiento corregido incluye el campo `preparacion`. Si falta ese campo, el archivo corresponde al protocolo anterior. La ubicación en una carpeta describe la función del archivo y es independiente de su antigüedad.
