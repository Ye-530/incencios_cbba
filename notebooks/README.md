# Cuadernos del proyecto

Abra [Riesgo de incendios en Cochabamba](01_problema/00_problema_y_recorrido.ipynb) para recorrer las seis fases de CRISP-DM. Cada cuaderno contiene el código, la interpretación y las salidas de su fase.

Desde la raíz del proyecto y con el entorno activado, ejecute:

```shell
python -m pip install -e ".[notebooks]"
python -m jupyterlab notebooks
```

Para ejecutar las celdas con matrices grandes, recupere los archivos con `git lfs pull`. En VS Code puede abrir los archivos directamente y seleccionar el kernel del proyecto.

En la fase de modelado, [aporte de seis capas territoriales](04_modelado/04_aporte_capas_territoriales.ipynb) compara una incorporación por vez e incluye un control con cartografía vial anterior al entrenamiento.

La copia de referencia del [mapa de la semana del 23 de noviembre de 2026, emitido el miércoles 25](../reports/semanal/2026-11-23/) se conserva junto al registro semanal. El cuaderno de despliegue puede reproducirlo con los insumos de `versiones/emision_2026-11-23/`. Su salida de comprobación queda en `reports/mapas/historico/` como archivo local.
