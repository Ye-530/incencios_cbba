# Experimentos para mejorar el modelo (25 de noviembre de 2026)

**Ensayo histórico.** Este documento conserva la preparación y los resultados del 25 de noviembre. Las mediciones de la preparación vigente se publican en [Resultados](../../reports/RESULTADOS.md).


Se probó qué cambios mejoran de verdad el modelo. Todas las variantes se midieron sobre la malla
completa, ranking dentro de cada semana, igual que `RESULTADOS.md`. Para elegir se usó la validación
(entrenando 2015–2021 y midiendo 2022–2023). La candidata final se confirmó en un segundo período
(entrenando 2015–2019 y midiendo 2020–2021) y con dos semillas. Los años de prueba 2024–2025 se usaron
una sola vez, al final, con lo ya elegido.

## Lo primero: cuánto se mueven las métricas por azar

Con dos años de validación, la captura al 5 % se mueve hasta **1,3 puntos** con solo cambiar la
semilla del GBM (validación 2020–2021: 43,1 % y 44,4 %; validación 2022–2023: 38,7 % y 38,1 %).
Remuestreando semanas, el intervalo al 95 % de una diferencia entre dos variantes es de unos
**±3 puntos**: dos semanas de mucho fuego pesan más que todo el resto. Por eso una variante solo
cuenta como mejora si gana en los dos períodos y con las dos semillas.

## Resultados

### Se integró: fuego de los últimos días

Variables nuevas del modo operativo: celdas con fuego de viernes a domingo de la semana anterior
(en la celda, en 3×3, 11×11 y 41×41 celdas), con fuego el domingo (11×11) y total del departamento
de viernes a domingo. El fuego de los últimos días anticipa la semana mejor que el de toda la semana.

| Período de validación | Semilla | PR-AUC | Captura 1 % | Captura 5 % | Captura 10 % | Área para 50 % |
|---|---|---|---|---|---|---|
| 2022–2023 | 42 | 0,0157 → 0,0163 | 13,8 → 15,7 | 38,7 → 39,7 | 57,2 → 58,5 | 7,8 → 7,5 |
| 2022–2023 | 7 | 0,0161 → 0,0158 | 13,6 → 14,3 | 38,1 → 39,0 | 56,7 → 58,8 | 8,0 → 7,6 |
| 2020–2021 | 42 | 0,0130 → 0,0149 | 14,0 → 14,9 | 43,1 → 44,3 | 64,9 → 65,5 | 6,4 → 6,2 |
| 2020–2021 | 7 | 0,0134 → 0,0151 | 14,1 → 14,8 | 44,4 → 44,0 | 65,4 → 66,0 | 6,2 → 6,2 |

Mejora la captura al 1 % y al 10 % en los cuatro casos, y la del 5 % y el PR-AUC en tres de cuatro.

### Se integró: promedio de tres semillas

Promediar la probabilidad de un GBM por semilla dio, en los cuatro casos, un resultado igual o mejor
que la mejor de las dos semillas sola, siempre en PR-AUC y captura al 10 %. Con las dos mejoras juntas
(promedio de dos semillas), frente al modelo anterior:

| Período | Captura 5 % | Captura 10 % | PR-AUC |
|---|---|---|---|
| 2022–2023 | 38,7 → 40,1 | 57,2 → 59,4 | 0,0157 → 0,0165 |
| 2020–2021 | 43,1 → 44,3 | 64,9 → 66,4 | 0,0130 → 0,0156 |

Con una tercera semilla (2026), en validación 2022–2023 el promedio de tres dio lo mismo que el de
dos (captura al 5 % 40,1 % en ambos; PR-AUC 0,0163 y 0,0165) y más que cualquier semilla sola (39,0 a
39,7 %). Los modelos de prueba y los finales promedian tres semillas (`config.SEMILLAS_GBM`). La fase de
validación y la ablación siguen con una, para que sus comparaciones sean parejas y no triplicar su tiempo.

### Se descartó

| Idea | Resultado en validación 2022–2023 (captura 5 %, PR-AUC) |
|---|---|
| Ubicación (latitud y longitud de la celda) e historial extra (años desde el último fuego, años con fuego, máximo anual) | estacional 33,0 → 31,9 y 0,0115 → 0,0107; en el operativo, junto con la intensidad, 38,7 → 37,1 |
| Intensidad del fuego reciente (detecciones, FRP, semanas desde el último fuego) | 38,7 → 38,2 y 0,0157 → 0,0147 |
| Días de satélite de la semana anterior | tenía una fuga: depende del lunes de la semana predicha (lo encontró la revisión independiente) |
| Suavizado espacial de las probabilidades | igual o peor (3×3 con peso 0,5: 38,5; con peso 1: 37,5) |
| Mezcla GBM + bosque aleatorio | 39,1 y 0,0163: menos que el fuego de los últimos días y suma un modelo de 4 MB |
| Unión de satélites S-NPP + NOAA-20 como focos y como objetivo | contra los focos S-NPP: 38,2 y 0,0136; contra la unión, igual que el modelo S-NPP |

La ubicación y el historial que crece con el registro (desde 2012) son además riesgosos: con las mismas
celdas en entrenamiento y validación, la validación temporal no puede detectar que el modelo memorice
lugares, y "3 años con fuego" significa cosas distintas en 2015 y en 2026.

## Resultado final en los años de prueba (2024–2025)

Con lo elegido en validación (fuego de los últimos días y promedio de tres semillas), reentrenado con
`python -m incendios entrenar --ablacion --rehacer` y medido una sola vez en 2024–2025:

| Modo | Métrica | Antes | Ahora |
|---|---|---:|---:|
| Operativo | Captura 1 % | 12,2 % | 14,7 % |
| Operativo | Captura 5 % | 39,2 % | 40,6 % |
| Operativo | Captura 10 % | 62,0 % | 64,0 % |
| Operativo | Área para capturar el 50 % | 7,1 % | 6,8 % |
| Operativo | PR-AUC | 0,0125 | 0,0207 |
| Estacional | Captura 5 % | 32,8 % | 32,8 % |
| Estacional | PR-AUC | 0,0097 | 0,0101 |

El modo estacional no tiene fuego reciente, así que solo cambia por el promedio de semillas. El nivel
de las probabilidades queda donde estaba: el modelo operativo espera 1,14 celdas con fuego por cada una
observada (antes 1,17).

En la ablación oficial de `RESULTADOS.md` (validación 2022–2023, una semilla), quitar el fuego de los
últimos días baja la captura al 5 % 0,8 puntos y la del 10 % 1,5 puntos; en la importancia por
permutación es el tercer grupo, después del fuego reciente y del historial. Las demás filas de esa
ablación cambian menos de lo que se mueve una semilla (hasta 1,3 puntos): no hay que leerlas como
mejoras o pérdidas reales.

## Satélites: el cambio de S-NPP a NOAA-20

NASA dejó de producir S-NPP el 2 de noviembre de 2026. Con la serie NOAA-20 bajada de FIRMS desde abril
de 2018 se midió en 2024–2025 qué pasa cuando el modelo recibe focos NOAA-20 y se lo juzga contra focos NOAA-20:

| Modelo | PR-AUC | Captura 5 % | Captura 10 % | Esperadas / observadas |
|---|---|---|---|---|
| Entrenado con S-NPP (el de siempre) | 0,0145 | 39,4 % | 63,5 % | 1,13 |
| Reentrenado con NOAA-20 desde abril de 2018 | 0,0156 | 40,0 % | 63,8 % | 1,17 |

El modelo entrenado con S-NPP sigue funcionando con NOAA-20: el cambio de satélite no lo rompe.
Reentrenar con NOAA-20 gana poco, así que se mantiene la cadena actual (`config.FUENTES_FOCOS`).

Un dato que explica por qué acertar la celda exacta es tan difícil: en 2024–2025, de las 8.197
celdas-semana donde S-NPP vio fuego, NOAA-20 vio fuego en la misma celda y la misma semana solo en el
**30 %**, aunque en total ve parecido (8.902). Los dos instrumentos son iguales y pasan con unos 50
minutos de diferencia: buena parte de qué celda "tiene fuego" depende de qué satélite pasó mientras
el fuego estaba activo.

## Cómo se hizo

Las variantes se entrenaron sobre una misma muestra caso-control (las mismas filas para todas) con el
mismo número de árboles, y se puntuó la malla completa de cada semana de validación. Las diferencias
por semana se remuestrearon (4.000 réplicas) para el intervalo de confianza. La revisión de fugas la
hicieron tres revisores independientes (fugas, errores numéricos, uso operativo); cada hallazgo lo
verificaron dos escépticos que intentaron refutarlo.


## Seguimiento del 30 de noviembre: selección según el objetivo

> **Alcance histórico.** Este seguimiento utilizó la preparación anterior. Con la preparación causal, en validación el bosque operativo capturó el 39,97 % y el boosting el 37,46 % al vigilar el 5 % de la malla. Para focos nuevos las capturas fueron 17,74 % y 16,70 %, respectivamente. El boosting sigue siendo el algoritmo del mapa publicado. [Resultados de validación](../../reports/tablas/revision_temporal/modelos_validacion.csv).

En las 101 semanas de validación 2022–2023 se recalculó la captura dentro del 5 % de celdas
priorizadas cada semana. En la malla completa, el bosque superó al GBM de una semilla en 1,33 puntos
para todas las celdas con fuego (IC 95 % por semanas de −1,35 a +5,67). Para focos nuevos, el bosque
perdió 2,62 puntos (de −4,80 a −0,44). Con la preparación de ese ensayo se decidió conservar el boosting.

Para comparar una red neuronal tabular y el GBM de tres semillas, se entrenaron ambos con las mismas
filas anteriores a cada período de evaluación. Se conservaron todos los positivos y hasta 100.000
negativos en entrenamiento. En validación se usaron todos los positivos y los negativos muestreados
por semana, ponderados para representar la superficie completa. Las cifras siguientes son estimaciones
del piloto. Su GBM de referencia se entrenó con menos negativos que el modelo desplegado.

| Validación | Modelo | Captura total al 5 % | Captura de nuevos al 5 % | Celdas esperadas / observadas |
|---|---|---:|---:|---:|
| 2020–2021 | GBM | 44,68 % | 23,49 % | 0,78 |
| 2020–2021 | Bosque | 42,77 % | 19,38 % | 0,77 |
| 2020–2021 | Red neuronal | 42,15 % | 27,86 % | 1,58 |
| 2022–2023 | GBM | 39,87 % | 18,74 % | 0,69 |
| 2022–2023 | Bosque | 36,03 % | 14,18 % | 0,69 |
| 2022–2023 | Red neuronal | 37,67 % | 19,61 % | 1,14 |

La red capturó menos focos en conjunto en ambos períodos. En focos nuevos, su ventaja fue de 4,37
puntos en el primero (IC 95 % de +0,69 a +9,37) y de 0,87 en el segundo (de −1,46 a +3,40).
La red alcanzó el máximo de 40 iteraciones en ambos entrenamientos. La conclusión se limita a esta
arquitectura tabular y a ese presupuesto de entrenamiento. Las semanas futuras archivadas permitirán
comprobar si la ventaja para focos nuevos persiste. El comando reproducible es
`python -m incendios seleccionar --red`.

El piloto con MapBiomas añadió la distancia a una celda con al menos 25 % de agricultura. Se usó el
último mapa anual con dos años de desfase y se conservaron las demás variables. En 2020–2021 la
captura general subió de 44,68 % a 44,94 % (diferencia +0,26 puntos, IC 95 % de −0,23 a +0,74);
en 2022–2023 pasó de 39,87 % a 40,32 % (+0,46 puntos, de −0,18 a +0,98). Para focos nuevos ganó
0,11 y 0,42 puntos, también con intervalos que incluyen cero. La variable queda disponible para
experimentación mediante `python -m incendios seleccionar --cultivos`.
