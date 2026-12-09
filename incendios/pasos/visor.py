"""CRISP-DM fase 6 — Despliegue: visor web autónomo del mapa de riesgo.

Genera reports/visor_riesgo.html (un solo archivo, sin servidor ni internet para los datos):
  · modo operativo, 2024–2025: lo que el modelo habría dicho cada semana, con los focos que hubo;
  · modo estacional, 2024–2025: ídem;
  · modo estacional, año siguiente y subsiguiente al último con datos: calendario de riesgo;
  · modo operativo después de la prueba (seguimiento): reconstrucciones calculadas con el modelo final
    y los datos disponibles al generar el visor, y los focos que hubo cuando la semana ya pasó.

    python -m incendios visor
    python -m incendios visor --solo-contenido pagina.html   además, la página sin la cabecera
"""
import argparse
import base64
import gzip
import io
import json
from datetime import date
from pathlib import Path


import numpy as np
import pandas as pd
from PIL import Image

from incendios import clima, actualizacion, caminos as red_osm, capas, config, evaluacion as ev, flujo, prediccion
from incendios.tiempo import info_semana, inicio_semana, semana_de_fecha, semanas_de_anio

# WorldPop R2025A para Bolivia usa EPSG:4326, con píxeles de 3 segundos de arco.
PASO_WORLDPOP_GRADOS = 3 / 3600
PLANTILLA = Path(__file__).resolve().parents[1] / "visor_plantilla.html"
MARCA = "/*__DATOS__*/"
CABECERA = ('<!doctype html>\n<html lang="es">\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
N_TOP = 10


def png_b64(arr):
    """Arreglo uint8 2D -> PNG en escala de grises, en base64."""
    memoria = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).save(memoria, format="PNG", optimize=True)
    return base64.b64encode(memoria.getvalue()).decode("ascii")


def a_rejilla(ctx, valores, relleno=255):
    salida = np.full(ctx.malla.nfilas * ctx.malla.ncols, relleno, dtype=np.uint8)
    salida[ctx.idx] = valores
    return salida.reshape(ctx.malla.forma)


def entrada_semana(ctx, semana, prob, observadas=None, aviso=None):
    info = info_semana(semana)
    clase = ev.clases_de_riesgo(prob, config.UMBRALES_CLASES)
    orden = np.argsort(-prob, kind="stable")[:N_TOP]
    entrada = {
        "ini": str(info["inicio"]), "fin": str(info["fin"]), "anio": info["anio"], "sem": info["semana_anio"],
        "png": png_b64(a_rejilla(ctx, clase)),
        "esp": round(float(prob.sum()), 1),
        "cls": np.bincount(clase, minlength=5).tolist(),
        "top": [[round(float(ctx.lat[i]), 4), round(float(ctx.lon[i]), 4), round(float(prob[i]), 4),
                 int(ctx.municipio_id[i])] for i in orden],
    }
    if observadas is not None:
        celdas = ctx.idx[np.flatnonzero(observadas)]
        entrada["obs"] = np.diff(celdas, prepend=0).tolist()      # codificación por diferencias
        entrada["aciertos"] = np.bincount(clase[np.asarray(observadas, bool)], minlength=5).tolist()
    if aviso:
        entrada["aviso"] = aviso
    return entrada


def contornos(geojson, malla, decimales=1):
    """Polígonos en coordenadas de la rejilla (columna, fila), redondeadas para ahorrar espacio."""
    salida = []
    for entidad in geojson["features"]:
        geom = entidad["geometry"]
        poligonos = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        anillos = []
        for poligono in poligonos:
            for anillo in poligono:
                a = np.asarray(anillo, dtype=float)
                x = np.round((a[:, 0] - malla.oeste) / malla.celda, decimales)
                y = np.round((malla.norte - a[:, 1]) / malla.celda, decimales)
                puntos = np.column_stack([x, y])
                conservar = np.r_[True, np.any(np.diff(puntos, axis=0) != 0, axis=1)]
                anillos.append(puntos[conservar].ravel().tolist())
        salida.append(anillos)
    return salida


def mapas_archivados(carpeta):
    """Índice de mapas guardados por semana y modo, relativo al HTML de reports."""
    mapas = {}
    for resumen in sorted([*carpeta.glob("*/*.json"), *(carpeta / "complementos").glob("*/*.json")]):
        fecha = resumen.parent.name
        try:
            date.fromisoformat(fecha)
        except ValueError:
            continue
        for modo in ("operativo", "estacional"):
            mapa = resumen.with_suffix(".png")
            if resumen.stem == f"riesgo_{modo}_{fecha}" and mapa.is_file():
                mapas[f"{modo}_{fecha}"] = mapa.relative_to(carpeta.parent).as_posix()
    return mapas


def cartografia_local(malla, carpeta_osm):
    """Geometría vial en coordenadas de la malla del visor."""

    def respuestas():
        for archivo in sorted(carpeta_osm.glob("caminos_*.json.gz")):
            with gzip.open(archivo, "rt", encoding="utf-8") as f:
                elementos = json.load(f)["elements"]
            yield {"elements": [e for e in elementos if e.get("tags", {}).get("highway", "").removesuffix("_link")
                                in ("motorway", "trunk", "primary")]}

    carreteras = []
    for via in red_osm.leer(respuestas()):
        x = (via["lon"] - malla.oeste) / malla.celda
        y = (malla.norte - via["lat"]) / malla.celda
        puntos = np.round(np.column_stack([x, y]), 2)
        distintos = puntos[np.r_[True, np.any(np.diff(puntos, axis=0) != 0, axis=1)]]
        if len(distintos) > 1:
            carreteras.append(distintos.ravel().tolist())
    return {"carreteras": carreteras}


def inventario_variables(grupos, modelo):
    """Relaciona las columnas candidatas con las que recibió el estimador desplegado."""
    if modelo is None:
        return None
    activas = set(modelo.variables)
    return {grupo: {"usadas": [v for v in nombres if v in activas],
                    "excluidas": [v for v in nombres if v not in activas]}
            for grupo, nombres in grupos.items()}


def raster_medidas(valores, factor=1):
    """PNG RGB: dos canales conservan el entero; 65535 indica dato ausente."""
    validos = np.isfinite(valores)
    redondeados = np.rint(valores[validos] * factor)
    if np.any((redondeados < 0) | (redondeados >= 65535)):
        raise ValueError("Una medida excede la escala del visor")
    enteros = np.full(valores.shape, 65535, dtype=np.uint16)
    enteros[validos] = redondeados.astype(np.uint16)
    canales = np.stack([enteros >> 8, enteros & 255, np.zeros_like(enteros)], axis=-1).astype(np.uint8)
    return png_b64(canales)


def raster_poblacion(valores, lado_celda, lado_nativo):
    """WorldPop en EPSG:4326. reduceResolution(sum) ponderó por área de salida."""
    personas = valores * (lado_celda / lado_nativo) ** 2
    # Código 1 para un valor positivo inferior a 0,1. Códigos 2+ en décimas.
    codigos = np.where(personas > 0, np.where(personas < .1, 1, 1 + np.rint(10 * personas)), personas)
    return raster_medidas(codigos)


def medidas_territorio(ctx, estaticas, caminos, series):
    medidas = {"altitud": raster_medidas(estaticas["elev_media"]),
               "pendiente": raster_medidas(estaticas["pendiente"], 10),
               "poblacion": {}, "dias_secos": {}}
    if caminos:
        medidas["distancia"] = raster_medidas(caminos.estatica("dist_via_km"), 100)
    ruta = ctx.rutas.capas / "poblacion.npz"
    if ruta.is_file():
        poblacion = capas.cargar(ruta, ctx.malla)
        anios = {entrada["anio"] for semanas in series.values() for entrada in semanas}
        for anio in sorted(anios.intersection(poblacion.anios)):
            medidas["poblacion"][str(anio)] = raster_poblacion(
                poblacion.anual("poblacion", anio), ctx.malla.celda, PASO_WORLDPOP_GRADOS)
    indice = clima.VARS_ANTECEDENTE.index("dias_sin_lluvia")
    fechas = sorted({e["ini"] for semanas in series.values() for e in semanas})
    for fecha in fechas:
        semana = semana_de_fecha(fecha)
        if ctx.clima.disponible(semana):
            por_serie = ctx.clima.antecedente(semana)[:, indice:indice + 1]
            dias = ctx.constructor._a_celdas(por_serie).ravel()
            mapa = np.full(ctx.malla.forma, np.nan, dtype=np.float32)
            mapa.flat[ctx.idx] = dias
            medidas["dias_secos"][fecha] = raster_medidas(mapa)
    return medidas


def mapa_cobertura_anual(ruta, malla, anios):
    """Clase mayoritaria por celda; las mezclas y los datos ausentes conservan códigos propios."""
    if not ruta.is_file():
        return {}
    capa = capas.cargar(ruta, malla)
    clases = ("bosque", "natural", "pasto", "agricultura", "mosaico", "no_vegetado", "agua")
    mapas, vegetacion = {}, {}
    for anio in sorted({max((a for a in capa.anios if a <= y), default=0) for y in anios} - {0}):
        fracciones = np.stack([capa.anual(clase, anio) for clase in clases])
        validas = np.isfinite(fracciones).all(axis=0) & np.isclose(fracciones.sum(axis=0), 1, atol=.01, rtol=0)
        codigo = np.where(fracciones.max(axis=0) > .5, fracciones.argmax(axis=0), len(clases))
        mapas[str(anio)] = png_b64(np.where(validas, codigo, 255).astype(np.uint8))
        natural = fracciones[0] + fracciones[1]
        porcentaje = np.full(malla.forma, 255, dtype=np.uint8)
        porcentaje[validas] = np.rint(100 * np.clip(natural[validas], 0, 1)).astype(np.uint8)
        vegetacion[str(anio)] = png_b64(porcentaje)
    return {"cobertura_anual": mapas, "vegetacion_anual": vegetacion}


def mapa_urbano_anual(ruta, malla):
    if not ruta.is_file():
        return {}
    capa = capas.cargar(ruta, malla)
    salida = {}
    for anio in capa.anios:
        fraccion = capa.anual("urbano", anio)
        porcentaje = np.full(malla.forma, 255, dtype=np.uint8)
        validas = np.isfinite(fraccion)
        porcentaje[validas] = np.rint(100 * np.clip(fraccion[validas], 0, 1)).astype(np.uint8)
        salida[str(anio)] = png_b64(porcentaje)
    return salida


def contexto_prioridades(series, malla, caminos):
    """Consulta las capas en la celda de cada prioridad sin modificar sus probabilidades."""
    coordenadas = {(p[0], p[1]) for semanas in series.values() for semana in semanas for p in semana["top"]}
    if not coordenadas:
        return {}
    lat, lon = zip(*sorted(coordenadas))
    ids = malla.id_celda(lon, lat)
    if np.any(ids < 0):
        raise ValueError("Hay prioridades fuera de la malla del visor")
    distancia = (caminos.estatica("dist_via_km").ravel()[ids] if caminos is not None
                 else np.full(len(ids), np.nan))

    def valor(numero):
        return round(float(numero), 4) if np.isfinite(numero) else None

    return {int(celda): {"via_km": valor(km)}
            for celda, km in zip(ids, distancia)}


def cortes_locales(rutas):
    """Última fecha con registros en cada archivo local de observaciones."""
    series = {}
    for sensor in ("noaa20", "snpp"):
        archivos = sorted(rutas.focos_bajados.glob(f"viirs-{sensor}_*_Bolivia.csv"))
        series["VIIRS " + sensor.upper()] = (archivos, "acq_date")
    series["ERA5-Land"] = ([rutas.clima_era5], "fecha")
    fechas = {}
    for nombre, (archivos, columna) in series.items():
        extremos = (pd.to_datetime(bloque[columna]).max() for archivo in archivos if archivo.is_file()
                    for bloque in pd.read_csv(archivo, usecols=[columna], chunksize=200_000))
        fecha = max((f for f in extremos if pd.notna(f)), default=None)
        fechas[nombre] = fecha.date().isoformat() if fecha is not None else None
    return fechas


def opciones(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo-contenido", type=Path, metavar="RUTA",
                    help="guardar además la página sin la cabecera del documento, para plataformas que ponen la suya")
    return ap.parse_args(argv)


def main(argv=None):
    args = opciones(argv)
    generar(flujo.cargar_todo(), args.solo_contenido)


def generar(ctx, solo_contenido=None):
    geo = ctx.rutas.geo
    municipios_gj = json.loads((geo / "cochabamba_municipios.geojson").read_text(encoding="utf-8"))
    limite_gj = json.loads((geo / "cochabamba_limite.geojson").read_text(encoding="utf-8"))
    est = flujo.cargar_estaticas(ctx.malla, ctx.rutas, verboso=False)
    tablas = ctx.rutas.tablas
    resumen = json.loads((tablas / "evaluacion_resumen.json").read_text(encoding="utf-8"))
    evaluacion_vigente = bool(resumen.get("huella")) and not flujo.cambios_corrida(resumen["huella"], ctx.notas["huella"])
    if not evaluacion_vigente:
        print("  AVISO: las métricas de reports/tablas/evaluacion_resumen.json son de otra corrida (otra preparación, "
              "otros datos o un `evaluar` anterior): el panel «Qué tan bien acierta» y las frecuencias por clase del "
              "visor no corresponden a los mapas que muestra. Ejecute antes: python -m incendios evaluar")

    series = {}
    # 1) años de prueba: predicciones ya calculadas con modelos que no vieron esos años
    if not flujo.predicciones_vigentes(ctx.rutas.predicciones / "prueba", ctx.notas["huella"],
                                       ("gbm_operativo", "gbm_estacional")):
        print("  AVISO: las predicciones de prueba son de otro modelo o de otros datos; para que el visor "
              "muestre el modelo actual en 2024–2025, ejecute antes: python -m incendios modelar")
    pru = ev.cargar_predicciones(ctx.rutas.predicciones / "prueba")
    y = np.asarray(pru["y"])
    for regimen in ("operativo", "estacional"):
        prob = np.asarray(pru["pred"][f"gbm_{regimen}"])
        for k, semana in enumerate(pru["semanas"]):
            anio = info_semana(int(semana))["anio"]
            series.setdefault(f"{regimen}_{anio}", []).append(
                entrada_semana(ctx, int(semana), prob[k], observadas=y[k]))
        print(f"  {regimen}: {len(pru['semanas'])} semanas de prueba")

    # 2) calendario estacional de los años que vienen, con el modelo final
    modelo = prediccion.cargar_modelo(ctx.rutas.modelos, "estacional")
    ultimo = ctx.constructor.anio_ultimo_completo
    futuros = [ultimo + 1, ultimo + 2]
    for anio in futuros:
        for semana in semanas_de_anio(anio):
            r = prediccion.predecir(ctx, str(inicio_semana(semana)), "estacional", modelo=modelo)
            observadas = (ctx.constructor.etiquetas(semana)
                          if actualizacion.semana_completa(ctx, semana) and ctx.semana_valida(semana) else None)
            series.setdefault(f"estacional_{anio}", []).append(
                entrada_semana(ctx, semana, r["prob"], observadas=observadas, aviso=r["avisos"][0] if r["avisos"] else None))
        print(f"  estacional {anio}: calendario de {len(series[f'estacional_{anio}'])} semanas")

    # 3) seguimiento: el modelo operativo final, semana a semana, después de los años de prueba
    seguimiento = []
    try:
        modelo_op = prediccion.cargar_modelo(ctx.rutas.modelos, "operativo")
    except (FileNotFoundError, RuntimeError) as error:
        modelo_op = None
        print(f"  seguimiento: sin modelo operativo ({error})")
    if modelo_op is not None:
        ultima_de_prueba = int(np.max(pru["semanas"]))
        for semana in [s for s in actualizacion.semanas_operativas(ctx, config.ANIOS_PRUEBA[1] + 1)
                       if s > ultima_de_prueba]:
            r = prediccion.predecir(ctx, str(inicio_semana(semana)), "operativo", modelo=modelo_op)
            observadas = ctx.constructor.etiquetas(semana) if actualizacion.semana_completa(ctx, semana) and ctx.semana_valida(semana) else None
            anio = info_semana(semana)["anio"]
            series.setdefault(f"operativo_{anio}", []).append(entrada_semana(
                ctx, semana, r["prob"], observadas=observadas, aviso=" ".join(r["avisos"]) or None))
            if anio not in seguimiento:
                seguimiento.append(anio)
        if seguimiento:
            print(f"  operativo {seguimiento}: seguimiento de "
                  f"{sum(len(series[f'operativo_{a}']) for a in seguimiento)} semanas")

    m = ctx.malla
    t_pru = resumen["modelos_prueba"]
    ruta_vias = ctx.rutas.capas / "caminos.npz"
    caminos = capas.cargar(ruta_vias, m) if ruta_vias.exists() else None
    datos = {
        **cartografia_local(m, ctx.rutas.capas / "osm"),
        **mapa_cobertura_anual(ctx.rutas.capas / "cobertura.npz", m,
                                             {e["anio"] for semanas in series.values() for e in semanas}),
        "umbral_contorno_urbano": config.UMBRAL_CONTORNO_URBANO,
        "urbano_anual": mapa_urbano_anual(ctx.rutas.capas / "visor" / "urbano.npz", m),
        "medidas": medidas_territorio(ctx, est, caminos, series),
        "variables_despliegue": {modo: inventario_variables(ctx.constructor.grupos(modo), ajuste)
                                for modo, ajuste in (("operativo", modelo_op), ("estacional", modelo))},
        "territorio": contexto_prioridades(series, m, caminos),
        "evaluacion_vigente": evaluacion_vigente,
        "cortes_locales": cortes_locales(ctx.rutas),
        "fecha_vias": caminos.meta.get("bajado") if caminos else None,
        "generado": str(date.today()),
        "malla": {"oeste": m.oeste, "norte": m.norte, "celda": m.celda, "ncols": m.ncols, "nfilas": m.nfilas},
        "umbrales": list(config.UMBRALES_CLASES),
        "municipios": ctx.municipios,
        "provincia_de_municipio": ctx.provincia_de_municipio,
        "raster_municipio": png_b64(a_rejilla(ctx, ctx.municipio_id.astype(np.uint8))),
        "contorno_municipios": contornos(municipios_gj, m),
        "contorno_departamento": contornos(limite_gj, m),
        "series": series,
        "mapas_archivados": mapas_archivados(ctx.rutas.semanal),
        "anios_prueba": list(config.ANIOS_PRUEBA),
        "anios_futuros": futuros,
        "anios_seguimiento": seguimiento,
        "ultimo_anio_con_focos": ultimo,
        "ultima_fecha_focos": ctx.notas["ultima_fecha_focos"],
        "clima_operativo": {"fuente": ctx.clima.fuente, "retraso_dias": ctx.clima.retraso},
        "fuentes_fijas": int(ctx.fuentes["en_departamento"].sum()),
        "desempeno": {
            nombre: {k: t_pru[nombre][k] for k in ("captura_1", "captura_5", "captura_10", "area_50", "area_80",
                                                   "roc_auc", "pr_auc", "captura_nuevos_5") if k in t_pru[nombre]}
            for nombre in ("gbm_operativo", "bosque_operativo", "gbm_estacional", "provincia", "recurrencia") if nombre in t_pru},
        "clases_prueba": resumen["clases"],
    }
    escribir_visor(datos, ctx.rutas.visor, solo_contenido)


def escribir_visor(datos, destino, solo_contenido=None):
    """Escribe el visor autónomo a partir del mismo conjunto de mapas y métricas."""
    html = PLANTILLA.read_text(encoding="utf-8")
    if MARCA not in html:
        raise RuntimeError(f"La plantilla no contiene la marca {MARCA}")
    carga = json.dumps(datos, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    contenido = html.replace(MARCA, carga)
    destino.write_text(CABECERA + contenido, encoding="utf-8")
    print(f"Visor: {destino}  ({destino.stat().st_size / 1e6:.1f} MB, {sum(len(v) for v in datos['series'].values())} mapas semanales)")
    if solo_contenido:
        solo_contenido.write_text(contenido, encoding="utf-8")
        print(f"Contenido sin cabecera: {solo_contenido}")


if __name__ == "__main__":
    main()
