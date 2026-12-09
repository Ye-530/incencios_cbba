"""Despliegue: de una fecha a un mapa de riesgo y a la lista de lugares con más riesgo."""
import json
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .rutas import archivo_modelo, exigir_contenido, sha256_archivo
from . import config, focos as mod_focos
from .flujo import cargar_todo, cambios_para_modelo
from .modelos import cargar_ajuste, variables_nuevas
from .evaluacion import clases_de_riesgo
from .geotiff import escribir_geotiff
from .graficos import CLASES
from .tiempo import info_semana, semana_de_fecha
from .variables import ANIOS_HISTORIAL, REGIMENES


def guardar_versiones(dir_modelos):
    """Deja constancia de con qué versiones se entrenó (los modelos guardados dependen de ellas)."""
    import platform

    import sklearn
    carpeta = Path(dir_modelos)
    carpeta.mkdir(parents=True, exist_ok=True)
    versiones = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                 "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}
    ruta = archivo_modelo(carpeta, "metadatos", "versiones.json", escribir=True)
    ruta.write_text(json.dumps(versiones, indent=1), encoding="utf-8")
    return ruta


def _versiones_de_entrenamiento(dir_modelos):
    ruta = archivo_modelo(dir_modelos, "metadatos", "versiones.json")
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}


def cargar_modelo(dir_modelos, modo):
    """Abre el modelo final de ese modo. Un modelo guardado con otra versión de scikit-learn
    puede no abrir, o abrir con resultados distintos: en ese caso hay que reentrenar."""
    import warnings

    import sklearn
    ruta = archivo_modelo(dir_modelos, "despliegue", f"final_{modo}.joblib")
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Entrene el modelo: python -m incendios entrenar")
    exigir_contenido(ruta)
    entrenado = _versiones_de_entrenamiento(dir_modelos).get("scikit-learn")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")        # el aviso de versión se da abajo, en español
            modelo = cargar_ajuste(ruta)
    except Exception as error:
        raise RuntimeError(
            f"No se pudo abrir {ruta.name} ({type(error).__name__}). Se guardó con scikit-learn "
            f"{entrenado or 'desconocido'} y aquí hay {sklearn.__version__}. Vuelva a entrenar con "
            f"python -m incendios entrenar, o instale esa versión.") from error
    modelo.modelo_sha256 = sha256_archivo(ruta)
    modelo.aviso_version = None
    if entrenado and entrenado != sklearn.__version__:
        modelo.aviso_version = (f"El modelo se guardó con scikit-learn {entrenado} y aquí hay "
                                f"{sklearn.__version__}: si los mapas se ven raros, reentrene con "
                                f"python -m incendios entrenar.")
    return modelo


class PreparacionIncompatible(ValueError):
    """El modelo requiere otra construcción de predictores."""


def usa_preparacion_historica(modelo):
    huella = getattr(modelo, "info", {}).get("huella") or {}
    return "clima" in huella and "preparacion" not in huella


def cargar_para_prediccion(rutas, modo, *, verboso=True):
    modelo = cargar_modelo(rutas.modelos, modo)
    ctx = cargar_todo(rutas, verboso=verboso, historico=usa_preparacion_historica(modelo))
    return ctx, modelo


def predecir(ctx, fecha, modo="estacional", modelo=None):
    """Riesgo de la semana (lunes a domingo) que contiene `fecha`.

    modo 'estacional': cualquier fecha; usa historial de focos hasta el año anterior.
    modo 'operativo' : usa los focos previos y respeta el retraso de publicación de la fuente climática.
    Devuelve probabilidad y clase por celda del departamento, y avisos si hubo que
    usar información menos reciente de lo ideal.
    """
    if modo not in REGIMENES:
        raise ValueError(f"El modo debe ser uno de {REGIMENES}, no '{modo}'")
    modelo = modelo or cargar_modelo(ctx.rutas.modelos, modo)
    if modelo.regimen != modo:
        raise ValueError(f"El modelo es de modo '{modelo.regimen}' y se pidió modo '{modo}'")
    if usa_preparacion_historica(modelo) and ctx.notas.get("huella", {}).get("preparacion"):
        ctx = ctx.para_modelo_historico
    c = ctx.constructor
    semana = semana_de_fecha(fecha)
    info = info_semana(semana)
    avisos = []
    anios_ajuste = getattr(modelo, "info", {}).get("anios")
    if anios_ajuste and info["anio"] <= max(anios_ajuste):
        avisos.append(f"El modelo de despliegue utilizó datos hasta {max(anios_ajuste)}. "
                      "Para medir su capacidad de pronóstico histórico consulte las predicciones de prueba.")
    if getattr(modelo, "aviso_version", None):
        avisos.append(modelo.aviso_version)
    entrenado_con, ahora = getattr(modelo, "info", {}).get("huella"), ctx.notas.get("huella")
    # variables que el código arma ahora y el modelo no conocía (código nuevo, o capas que antes no estaban)
    nuevas = sorted(variables_nuevas(modelo, ctx))
    if not entrenado_con and ahora and ahora.get("preparacion"):
        avisos.append("El modelo no dice con qué datos ni con qué preparación se entrenó: se le dieron las variables "
                      f"de la preparación actual ({ahora['preparacion']}). Si es un modelo anterior, vuelva a entrenar "
                      "(python -m incendios entrenar).")
    if (entrenado_con and ahora and entrenado_con.get("preparacion") and
            entrenado_con["preparacion"] != ahora.get("preparacion")):
        raise PreparacionIncompatible("El modelo y el contexto utilizan distintas versiones de preparación. "
                         "Use los datos y el código archivados o vuelva a entrenar.")
    if (entrenado_con and ahora and cambios_para_modelo(modelo, entrenado_con, ahora)) or nuevas:
        detalle = f" (no conoce {len(nuevas)} variables: {', '.join(nuevas[:4])}{'…' if len(nuevas) > 4 else ''})" \
            if nuevas else ""
        avisos.append("El modelo se entrenó con otros archivos de clima, relieve, cobertura, capas extra, variables o "
                      f"satélites que los que hay ahora{detalle}: vuelva a entrenar (python -m incendios entrenar) "
                      "para que modelo y datos coincidan.")
    # las columnas se eligen por nombre: sirve para modelos entrenados con o sin capas extra
    nombres = c.nombres(modo)
    variables = list(getattr(modelo, "variables", None) or nombres)
    faltan = [v for v in variables if v not in nombres]
    if faltan:
        raise ValueError(
            f"El modelo usa {len(faltan)} variables que ahora no existen ({', '.join(faltan[:6])}). Se entrenó "
            f"con capas extra (data/capas) que faltan o están apagadas con INCENDIOS_CAPAS=0: devuélvalas o "
            f"vuelva a entrenar con: python -m incendios entrenar")
    if c.capas is not None and set(variables) & set(c.capas.nombres()):
        avisos += c.capas.avisos(info["anio"])
    primer_anio = c.anio_inicial + ANIOS_HISTORIAL
    if info["anio"] < primer_anio:
        raise ValueError(f"Solo se puede predecir desde {primer_anio}: antes no hay "
                         f"{ANIOS_HISTORIAL} años de focos de historial")
    if modo == "operativo":
        ultimo = ctx.notas["ultima_fecha_focos"]
        if semana > ctx.n_semanas or not ctx.clima.disponible(semana):
            corte_clima = info["inicio"] - timedelta(days=1 + ctx.clima.retraso)
            raise ValueError(
                f"Para la semana del {info['inicio']} se requieren focos de la semana previa "
                f"y clima hasta el {corte_clima}. El último foco registrado es del {ultimo}. "
                "Actualice los datos o use el modo estacional.")
        if ctx.dias_obs[semana - 1] < config.MIN_DIAS_OBSERVADOS:
            avisos.append(f"La semana anterior tuvo solo {int(ctx.dias_obs[semana - 1])} días de satélite: "
                          f"la actividad reciente de fuego está subestimada.")
        vispera = info["inicio"] - timedelta(days=1)
        sin_satelite = set(mod_focos.dias_sin_satelite(ctx.conteo_diario))
        finde = [info["inicio"] - timedelta(days=k) for k in (3, 2, 1)]       # viernes, sábado y domingo previos
        sin_pasada = [d for d in finde if pd.Timestamp(d) in sin_satelite]
        if sin_pasada:
            avisos.append(f"No hubo satélite el {', '.join(f'{d:%d/%m}' for d in sin_pasada)}: el fuego de los "
                          f"últimos días (viernes a domingo) está subestimado y el riesgo puede salir bajo.")
        if str(ultimo) < str(vispera):
            avisos.append(f"Los focos llegan hasta el {ultimo} y la semana empieza el {info['inicio']}: la "
                          f"actividad reciente de fuego está incompleta. Baje los focos nuevos "
                          f"(python -m incendios descargar --que focos) para una predicción mejor.")
        X = c.matriz(semana, "operativo")
    elif info["anio"] - 1 > c.anio_ultimo_completo:
        avisos.append(f"El historial anual de {info['anio'] - 1} aún está incompleto: se usó el historial hasta "
                      f"{c.anio_ultimo_completo}. Actualice los focos para una predicción mejor.")
        X = c.matriz(semana, "estacional", anio_historial=c.anio_ultimo_completo + 1)
    else:
        X = c.matriz(semana, "estacional")
    prob = modelo.probabilidad(X[:, [nombres.index(v) for v in variables]])
    prob = ctx.aplicar_mascara_fuentes(prob, semana)
    return {"semana": semana, "info": info, "modo": modo, "modelo": getattr(modelo, "nombre", None),
            "modelo_sha256": getattr(modelo, "modelo_sha256", None), "prob": prob,
            "clase": clases_de_riesgo(prob, config.UMBRALES_CLASES), "avisos": avisos}


def tabla_top(ctx, prob, n=100):
    """Las `n` celdas de mayor riesgo, con coordenadas del centro y municipio."""
    orden = np.argsort(-prob, kind="stable")[:n]
    clase = clases_de_riesgo(prob[orden], config.UMBRALES_CLASES)
    return pd.DataFrame({
        "puesto": np.arange(1, len(orden) + 1),
        "latitud": np.round(ctx.lat[orden], 5),
        "longitud": np.round(ctx.lon[orden], 5),
        "probabilidad": prob[orden].astype(float),
        "clase": [CLASES[k] for k in clase],
        "municipio": [ctx.municipios[i] for i in ctx.municipio_id[orden]],
        "provincia": [ctx.provincia_de_municipio[i] for i in ctx.municipio_id[orden]],
    })


def guardar_prediccion(ctx, resultado, carpeta, n_top=100):
    """Escribe GeoTIFF de probabilidad y de clase, CSV con las celdas de más riesgo, PNG y resumen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import graficos as g

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    info, modo = resultado["info"], resultado["modo"]
    base = f"riesgo_{modo}_{info['inicio']}"
    prob_2d = ctx.a_malla(resultado["prob"])
    clase_2d = np.full(ctx.malla.nfilas * ctx.malla.ncols, 255, dtype=np.uint8)
    clase_2d[ctx.idx] = resultado["clase"]
    clase_2d = clase_2d.reshape(ctx.malla.forma)
    rutas = {
        "probabilidad_tif": escribir_geotiff(carpeta / f"{base}_probabilidad.tif", prob_2d, ctx.malla),
        "clase_tif": escribir_geotiff(carpeta / f"{base}_clase.tif", clase_2d, ctx.malla, sin_dato=255),
        "top_csv": carpeta / f"{base}_top{n_top}.csv",
        "mapa_png": carpeta / f"{base}.png",
        "resumen_json": carpeta / f"{base}.json",
    }
    tabla_top(ctx, resultado["prob"], n_top).to_csv(rutas["top_csv"], index=False, encoding="utf-8-sig")

    g.estilo()
    fig, ax = plt.subplots(figsize=(8.0, 7.2))
    g.mapa_clases(ax, ctx.malla, np.where(clase_2d == 255, 0, clase_2d), ctx.mascara)
    g.leyenda_clases(ax)
    g.titulos(ax, f"Riesgo de incendio, semana del {info['inicio']:%d/%m/%Y} al {info['fin']:%d/%m/%Y}",
              f"Modo {modo} · probabilidad semanal de foco por celda de ~500 m")
    g.guardar(fig, rutas["mapa_png"])

    cuenta = np.bincount(resultado["clase"], minlength=5)
    resumen = {
        "semana_inicio": str(info["inicio"]), "semana_fin": str(info["fin"]),
        "anio_iso": info["anio"], "semana_iso": info["semana_anio"], "modo": modo,
        "preparacion": ctx.notas["huella"].get("preparacion", "histórica"),
        "modelo": resultado.get("modelo"), "modelo_sha256": resultado.get("modelo_sha256"),
        "umbrales": list(config.UMBRALES_CLASES),
        "celdas_por_clase": {CLASES[k]: int(cuenta[k]) for k in range(5)},
        "celdas_esperadas_con_fuego": float(resultado["prob"].sum()),
        "probabilidad_maxima": float(resultado["prob"].max()),
        "avisos": resultado["avisos"],
    }
    rutas["resumen_json"].write_text(json.dumps(resumen, indent=1, ensure_ascii=False), encoding="utf-8")
    return rutas
