"""Comparar candidatos operativos en la malla de validación, con incertidumbre por semana."""
import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from incendios import config, evaluacion, flujo, modelos
from incendios.metricas import positivos_esperados_en_top
from incendios.rutas import Rutas
from incendios.muestreo import corregir_prior


def conteos(y, nuevo, prob):
    """Aciertos dentro del 5 % del mapa, incluyendo la parte proporcional de los empates."""
    k = [0.05 * len(y)]
    return [positivos_esperados_en_top(etiqueta, prob, k)[0] for etiqueta in (y, y & nuevo)]


def diferencias(aciertos, base, positivos, indices):
    """Diferencia pareada en puntos porcentuales, ponderada por los positivos de cada semana."""
    delta = np.asarray(aciertos) - base
    totales = positivos[indices].sum(axis=1)
    validos = totales > 0
    if not validos.any() or not positivos.sum():
        return np.full(3, np.nan)
    replicas = delta[indices].sum(axis=1)[validos] / totales[validos]
    return 100 * np.r_[delta.sum() / positivos.sum(), np.quantile(replicas, [0.025, 0.975])]


def distancia_agricola(rutas, muestra, n_celdas):
    """Distancia en celdas a cobertura agrícola >= 25 %, con dos años de desfase."""
    from scipy.ndimage import distance_transform_edt
    from incendios.capas import cargar
    from incendios.malla import malla_cochabamba
    from incendios.pasos.descargar import mascara_departamento

    malla = malla_cochabamba()
    capa = cargar(rutas.capas / "cobertura.npz", malla)
    idx = np.flatnonzero(mascara_departamento(rutas, malla))
    if len(idx) != n_celdas:
        raise ValueError("La malla de cobertura difiere de la malla de validación.")
    resultado = np.full(len(muestra["anio"]), np.nan, dtype=np.float32)
    for anio in np.unique(muestra["anio"]):
        anteriores = [a for a in capa.anios if a <= anio - 2]
        if anteriores:
            fraccion = capa.anual("agricultura", max(anteriores))
            cultivo = fraccion >= .25
            if cultivo.any():
                dist = distance_transform_edt(~cultivo)
                dist[~np.isfinite(fraccion)] = np.nan
                filas = muestra["anio"] == anio
                resultado[filas] = dist.ravel()[idx[muestra["fila"][filas]]]
    return resultado


def comparar_en_muestra(rutas, datos, red, cultivos):
    """Ensayo común con todos los positivos y una muestra de negativos por período."""
    muestra, info = flujo.cargar_muestra(rutas.muestra, mmap_mode="r")
    # Especificación fijada antes del piloto; no reutilizar la búsqueda de 2022–2023.
    excluir = {v for g in config.GRUPOS_SIN_EDICION_HISTORICA
               for v in info["grupos"]["operativo"].get(g, [])}
    nombres = info["variables"]["operativo"]
    columnas = [i for i, n in enumerate(nombres) if n not in excluir]
    variables = [nombres[i] for i in columnas]
    huella = json.loads((rutas.predicciones / "validacion" / "huella.json").read_text(encoding="utf-8"))
    if flujo.huellas_distintas(info["notas"]["huella"], huella):
        raise ValueError("La muestra y las predicciones corresponden a distintas fuentes o variables.")
    n_celdas = datos["y"].shape[1]
    distancia = distancia_agricola(rutas, muestra, n_celdas) if cultivos else None
    candidatos = ["gbm"]
    if red:
        candidatos.extend(["bosque", "red"])
    if cultivos:
        candidatos.append("gbm_cultivos")
    for inicio in (2020, config.ANIOS_VALIDA[0]):
        fin = inicio + 1
        filas = np.flatnonzero((muestra["anio"] >= config.ANIOS_ENTRENA[0]) & (muestra["anio"] < inicio))
        y = muestra["y"][filas].astype(bool)
        entrenamiento = filas
        cantidad = int((~y).sum())
        validacion = np.flatnonzero((muestra["anio"] >= inicio) & (muestra["anio"] <= fin))
        X = muestra["X"][np.ix_(entrenamiento, columnas)]
        Xv = muestra["X"][np.ix_(validacion, columnas)]
        etiquetas = muestra["y"][entrenamiento]
        # Usar el total de semanas de entrenamiento incluso si alguna no tenía fuego.
        n_semanas = len(np.unique(muestra["semana"][filas]))
        tasa_neg = cantidad / (n_celdas * n_semanas - y.sum())
        print(f"\nPiloto {inicio}–{fin}: {len(entrenamiento)} filas de entrenamiento; "
              f"{len(validacion)} de validación. Captura estimada en muestra ponderada.", flush=True)
        resultados = {}
        for nombre in candidatos:
            algoritmo = "gbm" if nombre == "gbm_cultivos" else nombre
            parametros = {"gbm": {}, "bosque": {"n_jobs": 2}, "red": {}}[algoritmo]
            semillas = config.SEMILLAS_GBM if algoritmo == "gbm" else (config.SEMILLA,)
            Xe, Xeval, nombres_modelo = X, Xv, variables
            if nombre == "gbm_cultivos":
                Xe = np.column_stack([X, distancia[entrenamiento]])
                Xeval = np.column_stack([Xv, distancia[validacion]])
                nombres_modelo = variables + ["dist_agricultura_anual"]

            p = np.zeros(len(validacion))
            for semilla in semillas:
                modelo = modelos.crear(algoritmo, semilla=semilla, variables=nombres_modelo,
                                       n_iter=modelos.ITER_GBM, **parametros)
                modelo.fit(Xe, etiquetas)
                p += modelo.predict_proba(Xeval)[:, 1] / len(semillas)
            prob = corregir_prior(p, tasa_neg)
            resultados[nombre] = medir_muestra(muestra, validacion, prob, n_celdas)
        imprimir(resultados, "gbm")


def medir_muestra(muestra, validacion, prob, n_celdas):
    """Reconstruye el peso de cada semana; el cupo de vigilancia es el 5 % de la malla."""
    totales, aciertos = [], []
    esperadas = 0.
    semanas = muestra["semana"][validacion]
    for semana in np.unique(semanas):
        mascara = semanas == semana
        filas = validacion[mascara]
        y = muestra["y"][filas].astype(bool)
        nuevo = y & muestra["nuevo"][filas]
        p = prob[mascara]
        peso = np.where(y, 1., (n_celdas - y.sum()) / (~y).sum())
        esperadas += np.dot(p, peso)
        orden = np.argsort(-p, kind="stable")
        cortes = np.r_[0, np.flatnonzero(np.diff(p[orden])) + 1, len(y)]
        area = np.r_[0., np.cumsum(peso[orden])][cortes]
        aciertos.append([np.interp(.05 * n_celdas, area, np.r_[0., np.cumsum(v[orden])][cortes])
                         for v in (y, nuevo)])
        totales.append([y.sum(), nuevo.sum()])
    return np.asarray(totales), np.asarray(aciertos), esperadas


def imprimir(resultados, referencia):
    positivos, base, _ = resultados[referencia]
    indices = np.random.default_rng(config.SEMILLA).integers(len(positivos), size=(4000, len(positivos)))
    for nombre, (_, filas, esperadas) in resultados.items():
        print(f"{nombre} — celdas esperadas/observadas: {esperadas / positivos[:, 0].sum():.2f}")
        for j, objetivo in enumerate(("todas", "nuevas")):
            pos = positivos[:, j]
            captura = 100 * filas[:, j].sum() / pos.sum() if pos.sum() else np.nan
            delta, bajo, alto = diferencias(filas[:, j], base[:, j], pos, indices)
            print(f"  {objetivo}: captura {captura:.2f} %, diferencia {delta:+.2f} pp "
                  f"(IC 95 % por semanas [{bajo:+.2f}, {alto:+.2f}])", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--red", action="store_true", help="incluir una red neuronal tabular experimental")
    ap.add_argument("--cultivos", action="store_true", help="probar la distancia agrícola anual de MapBiomas")
    args = ap.parse_args(argv)
    rutas = Rutas.del_proyecto()
    datos = evaluacion.cargar_predicciones(rutas.predicciones / "validacion")
    mapas = {nombre: datos["pred"][nombre + "_operativo"] for nombre in ("gbm", "bosque", "logistica")}
    totales = []
    aciertos = {nombre: [] for nombre in mapas}
    esperadas = dict.fromkeys(mapas, 0.0)
    for i, y in enumerate(datos["y"]):
        nuevo = datos["nuevo"][i]
        totales.append([y.sum(), (y & nuevo).sum()])
        for nombre, matriz in mapas.items():
            aciertos[nombre].append(conteos(y, nuevo, matriz[i]))
            esperadas[nombre] += matriz[i].sum(dtype=np.float64)
    print(f"Validación operativa: {len(totales)} semanas completas. Referencia: GBM de una semilla.")
    imprimir({n: (np.asarray(totales), np.asarray(aciertos[n]), esperadas[n]) for n in mapas}, "gbm")
    if args.red or args.cultivos:
        with threadpool_limits(limits=2):
            comparar_en_muestra(rutas, datos, args.red, args.cultivos)


if __name__ == "__main__":
    main()
