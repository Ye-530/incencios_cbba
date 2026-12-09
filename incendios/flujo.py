"""Flujo de trabajo: cargar los datos, armar la muestra de entrenamiento y puntuar la malla completa."""
import hashlib
import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from . import config, focos as mod_focos
from .capas import CapasExtra, DESFASE, GRUPOS_CAPAS, ORIGEN
from .clima import ClimaSemanal, cargar_clima, pesos_idw
from .malla import malla_cochabamba, rasterizar_capas, rasterizar_geometria
from .muestreo import muestrear
from .rasters import archivos_de, variables_estaticas
from .rutas import Rutas, exigir_contenido, sha256_archivo
from .tiempo import EPOCA, info_semana, semana_de_fecha, semanas_de_anio
from .variables import COBERTURA, Constructor

# Archivos de clima en orden de preferencia, según INCENDIOS_CLIMA
_CLIMA_POR_FUENTE = {"auto": ("clima_era5", "clima_power_nativo", "clima_power"),
                     "era5": ("clima_era5",),
                     "power": ("clima_power_nativo", "clima_power")}
# Partes de la huella que, si cambian, obligan a reentrenar (focos más recientes no).
CLAVES_HUELLA_MODELO = ("clima", "teselas", "capas", "variables", "satelites", "preparacion", "retraso_clima", "insumos_entrenamiento")
# Claves que las huellas anteriores no tenían: si falta en alguna de las dos, no se compara (así un modelo
# anterior no se reentrena solo por no tenerlas; los que se entrenen desde ahora sí las comparan).
_CLAVES_NUEVAS = ("variables", "satelites")


def _de_huella(huella, clave):
    return huella.get(clave, [] if clave == "capas" else None)       # huellas viejas no tenían capas


def claves_distintas(una, otra):
    """Partes de la huella que cambiaron entre dos huellas (vacío: mismos datos y mismas variables)."""
    return [k for k in CLAVES_HUELLA_MODELO
            if not (k in _CLAVES_NUEVAS and (k not in una or k not in otra))
            and _de_huella(una, k) != _de_huella(otra, k)]


def huella_de_variables(huella, variables):
    """Conserva los insumos comunes y sólo las capas que alimentan estas columnas."""
    variables = set(variables)
    ignoradas = {ORIGEN[g] for g, columnas in GRUPOS_CAPAS.items() if variables.isdisjoint(columnas)}
    archivos_ignorados = {f"{c}.npz" for c in ignoradas}
    sin_worldcover = variables.isdisjoint(COBERTURA)

    def tesela_usada(nombre):
        return not (sin_worldcover and nombre.startswith("ESA_WorldCover_"))

    filtrada = dict(huella)
    if "variables" in huella:
        filtrada["variables"] = [v for v in huella["variables"] if v in variables]
    if "capas" in huella:
        filtrada["capas"] = [n for n in huella["capas"] if n not in ignoradas]
    if "teselas" in huella:
        filtrada["teselas"] = [n for n in huella["teselas"] if tesela_usada(n)]
    if "insumos_entrenamiento" in huella:
        insumos = dict(huella["insumos_entrenamiento"])
        if "teselas" in insumos:
            insumos["teselas"] = {n: v for n, v in insumos["teselas"].items() if tesela_usada(n)}
        if "capas_y_limites" in insumos:
            insumos["capas_y_limites"] = {n: v for n, v in insumos["capas_y_limites"].items()
                                          if n not in archivos_ignorados}
        filtrada["insumos_entrenamiento"] = insumos
    return filtrada


def cambios_para_modelo(modelo, anterior, actual):
    columnas = getattr(modelo, "variables", None)
    if columnas is None and getattr(modelo, "nombre", "") != "provincia":
        return claves_distintas(anterior, actual)
    return claves_distintas(huella_de_variables(anterior, columnas or []), huella_de_variables(actual, columnas or []))


def cambios_corrida(anterior, actual):
    # La selección, las predicciones y su evaluación comparten el protocolo causal.
    if any(h.get("preparacion") != config.VERSION_PREPARACION for h in (anterior, actual)):
        return claves_distintas(anterior, actual)
    grupos = dict(GRUPOS_CAPAS, cobertura=COBERTURA)
    excluidas = {v for g in config.GRUPOS_SIN_EDICION_HISTORICA for v in grupos[g]}

    def utilizadas(h):
        return huella_de_variables(h, set(h.get("variables", [])) - excluidas)
    return claves_distintas(utilizadas(anterior), utilizadas(actual))


def huellas_distintas(una, otra):
    return bool(claves_distintas(una, otra))


def cadena_satelites():
    """Qué satélite se usa en cada período (config.FUENTES_FOCOS), para la huella."""
    return [f"{f['nombre']} {f.get('desde', '')}–{f.get('hasta', '')}" for f in config.FUENTES_FOCOS]


def datos_cambiaron(carpeta, huella):
    """¿Los datos de ahora son otros que los anotados en `carpeta` al entrenar? (sin anotación: sí)."""
    ruta = Path(carpeta) / "huella.json"
    if not ruta.exists():
        return True
    return bool(cambios_corrida(json.loads(ruta.read_text(encoding="utf-8")), huella))


def anotar_huella(carpeta, huella):
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    (Path(carpeta) / "huella.json").write_text(json.dumps(huella, indent=1, ensure_ascii=False), encoding="utf-8")


def predicciones_vigentes(carpeta, huella, nombres):
    """¿Las predicciones guardadas en `carpeta` son de modelos entrenados con estos datos y variables?

    Están los archivos de esos modelos y la huella anotada al puntuar es la misma. Sin huella anotada
    (predicciones de una versión anterior) no se reutilizan: se vuelven a calcular.
    """
    carpeta = Path(carpeta)
    if (carpeta / "puntuacion_en_curso").exists():
        return False
    from .evaluacion import cargar_predicciones
    try:
        mapas = cargar_predicciones(carpeta)
    except (OSError, EOFError, ValueError, RuntimeError):
        return False
    if not set(nombres).issubset(mapas["pred"]):
        return False
    ruta = carpeta / "huella.json"
    if not ruta.exists():
        return False
    anotada = json.loads(ruta.read_text(encoding="utf-8"))
    return not cambios_corrida(anotada, huella) and all(k in anotada for k in _CLAVES_NUEVAS)


def capas_activadas():
    """Las capas extra se usan si existen, salvo INCENDIOS_CAPAS=0 (para comparar con y sin ellas)."""
    return os.environ.get("INCENDIOS_CAPAS", "1").strip().lower() not in ("0", "no", "false")


def archivo_clima(rutas):
    """Archivo de clima a usar: ERA5-Land si ya se descargó; si no, POWER en malla nativa; si no, el original.

    La variable de entorno INCENDIOS_CLIMA=power o =era5 fuerza una fuente (para comparar modelos).
    """
    forzada = os.environ.get("INCENDIOS_CLIMA", "auto").strip().lower() or "auto"
    if forzada not in _CLIMA_POR_FUENTE:
        raise ValueError(f"INCENDIOS_CLIMA debe ser auto, power o era5, no {forzada!r}")
    for nombre in _CLIMA_POR_FUENTE[forzada]:
        if getattr(rutas, nombre).exists():
            return getattr(rutas, nombre)
    cual = {"era5": "ERA5-Land ", "power": "POWER "}.get(forzada, "")
    raise FileNotFoundError(f"No hay archivo de clima {cual}en {rutas.clima_power.parent} "
                            f"ni en {rutas.clima_era5.parent}")


@dataclass
class Contexto:
    """Todo lo necesario para construir variables y mapas, ya cargado."""
    malla: object
    mascara: np.ndarray           # celdas del departamento [nfilas, ncols]
    idx: np.ndarray               # id de celda de cada fila de las matrices
    lon: np.ndarray               # centro de cada celda del departamento
    lat: np.ndarray
    municipio_id: np.ndarray
    municipios: list
    provincia_id: np.ndarray
    provincias: list
    provincia_de_municipio: list
    zona_id: np.ndarray
    zonas: list
    constructor: Constructor
    clima: ClimaSemanal
    dias_obs: np.ndarray          # días con satélite por semana
    conteo_diario: object         # detecciones diarias en todo el país
    focos: object                 # detecciones de vegetación en el recuadro, sin fuentes de calor fijas
    n_semanas: int
    rutas: Rutas
    notas: dict = field(default_factory=dict)
    fuentes: object = None        # celdas retiradas por ser fuentes de calor fijas (tabla)

    @property
    def n(self):
        return len(self.idx)

    @cached_property
    def para_modelo_historico(self):
        """Reconstruye una vez las variables con que se ajustó el modelo anterior."""
        return cargar_todo(self.rutas, self.malla, verboso=False, historico=True)

    def aplicar_mascara_fuentes(self, puntajes, semana):
        if self.fuentes is None or "desde_semana" not in self.fuentes or self.fuentes.empty:
            return puntajes
        celdas = self.fuentes.loc[self.fuentes["desde_semana"] <= semana, "celda"]
        return np.where(np.isin(self.idx, celdas), 0, puntajes)

    def semana_valida(self, semana):
        """Semana con satélite suficiente, ella y la anterior (la anterior alimenta el fuego reciente)."""
        return (1 <= semana < self.n_semanas
                and self.dias_obs[semana] >= config.MIN_DIAS_OBSERVADOS
                and self.dias_obs[semana - 1] >= config.MIN_DIAS_OBSERVADOS)

    def semanas_utiles(self, anio_ini, anio_fin):
        """Semanas de esos años ISO que sirven para entrenar o evaluar."""
        semanas = [s for anio in range(anio_ini, anio_fin + 1) for s in semanas_de_anio(anio)]
        return [s for s in semanas if self.semana_valida(s) and self.constructor.tiene_historial(s)]

    def a_malla(self, valores, relleno=np.nan):
        """Pasa un vector por celda del departamento a un arreglo 2D de la malla."""
        salida = np.full(self.malla.nfilas * self.malla.ncols, relleno, dtype=np.asarray(valores).dtype
                         if not np.isnan(relleno) else np.float32)
        salida[self.idx] = valores
        return salida.reshape(self.malla.forma)


def _leer_geojson(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def _rellenar_sin_asignar(ids, mascara):
    """A las celdas del departamento sin entidad les da la de la celda asignada más cercana."""
    falta = mascara & (ids < 0)
    if not falta.any():
        return ids
    _, (fi, co) = distance_transform_edt(ids < 0, return_indices=True)
    ids = ids.copy()
    ids[falta] = ids[fi[falta], co[falta]]
    return ids


def _firma_teselas(rutas, historico=False):
    usados = archivos_de(rutas.cobertura, "*.tif") + archivos_de(rutas.relieve, "*.tif")
    return json.dumps([[p.name, p.stat().st_size if historico else sha256_archivo(p)] for p in usados])


def cargar_estaticas(malla, rutas, verboso=True, *, firma_teselas=None, historico=False):
    """Variables estáticas, con caché en data/interim que se invalida si cambian las teselas."""
    cache = rutas.estaticas
    teselas = firma_teselas if firma_teselas is not None else _firma_teselas(rutas, historico)
    geometria = list(malla.forma) if historico else [malla.oeste, malla.norte, malla.celda, *malla.forma]
    firma = teselas + json.dumps(geometria)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as datos:
            if str(datos["firma"]) == firma:
                return {k: datos[k] for k in datos.files if k != "firma"}
    if verboso:
        print("  agregando rásteres de cobertura y relieve a la malla (tarda ~20 s)...")
    est = variables_estaticas(malla, rutas.cobertura, rutas.relieve)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, firma=np.array(firma), **est)
    return est


def firma_capa_entrenamiento(capa):
    """Firma valores, años y malla hasta el último año utilizable en la tabla minable."""
    firma = hashlib.sha256(json.dumps(capa.meta.get("malla"), sort_keys=True).encode())
    hasta = config.ANIOS_PRUEBA[1] - DESFASE.get(capa.nombre, 0)

    def incorporar(clave, valores):
        matriz = np.array(valores, dtype="<f4", order="C", copy=True)
        matriz[matriz == 0] = 0.0
        matriz[np.isnan(matriz)] = np.nan
        firma.update(json.dumps([clave, matriz.shape]).encode())
        firma.update(matriz.tobytes(order="C"))
    for clave, matriz in sorted(capa.estaticas.items()):
        incorporar(clave, matriz)
    for anio in capa.anios:
        if anio <= hasta:
            for clave in sorted(capa.anuales):
                incorporar([clave, anio], capa.anual(clave, anio))
    return firma.hexdigest()


def _firma_espacial(ruta):
    if ruta.suffix != ".geojson":
        return sha256_archivo(ruta)
    # CRLF es la representación con la que se firmaron los modelos publicados.
    texto = ruta.read_text(encoding="utf-8")
    return hashlib.sha256(texto.replace("\n", "\r\n").encode("utf-8")).hexdigest()


def huella_entrenamiento(clima, focos, conteo):
    """Firma del contenido observado hasta el final del último año ISO de ajuste."""
    corte = pd.Timestamp.fromisocalendar(config.ANIOS_PRUEBA[1] + 1, 1, 1)

    def firma(tabla):
        tabla = tabla.copy(deep=False)
        for nombre in tabla.select_dtypes(include="datetime64"):
            tabla[nombre] = tabla[nombre].astype("datetime64[us]")
        for nombre in tabla.select_dtypes(include="floating"):
            valores = tabla[nombre].to_numpy(copy=True)
            valores[valores == 0] = 0.0
            valores[np.isnan(valores)] = np.nan
            tabla[nombre] = valores
        valores = pd.util.hash_pandas_object(tabla, index=False).to_numpy(dtype="<u8")
        return hashlib.sha256(valores.tobytes()).hexdigest()

    return {
        "hasta_exclusivo": corte.date().isoformat(),
        "clima": firma(clima.loc[clima["fecha"] < corte]),
        "focos": firma(focos.loc[focos["fecha"] < corte]),
        "conteo_nacional": firma(conteo.loc[conteo.index < corte].reset_index()),
    }


def cargar_todo(rutas=None, malla=None, verboso=True, *, historico=False):
    """Lee los datos y deja listo el constructor de variables."""
    rutas = rutas or Rutas.del_proyecto()
    malla = malla or malla_cochabamba()
    geo = rutas.geo
    if not (geo / "cochabamba_limite.geojson").exists():
        raise FileNotFoundError(
            f"No se encuentra {geo / 'cochabamba_limite.geojson'}. Los datos originales (límites, focos, "
            f"relieve, cobertura y clima) van en {rutas.raw}: vea la sección Datos del README.")
    ruta_clima = archivo_clima(rutas)
    exigir_contenido(ruta_clima, rutas.estaticas, *archivos_de(rutas.focos, "*.csv"),
                     *archivos_de(rutas.cobertura, "*.tif"), *archivos_de(rutas.relieve, "*.tif"),
                     *sorted(rutas.capas.glob("*.npz")))

    if verboso:
        print("Cargando límites, rásteres, focos y clima...")
    limite = _leer_geojson(geo / "cochabamba_limite.geojson")
    mascara = np.zeros(malla.forma, dtype=bool)
    for entidad in limite["features"]:
        mascara |= rasterizar_geometria(malla, entidad["geometry"])
    gj_muni = _leer_geojson(geo / "cochabamba_municipios.geojson")
    muni, municipios = rasterizar_capas(malla, gj_muni, "NAME_3")
    prov, provincias = rasterizar_capas(malla, _leer_geojson(geo / "cochabamba_provincias.geojson"), "NAME_2")
    muni, prov = _rellenar_sin_asignar(muni, mascara), _rellenar_sin_asignar(prov, mascara)
    provincia_de_municipio = [e["properties"]["NAME_2"] for e in gj_muni["features"]]

    idx = np.flatnonzero(mascara.ravel())
    lon_c, lat_c = malla.centros()
    LON, LAT = np.meshgrid(lon_c, lat_c)
    zonas = list(config.ZONAS) + [config.ZONA_RESTO]
    zona_de_muni = np.full(len(municipios), len(zonas) - 1, dtype=np.int8)
    for z, nombres in enumerate(config.ZONAS.values()):
        for nombre in nombres:
            if nombre in municipios:
                zona_de_muni[municipios.index(nombre)] = z
    municipio_id = muni.ravel()[idx]

    firma_teselas = _firma_teselas(rutas, historico)
    estaticas = cargar_estaticas(malla, rutas, verboso, firma_teselas=firma_teselas, historico=historico)
    detecciones, conteo = mod_focos.cargar_focos(rutas.focos, malla)
    vegetacion = mod_focos.filtrar_vegetacion(detecciones)
    # hornos, chimeneas y antorchas de gas que FIRMS entrega como "vegetación": fuera
    if historico:
        fuentes = mod_focos.fuentes_persistentes(vegetacion)
        excluir = vegetacion["celda"].isin(fuentes["celda"])
    else:
        fuentes = mod_focos.fuentes_por_semana(vegetacion)
        desde = vegetacion["celda"].map(fuentes.set_index("celda")["desde_semana"])
        excluir = desde.le(semana_de_fecha(vegetacion["fecha"]))
    retiradas = vegetacion.loc[excluir].copy()
    retiradas["semana"] = semana_de_fecha(retiradas["fecha"])
    totales = retiradas.groupby("celda").agg(detecciones=("fecha", "size"), semanas=("semana", "nunique"))
    fuentes = fuentes.rename(columns={"semanas": "semanas_referencia", "detecciones": "detecciones_referencia"})
    fuentes = fuentes.join(totales, on="celda")
    for columna in ("detecciones", "semanas"):
        fuentes[columna] = fuentes[columna].fillna(0).astype(int)
    vegetacion = vegetacion.loc[~excluir]
    fila_f, col_f = np.divmod(fuentes["celda"].to_numpy(dtype=np.int64), malla.ncols)
    fuentes = fuentes.assign(
        latitud=lat_c[fila_f], longitud=lon_c[col_f], en_departamento=mascara[fila_f, col_f],
        municipio=[municipios[m] if m >= 0 else "" for m in muni[fila_f, col_f]])
    positivos = mod_focos.positivos_semanales(vegetacion, malla)
    n_semanas = int(semana_de_fecha(conteo.index[-1])) + 1
    dias_obs = mod_focos.dias_observados(conteo, n_semanas)

    anios_normales = (2012, 2021) if historico else config.ANIOS_REFERENCIA
    tabla_clima = cargar_clima(ruta_clima)
    insumos = {} if historico else {"insumos_entrenamiento": huella_entrenamiento(tabla_clima, detecciones, conteo)}
    clima = ClimaSemanal.desde_tabla(tabla_clima, anios_normales, historico=historico)
    del tabla_clima
    pesos = pesos_idw(LON.ravel()[idx], LAT.ravel()[idx], clima.tabla["lon_c"], clima.tabla["lat_c"])
    extra = CapasExtra.desde_carpeta(rutas.capas, malla) if capas_activadas() else None
    if insumos:
        espaciales = [geo / f"cochabamba_{zona}.geojson" for zona in ("limite", "municipios", "provincias")]
        insumos["insumos_entrenamiento"]["teselas"] = dict(json.loads(firma_teselas))
        insumos["insumos_entrenamiento"]["capas_y_limites"] = {p.name: _firma_espacial(p) for p in espaciales}
        if extra:
            insumos["insumos_entrenamiento"]["capas_y_limites"].update(
                {f"{n}.npz": firma_capa_entrenamiento(c) for n, c in extra.capas.items()})
    # focos por día (para el fuego de los últimos días antes de cada lunes)
    diarios = pd.DataFrame({"dia": (vegetacion["fecha"].dt.normalize() - pd.Timestamp(EPOCA)).dt.days.to_numpy(),
                            "celda": vegetacion["celda"].to_numpy()}).drop_duplicates()
    constructor = Constructor(malla, mascara, estaticas, positivos, clima, pesos, n_semanas, capas=extra,
                              diarios=diarios)

    notas = {
        "celdas": int(len(idx)),
        "detecciones_recuadro": int(len(detecciones)),
        "detecciones_vegetacion": int(len(vegetacion)),
        "fuentes_persistentes": int(len(fuentes)),
        "detecciones_en_fuentes": int(fuentes["detecciones"].sum()),
        "series_clima": int(len(clima.tabla)),
        "fuente_clima": clima.fuente,
        "retraso_clima": clima.retraso,
        "limpieza_clima": clima.informe,
        "cobertura_dem": float(np.isfinite(estaticas["elev_media"].ravel()[idx]).mean()),
        "cobertura_landcover": float(np.isfinite(estaticas["lc_arbol"].ravel()[idx]).mean()),
        "ultima_fecha_focos": str(conteo.index[-1].date()),
        "focos_por_satelite": {f: [str(g.min().date()), str(g.max().date())]
                               for f, g in detecciones.groupby("fuente", sort=False)["fecha"]},
        "capas": extra.resumen() if extra else {},
        # con qué datos se construyó todo: si cambian, hay que volver a entrenar
        "huella": {
            "clima": ruta_clima.name,
            **insumos,
            **({} if historico else {"preparacion": config.VERSION_PREPARACION}),
            "retraso_clima": clima.retraso,
            "teselas": sorted(nombre for nombre, _ in json.loads(firma_teselas)),
            "focos_hasta": str(conteo.index[-1].date()),
            "capas": sorted(extra.capas) if extra else [],
            # variables que arma el constructor y satélites de los focos: si cambian, hay que reentrenar
            "variables": constructor.nombres("operativo"),
            "satelites": cadena_satelites(),
        },
    }
    if verboso:
        con_dem = int(np.isfinite(estaticas["elev_media"].ravel()[idx]).sum())
        print(f"  {notas['celdas']:,} celdas; {notas['detecciones_vegetacion']:,} detecciones de vegetación; "
              f"{notas['series_clima']} series de clima; relieve en {con_dem:,}/{len(idx):,} celdas ({len(idx) - con_dem} sin dato) "
              f"y cobertura en {notas['cobertura_landcover']:.0%} de las celdas")
        if extra:
            print("  capas extra: " + ", ".join(
                f"{n} ({r['anios'][0]}–{r['anios'][1]})" if r["anios"] != "fija" else n
                for n, r in notas["capas"].items()))
        if len(fuentes):
            print(f"  se retiraron {len(fuentes)} celdas con fuentes de calor fijas "
                  f"({notas['detecciones_en_fuentes']} registros excluidos según la fecha aplicable)")
    return Contexto(
        malla=malla, mascara=mascara, idx=idx, lon=LON.ravel()[idx], lat=LAT.ravel()[idx],
        municipio_id=municipio_id, municipios=municipios,
        provincia_id=prov.ravel()[idx], provincias=provincias,
        provincia_de_municipio=provincia_de_municipio,
        zona_id=zona_de_muni[municipio_id], zonas=zonas,
        constructor=constructor, clima=clima, dias_obs=dias_obs, conteo_diario=conteo,
        focos=vegetacion, n_semanas=n_semanas, rutas=rutas,
        notas=notas, fuentes=fuentes)


# ---------------------------------------------------------------------- muestra de entrenamiento
def construir_muestra(ctx, semanas, n_neg, semilla=config.SEMILLA, verboso=True):
    """Muestra caso-control: por semana, todas las celdas con fuego y `n_neg` sin fuego.

    Devuelve la matriz en régimen operativo; las columnas de cada régimen se eligen por nombre
    (columnas_de), porque las capas extra y el fuego de los últimos días van al final.
    """
    rng = np.random.default_rng(semilla)
    c = ctx.constructor
    i_cerca = c.nombres("operativo").index("rec_v11_4")
    X, y, sem, fila, nuevo = [], [], [], [], []
    negativos_totales = negativos_muestra = 0
    for k, s in enumerate(semanas):
        etiquetas = c.etiquetas(s)
        elegidas = muestrear(etiquetas, n_neg, rng)
        matriz = c.matriz(s, "operativo")[elegidas]
        X.append(matriz)
        y.append(etiquetas[elegidas])
        sem.append(np.full(len(elegidas), s, dtype=np.int32))
        fila.append(elegidas.astype(np.int32))
        nuevo.append(matriz[:, i_cerca] == 0)
        negativos_totales += int((etiquetas == 0).sum())
        negativos_muestra += int((etiquetas[elegidas] == 0).sum())
        if verboso and (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(semanas)} semanas")
    return {
        "X": np.concatenate(X), "y": np.concatenate(y), "semana": np.concatenate(sem),
        "fila": np.concatenate(fila), "nuevo": np.concatenate(nuevo),
        "anio": np.array([info_semana(s)["anio"] for s in np.concatenate(sem)], dtype=np.int16),
        "tasa_neg": negativos_muestra / max(1, negativos_totales),
    }


def columnas_de(ctx, regimen):
    """Posición, dentro de la matriz operativa, de las variables de un régimen."""
    operativo = ctx.constructor.nombres("operativo")
    return np.array([operativo.index(n) for n in ctx.constructor.nombres(regimen)])


# ---------------------------------------------------------------------- línea base "provincia"
def serie_de_provincia(ctx):
    """Índice de la serie de clima que corresponde a cada provincia.

    Por nombre cuando el archivo de clima viene por provincia; si no (clima en malla
    nativa), la serie cuyo centro queda más cerca del centro de la provincia.
    """
    def limpio(nombre):
        return "".join(ch for ch in nombre.lower() if ch.isalnum())
    tabla = ctx.clima.tabla
    por_nombre = {}
    for fila in tabla.itertuples():
        for nombre in fila.provincias.split(","):
            por_nombre[limpio(nombre)] = fila.serie
    if all(limpio(p) in por_nombre for p in ctx.provincias):
        return np.array([por_nombre[limpio(p)] for p in ctx.provincias])
    series = []
    for p in range(len(ctx.provincias)):
        lon, lat = ctx.lon[ctx.provincia_id == p].mean(), ctx.lat[ctx.provincia_id == p].mean()
        distancia = np.hypot((tabla["lon_c"] - lon) * np.cos(np.deg2rad(lat)), tabla["lat_c"] - lat)
        series.append(int(tabla["serie"].iloc[int(np.argmin(distancia))]))
    return np.array(series)


def matriz_provincia(ctx, semana, filas=None):
    """Variables del enfoque anterior: clima de la provincia, época del año y provincia.

    Todas las celdas de una provincia reciben exactamente los mismos valores.
    """
    serie = serie_de_provincia(ctx)
    antecedente = ctx.clima.antecedente(semana)[serie]           # [n_prov, vars]
    info = info_semana(semana)
    angulo = 2.0 * np.pi * info["dia_anio"] / 365.25
    epoca = np.array([np.sin(angulo), np.cos(angulo), info["semana_anio"]], dtype=np.float32)
    por_provincia = np.hstack([antecedente, np.tile(epoca, (len(serie), 1)),
                               np.eye(len(serie), dtype=np.float32)]).astype(np.float32)
    prov = ctx.provincia_id if filas is None else ctx.provincia_id[filas]
    return por_provincia[prov]


# ---------------------------------------------------------------------- puntuar la malla completa
def puntuar_malla(ctx, semanas, puntuadores, carpeta, verboso=True):
    """Calcula el puntaje de todas las celdas para cada semana y cada modelo.

    `puntuadores`: {nombre: función(ctx, semana, X_operativo) -> vector de n puntajes}.
    Escribe en `carpeta` un .npy por modelo [n_semanas, n] más las etiquetas y metadatos.
    """
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    # El evaluador puede abrir esta carpeta mientras se recalcula una partición.
    marca = carpeta / "puntuacion_en_curso"
    marca.touch()
    (carpeta / "huella.json").unlink(missing_ok=True)
    c = ctx.constructor
    i_cerca = c.nombres("operativo").index("rec_v11_4")
    forma = (len(semanas), ctx.n)
    np.save(carpeta / "semanas.npy", np.asarray(semanas, dtype=np.int32))
    y = np.lib.format.open_memmap(carpeta / "y.npy", mode="w+", dtype=np.uint8, shape=forma)
    y_tol = np.lib.format.open_memmap(carpeta / "y_tol.npy", mode="w+", dtype=np.uint8, shape=forma)
    nuevo = np.lib.format.open_memmap(carpeta / "nuevo.npy", mode="w+", dtype=np.bool_, shape=forma)
    pred = {nombre: np.lib.format.open_memmap(carpeta / f"pred_{nombre}.npy", mode="w+",
                                              dtype=np.float32, shape=forma)
            for nombre in puntuadores}
    from .metricas import dilatar_etiquetas
    for k, s in enumerate(semanas):
        X = c.matriz(s, "operativo")
        y[k] = c.etiquetas(s)
        y_tol[k] = dilatar_etiquetas(c.malla_fuego(s)).ravel()[ctx.idx]
        nuevo[k] = X[:, i_cerca] == 0
        for nombre, funcion in puntuadores.items():
            pred[nombre][k] = ctx.aplicar_mascara_fuentes(funcion(ctx, s, X), s)
        if verboso and (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(semanas)} semanas puntuadas")
    for arreglo in (y, y_tol, nuevo, *pred.values()):
        arreglo.flush()
    (carpeta / "modelos_puntuados.json").write_text(json.dumps(sorted(puntuadores)), encoding="utf-8")
    marca.unlink()
    return carpeta


# ---------------------------------------------------------------------- guardar y cargar la muestra
def guardar_muestra(muestra, ctx, carpeta):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(carpeta / "muestra_X.npy", muestra["X"])
    np.savez(carpeta / "muestra_meta.npz", **{k: muestra[k] for k in ("y", "semana", "fila", "nuevo", "anio")})
    c = ctx.constructor
    info = {
        "tasa_neg": muestra["tasa_neg"],
        "filas": int(len(muestra["y"])),
        "positivos": int(muestra["y"].sum()),
        "semanas": int(len(np.unique(muestra["semana"]))),
        "variables": {r: c.nombres(r) for r in ("estacional", "operativo")},
        "grupos": {r: c.grupos(r) for r in ("estacional", "operativo")},
        "notas": ctx.notas,
    }
    (carpeta / "muestra_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return info


def cargar_muestra(carpeta, ctx=None, *, mmap_mode=None):
    """Lee la muestra de `preparar`. Con `ctx`, verifica que se armó con las mismas variables."""
    carpeta = Path(carpeta)
    if not all((carpeta / nombre).is_file() for nombre in ("muestra_X.npy", "muestra_meta.npz", "muestra_info.json")):
        raise FileNotFoundError(
            f"Falta la tabla minable completa en {carpeta}. Ejecute primero: python -m incendios preparar")
    info = json.loads((carpeta / "muestra_info.json").read_text(encoding="utf-8"))
    if ctx is not None and info["variables"]["operativo"] != ctx.constructor.nombres("operativo"):
        antes, ahora = set(info["variables"]["operativo"]), set(ctx.constructor.nombres("operativo"))
        raise ValueError(
            f"La muestra de {carpeta} se armó con otras variables (nuevas: {sorted(ahora - antes)[:6]}, "
            f"que ya no están: {sorted(antes - ahora)[:6]}). Cambiaron las capas o el clima: vuelva a "
            f"ejecutar: python -m incendios preparar")
    if ctx is not None and huellas_distintas(info["notas"].get("huella", {}), ctx.notas["huella"]):
        raise ValueError("La muestra tiene otros insumos, variables o versión de preparación. Ejecute python -m incendios preparar.")
    exigir_contenido(carpeta / "muestra_X.npy", carpeta / "muestra_meta.npz")
    muestra = {"X": np.load(carpeta / "muestra_X.npy", mmap_mode=mmap_mode), "tasa_neg": info["tasa_neg"]}
    with np.load(carpeta / "muestra_meta.npz") as meta:
        muestra.update({k: meta[k] for k in meta.files})
    filas = info["filas"]
    if (muestra["X"].shape != (filas, len(info["variables"]["operativo"]))
            or any(k not in muestra or muestra[k].shape != (filas,) for k in ("y", "fila", "semana", "anio", "nuevo"))):
        raise ValueError("Las dimensiones de la tabla minable no coinciden. Ejecute python -m incendios preparar.")
    return muestra, info
