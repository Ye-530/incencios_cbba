"""Capas anuales de Google Earth Engine llevadas a la malla de 500 m del proyecto.

Earth Engine hace el trabajo pesado: agrega los píxeles de 30 m a 500 m sobre la malla del
proyecto y devuelve arreglos chicos con `computePixels`. Así no se bajan imágenes de gigas.

    quemas           Área quemada MODIS MCD64A1 (500 m, mensual desde 2000): fracción de la celda
                     quemada en cada año.
    perdida_bosque   Global Forest Change de Hansen (30 m): fracción de la celda que perdió bosque
                     cada año (2001–2024) y cobertura de árboles en 2000.
    cobertura        MapBiomas Bolivia (30 m, anual): fracción de la celda en cada tipo de
                     cobertura y la conversión de vegetación natural a uso agropecuario en 3 años.
    poblacion        WorldPop R2025A (100 m): conteo nativo ponderado por fracción de la celda de salida.

La conexión a Earth Engine vive en `ClienteEE`; el resto se prueba con un cliente falso.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import capas

LIMITE_BYTES = 24_000_000          # Earth Engine acepta hasta 48 MB por solicitud: queda margen
MAX_PIXELES_POR_CELDA = 1024       # píxeles de entrada que se promedian por celda (30 m → 500 m: ~400)

# El manifiesto reúne la edición, la leyenda y ambos productos del proveedor.
MAPBIOMAS = json.loads(Path(__file__).with_name("mapbiomas_bolivia.json").read_text(encoding="utf-8"))
MAPBIOMAS_URBANO = MAPBIOMAS["urbano"]
CLASES_MAPBIOMAS = MAPBIOMAS["grupos"]
NO_OBSERVADO = 27
def edicion_mapbiomas(anio):
    return max((e for e in MAPBIOMAS["colecciones"] if e["desde"] <= anio), key=lambda e: e["desde"])


def grupos_mapbiomas(anio):
    if edicion_mapbiomas(anio)["prefijo"] == "collection_4":
        return {**CLASES_MAPBIOMAS, **MAPBIOMAS["grupos_coleccion4"]}
    return CLASES_MAPBIOMAS


def firma_cobertura(anio):
    # La transición usa también la edición y las clases del año de partida.
    definiciones = [(edicion_mapbiomas(a), grupos_mapbiomas(a)) for a in (anio - 3, anio)]
    return hashlib.sha256(json.dumps(definiciones, sort_keys=True).encode()).hexdigest()


CAPAS = {
    "quemas": {
        "activo": "MODIS/061/MCD64A1",
        "descripcion": "Área quemada MODIS MCD64A1 (500 m): fracción de la celda quemada en el año",
        "anuales": ["quema"], "estaticas": [], "desde": 2001, "bandas_por_pedido": 8,
    },
    "perdida_bosque": {
        "activo": "UMD/hansen/global_forest_change_2025_v1_13",
        "descripcion": "Hansen Global Forest Change v1.13 (30 m): fracción de la celda que perdió bosque en el año",
        "anuales": ["perdida"], "estaticas": ["arboles_2000"], "desde": 2001, "bandas_por_pedido": 6,
    },
    "cobertura": {
        "activo": MAPBIOMAS["coleccion_anual"],
        "descripcion": "MapBiomas Bolivia (30 m): fracción de la celda en cada cobertura y conversión a uso agropecuario",
        "anuales": list(CLASES_MAPBIOMAS) + ["conversion3"], "estaticas": [], "desde": 2010,
        "bandas_por_pedido": 4,
    },
    "poblacion": {
        "activo": "WorldPop/GP/100m/R2025A/v1/pop",
        "descripcion": "WorldPop R2025A: personas por píxel nativo, ponderadas sobre la celda",
        "anuales": ["poblacion"], "estaticas": [], "desde": 2015, "bandas_por_pedido": 8,
    },
}
ANIOS_HANSEN = (2001, 2025)


def transformacion(malla):
    return [malla.celda, 0, malla.oeste, 0, -malla.celda, malla.norte]


def grilla(malla):
    """Malla de salida para computePixels: exactamente la malla del proyecto."""
    return {"dimensions": {"width": malla.ncols, "height": malla.nfilas},
            "affineTransform": {"scaleX": malla.celda, "shearX": 0, "translateX": malla.oeste,
                                "shearY": 0, "scaleY": -malla.celda, "translateY": malla.norte},
            "crsCode": "EPSG:4326"}


def trozos(lista, n):
    return [list(lista[i:i + n]) for i in range(0, len(lista), n)]


def bandas_por_pedido(malla, deseadas):
    return max(1, min(int(deseadas), LIMITE_BYTES // (malla.ncols * malla.nfilas * 4)))


def a_diccionario(resultado, nombres):
    """Resultado de computePixels (arreglo estructurado o común) → {banda: float32 2D}, -1 = sin dato."""
    arr = np.asarray(resultado)
    if arr.dtype.names:
        salida = {n: np.array(arr[n], dtype=np.float32) for n in nombres}
    elif arr.ndim == 2 and len(nombres) == 1:
        salida = {nombres[0]: arr.astype(np.float32)}
    elif arr.ndim == 3 and arr.shape[-1] == len(nombres):
        salida = {n: arr[..., i].astype(np.float32) for i, n in enumerate(nombres)}
    else:
        raise ValueError(f"Se pidieron {len(nombres)} bandas y llegó un arreglo de forma {arr.shape}")
    for v in salida.values():
        v[v < -0.5] = np.nan
    return salida


def descargar(nombre, malla, carpeta, cliente, verboso=False):
    """Baja (o completa) una capa y la guarda en `carpeta/<nombre>.npz`. Devuelve la ruta.

    Actualiza los años nuevos y los que cambiaron de edición o leyenda. Cada año se
    guarda de forma atómica con su firma para reanudar una descarga interrumpida.
    """
    definicion = CAPAS[nombre]
    ruta = Path(carpeta) / f"{nombre}.npz"
    previa = capas.cargar(ruta, malla) if ruta.exists() else None
    anios_disp = sorted(a for a in cliente.anios(nombre) if a >= definicion["desde"])
    tenidos = set(previa.anios) if previa else set()
    anuales = {v: dict(zip(previa.anios, previa.anuales[v])) if previa else {} for v in definicion["anuales"]}
    estaticas = dict(previa.estaticas) if previa else {}
    meta = {"activo": definicion["activo"], "descripcion": definicion["descripcion"]}
    firmas = dict(previa.meta.get("firmas_anuales", {})) if previa else {}
    if nombre == "cobertura":
        meta["firmas_anuales"] = firmas
    por_pedido = bandas_por_pedido(malla, definicion["bandas_por_pedido"])

    def pedir(bandas):
        datos = {}
        for trozo in trozos(bandas, por_pedido):
            datos.update(cliente.pixeles(nombre, trozo, malla))
        return datos

    def guardar_todo():
        anios = sorted(set.intersection(*[set(d) for d in anuales.values()])) if anuales else []
        capas.guardar(ruta, nombre, malla, anios,
                      {v: np.stack([anuales[v][a] for a in anios]) if anios else
                       np.zeros((0,) + malla.forma, np.float32) for v in anuales},
                      estaticas, meta)

    faltan_fijas = [e for e in definicion["estaticas"] if e not in estaticas]
    if faltan_fijas:
        estaticas.update(pedir(faltan_fijas))
    nuevos = [a for a in anios_disp if a not in tenidos or
              (nombre == "cobertura" and firmas.get(str(a)) != firma_cobertura(a))]
    for anio in reversed(nuevos):  # la cartografía más reciente queda disponible primero
        if verboso:
            print(f"    {nombre} {anio}...", flush=True)
        datos = pedir([f"{v}_{anio}" for v in definicion["anuales"]])
        for v in definicion["anuales"]:
            anuales[v][anio] = datos[f"{v}_{anio}"]
        if nombre == "cobertura":
            firmas[str(anio)] = firma_cobertura(anio)
        guardar_todo()
    if not nuevos and (faltan_fijas or previa is None or any(previa.meta.get(k) != v for k, v in meta.items())):
        guardar_todo()
    return ruta


class ClienteEE:
    """Conexión real a Earth Engine. Necesita `pip install earthengine-api`, haber ejecutado una vez
    `earthengine authenticate` y el ID de un proyecto de Google Cloud registrado en Earth Engine."""

    def __init__(self, proyecto, autenticar=False):
        try:
            import ee
        except ImportError as error:
            raise ImportError("Falta el paquete de Earth Engine: pip install earthengine-api") from error
        if not proyecto:
            raise ValueError("Falta el ID del proyecto de Earth Engine en credenciales.json (earth_engine.proyecto)")
        if autenticar:
            ee.Authenticate()            # abre el navegador para iniciar sesión con la cuenta de Google
        ee.Initialize(project=proyecto)
        self.ee = ee

    # ------------------------------------------------------------------ años disponibles
    def anios(self, nombre):
        ee = self.ee
        activo = CAPAS[nombre]["activo"]
        if nombre == "quemas":
            col = ee.ImageCollection(activo)
            ultima = ee.Date(col.aggregate_max("system:time_start"))
            anio, mes = ultima.get("year").getInfo(), ultima.get("month").getInfo()
            return list(range(2001, anio + 1 if mes == 12 else anio))       # solo años completos
        if nombre == "perdida_bosque":
            return list(range(ANIOS_HANSEN[0], ANIOS_HANSEN[1] + 1))
        if nombre == "cobertura":
            indices = ee.ImageCollection(activo).aggregate_array("system:index").getInfo()
            disponibles = set(indices)
            anios = sorted({int(i.split("_")[2]) for i in indices if i.startswith("collection_")})
            compatibles = [a for a in anios if self._indice_mapbiomas(a) in disponibles]
            otras_ediciones = sorted(set(anios) - set(compatibles))
            if otras_ediciones:
                print(f"MapBiomas: hay años sólo en ediciones distintas del manifiesto: {otras_ediciones}. "
                      "Revise el activo y su leyenda antes de incorporarlos.")
            return compatibles
        if nombre == "poblacion":
            col = ee.ImageCollection(activo).filter(ee.Filter.eq("country", "BOL"))
            return sorted(int(a) for a in col.aggregate_array("year").distinct().getInfo())
        raise KeyError(nombre)

    # ------------------------------------------------------------------ imágenes por banda
    def _a_malla(self, imagen, malla, reductor):
        return (imagen.toFloat()
                .reduceResolution(reducer=reductor, maxPixels=MAX_PIXELES_POR_CELDA)
                .reproject(crs="EPSG:4326", crsTransform=transformacion(malla))
                .unmask(-1))

    @staticmethod
    def _indice_mapbiomas(anio):
        edicion = edicion_mapbiomas(anio)
        return f"{edicion['prefijo']}_{anio}_{edicion['version']}"

    def _mapbiomas(self, anio):
        img = self.ee.Image(f"{CAPAS['cobertura']['activo']}/{self._indice_mapbiomas(anio)}").select("classification")
        return img.updateMask(img.neq(NO_OBSERVADO).And(img.gt(0)))

    def _imagen(self, nombre, banda, malla):
        ee = self.ee
        media = ee.Reducer.mean()
        if nombre == "quemas":
            anio = int(banda.rsplit("_", 1)[1])
            col = (ee.ImageCollection(CAPAS["quemas"]["activo"])
                   .filterDate(f"{anio}-01-01", f"{anio + 1}-01-01").select("BurnDate"))
            # un compuesto pierde la proyección de origen: se le devuelve la de MODIS
            # unmask(0): píxeles sin quema deben ser 0, no sin-dato (evita NaN en 3 variables)
            quemado = col.max().gt(0).unmask(0).setDefaultProjection(col.first().projection())
            return self._a_malla(quemado, malla, media)
        if nombre == "perdida_bosque":
            gfc = ee.Image(CAPAS["perdida_bosque"]["activo"])
            tierra = gfc.select("datamask").eq(1)
            if banda == "arboles_2000":
                return self._a_malla(gfc.select("treecover2000").divide(100).updateMask(tierra), malla, media)
            anio = int(banda.rsplit("_", 1)[1])
            # unmask(0): píxeles de tierra sin pérdida ese año → 0, no sin-dato (evita fuga de futuro)
            return self._a_malla(gfc.select("lossyear").eq(anio - 2000).updateMask(tierra).unmask(0), malla, media)
        if nombre == "cobertura":
            variable, anio = banda.rsplit("_", 1)
            anio = int(anio)
            if variable == "conversion3":
                base, final = grupos_mapbiomas(anio - 3), grupos_mapbiomas(anio)
                natural = base["bosque"] + base["natural"]
                agro = final["pasto"] + final["agricultura"] + final["mosaico"]
                antes = self._mapbiomas(anio - 3).remap(natural, [1] * len(natural), 0)
                ahora = self._mapbiomas(anio).remap(agro, [1] * len(agro), 0)
                return self._a_malla(antes.And(ahora), malla, media)
            codigos = grupos_mapbiomas(anio)[variable]
            return self._a_malla(self._mapbiomas(anio).remap(codigos, [1] * len(codigos), 0), malla, media)
        if nombre == "poblacion":
            anio = int(banda.rsplit("_", 1)[1])
            img = (ee.ImageCollection(CAPAS["poblacion"]["activo"]).filter(ee.Filter.eq("country", "BOL"))
                   .filter(ee.Filter.eq("year", anio)).first().select("population"))
            return self._a_malla(img.unmask(0), malla, ee.Reducer.sum())   # suma ponderada por fracción del píxel de salida (Earth Engine)
        raise KeyError(nombre)

    def urbano_cartografico(self, malla, anios, destino):
        """Guarda la fracción urbana de MapBiomas para el visor, en la malla local."""
        activo = MAPBIOMAS_URBANO["activo"]
        imagen = self.ee.Image(activo)
        anios = sorted(set(anios))
        fracciones = []
        for anio in anios:
            clase = imagen.select(f"classification_{anio}")
            observada = clase.updateMask(clase.gt(0).And(clase.neq(NO_OBSERVADO)))
            urbano = self._a_malla(observada.eq(MAPBIOMAS_URBANO["clase"]), malla, self.ee.Reducer.mean()).rename("urbano")
            respuesta = self.ee.data.computePixels({"expression": urbano, "fileFormat": "NUMPY_NDARRAY",
                                                    "grid": grilla(malla)})
            fracciones.append(a_diccionario(respuesta, ["urbano"])["urbano"])
        capas.guardar(destino, "urbano", malla, anios, {"urbano": np.stack(fracciones)}, {},
                      MAPBIOMAS_URBANO)

    def pixeles(self, nombre, bandas, malla):
        ee = self.ee
        imagen = ee.Image.cat([self._imagen(nombre, b, malla).rename(b) for b in bandas])
        resultado = ee.data.computePixels({"expression": imagen, "fileFormat": "NUMPY_NDARRAY",
                                           "grid": grilla(malla)})
        return a_diccionario(resultado, bandas)
