import numpy as np

from incendios.pasos.seleccionar import conteos, diferencias, medir_muestra
from incendios.pasos.visor import mapas_archivados


def test_empates_y_focos_nuevos_usan_el_mismo_territorio():
    y = np.array([1, 1, 0, 0], dtype=bool)
    nuevo = np.array([0, 1, 1, 1], dtype=bool)
    assert np.allclose(conteos(y, nuevo, [1, 1, 0, 0]), [0.2, 0.1])


def test_remuestreo_pareado_con_semana_vacia():
    indices = np.array([[0, 0], [0, 1], [1, 1]])
    resultado = diferencias([0, 2], np.array([0, 1]), np.array([0, 4]), indices)
    assert np.allclose(resultado, [25, 25, 25])


def test_visor_solo_enlaza_mapas_archivados_existentes(tmp_path):
    carpeta = tmp_path / "semanal"
    semana = carpeta / "2026-11-23"
    semana.mkdir(parents=True)
    for modo in ("estacional", "operativo"):
        (semana / f"riesgo_{modo}_2026-11-23.json").write_text("{}")
    (semana / "riesgo_operativo_2026-11-23.png").touch()
    assert mapas_archivados(carpeta) == {
        "operativo_2026-11-23": "semanal/2026-11-23/riesgo_operativo_2026-11-23.png"
    }


def test_muestra_ponderada_reconstruye_el_cupo_de_la_malla():
    # Un positivo y tres negativos representan una semana de cien celdas.
    muestra = {"semana": np.zeros(4), "y": np.array([1, 0, 0, 0]),
               "nuevo": np.array([True, False, False, False])}
    totales, aciertos, esperadas = medir_muestra(muestra, np.arange(4), np.full(4, .01), 100)
    assert totales.tolist() == [[1, 1]]
    assert np.allclose(aciertos, [[.05, .05]])
    assert np.isclose(esperadas, 1)


def test_contexto_territorial_conserva_faltantes_y_usa_la_celda_de_cada_prioridad():
    from incendios.malla import Malla
    from incendios.pasos.visor import contexto_prioridades
    from incendios.capas import Capa
    malla = Malla(0, 1, 0.5, 2, 1)
    series = {"operativo": [{"top": [[.75, .75, .02, 0], [.75, .25, .01, 0]]}]}
    vias = Capa("caminos", [], {}, {"dist_via_km": np.array([[0., 1.2]])}, {})
    resultado = contexto_prioridades(series, malla, vias)
    assert resultado[0] == {"via_km": 0.}
    assert resultado[1] == {"via_km": 1.2}
    assert contexto_prioridades(series, malla, None)[0]["via_km"] is None

def test_cobertura_urbana_y_natural_segun_anio(tmp_path):
    import base64
    import io
    from PIL import Image
    from incendios import capas
    from incendios.malla import Malla
    from incendios.pasos.visor import mapa_cobertura_anual, mapa_urbano_anual

    malla = Malla(0, 1, .5, 2, 1)
    bosque = np.array([[[.2, np.nan]], [[.6, np.nan]]])
    clases = {k: np.zeros_like(bosque) for k in ("pasto", "agricultura", "mosaico", "no_vegetado", "agua")}
    clases.update(bosque=bosque, natural=np.full_like(bosque, .1), agua=1 - bosque - .1)
    ruta = tmp_path / "capa.npz"
    capas.guardar(ruta, "cobertura", malla, [2024, 2025], clases, {})
    mapas = mapa_cobertura_anual(ruta, malla, [2023, 2024, 2027])
    def pixeles(datos):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(datos)))).tolist()
    assert set(mapas["vegetacion_anual"]) == {"2024", "2025"}
    assert pixeles(mapas["vegetacion_anual"]["2024"]) == [[30, 255]]
    assert pixeles(mapas["vegetacion_anual"]["2025"]) == [[70, 255]]
    capas.guardar(ruta, "urbano", malla, [2024, 2025], {"urbano": bosque}, {})
    assert pixeles(mapa_urbano_anual(ruta, malla)["2025"]) == [[60, 255]]


def test_poblacion_del_visor_conserva_unidad_y_valores_pequenos():
    import base64
    from io import BytesIO
    from PIL import Image
    from incendios.pasos.visor import raster_poblacion
    valores = np.array([[0, 0.001, 1, np.nan]])
    png = raster_poblacion(valores, .005, 3/3600)
    pixeles = np.asarray(Image.open(BytesIO(base64.b64decode(png)))).astype(int)
    assert (256*pixeles[:,:,0]+pixeles[:,:,1]).tolist() == [[0, 1, 361, 65535]]
