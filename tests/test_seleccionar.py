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
