"""Reutilización de modelos y predicciones en `modelar`: solo si son de la preparación y las variables de ahora."""
import joblib
import numpy as np
import pytest

from incendios import flujo, modelos
from incendios.pasos import modelar
from incendios.rutas import PunteroLFS

PUNTERO = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 12345\n"


def test_un_modelo_guardado_solo_vale_con_la_misma_preparacion_y_exclusiones(ctx_sintetico, muestra_sintetica):
    ctx = ctx_sintetico
    modelo = modelos.entrenar("gbm", "operativo", muestra_sintetica, ctx, rapido=True, excluir=["prec_7"])
    assert modelar.modelo_vigente(modelo, ctx, ["prec_7"]) and modelar.modelo_vigente(modelo, ctx)
    assert not modelar.modelo_vigente(modelo, ctx, ["prec_7", "prec_90"])          # otras exclusiones
    modelo.info["huella"] = {k: v for k, v in modelo.info["huella"].items() if k != "preparacion"}
    assert not modelar.modelo_vigente(modelo, ctx, ["prec_7"])                     # preparación anterior
    modelo.info["huella"] = dict(ctx.notas["huella"], focos_hasta="2030-01-01")
    assert modelar.modelo_vigente(modelo, ctx, ["prec_7"])                         # focos más recientes: sí vale
    modelo.info["huella"] = None
    assert not modelar.modelo_vigente(modelo, ctx)
    assert not modelar.modelo_vigente(modelos.ModeloProvincia(None, 0.1), ctx)


def test_entrenar_o_cargar_dice_si_entreno_y_no_reutiliza_un_modelo_de_otra_preparacion(tmp_path):
    ruta = tmp_path / "validacion" / "m.joblib"
    llamadas = []

    def fabrica():
        llamadas.append(1)
        return {"n": len(llamadas)}

    assert modelar.entrenar_o_cargar(ruta, False, fabrica) == ({"n": 1}, True)
    assert modelar.entrenar_o_cargar(ruta, False, fabrica) == ({"n": 1}, False)            # reutiliza
    assert modelar.entrenar_o_cargar(ruta, False, fabrica, vigente=lambda m: False) == ({"n": 2}, True)
    assert joblib.load(ruta) == {"n": 2}
    assert modelar.entrenar_o_cargar(ruta, True, fabrica) == ({"n": 3}, True)             # --rehacer


def test_un_modelo_sin_descargar_de_git_lfs_da_un_error_claro(tmp_path):
    ruta = tmp_path / "m.joblib"
    ruta.write_text(PUNTERO, encoding="utf-8")
    with pytest.raises(PunteroLFS, match="git lfs pull"):
        modelar.entrenar_o_cargar(ruta, False, lambda: 1)


def test_la_ablacion_no_mide_grupos_que_el_modelo_ya_excluye_y_reentrena_los_de_otra_preparacion(
        ctx_sintetico, muestra_sintetica, tmp_path, monkeypatch, capsys):
    import dataclasses
    from incendios.rutas import Rutas
    ctx = dataclasses.replace(ctx_sintetico, rutas=Rutas(datos=ctx_sintetico.rutas.datos, salida=tmp_path))
    grupos = ctx.constructor.grupos("operativo")
    fuera = list(grupos["cobertura"])                       # el modelo ya no usa la cobertura
    seleccion = {"excluir": fuera, "parametros": {"max_leaf_nodes": 7}, "operativo": {"n_iter": 5}}
    puntuadas = []
    monkeypatch.setattr(flujo, "puntuar_malla",
                        lambda c, semanas, puntuadores, carpeta: puntuadas.append(sorted(puntuadores)))
    filas = muestra_sintetica["anio"] <= 2016
    modelar.ablacion(ctx, muestra_sintetica, filas, seleccion, rehacer=False)
    assert "sin_cobertura" not in puntuadas[0] and "sin_historial" in puntuadas[0]
    assert not (tmp_path / "models" / "ablacion" / "sin_cobertura.joblib").exists()
    assert "ya excluye todo el grupo" in capsys.readouterr().out
    # un modelo guardado con otra preparación no se reutiliza
    ruta = tmp_path / "models" / "ablacion" / "sin_historial.joblib"
    viejo = joblib.load(ruta)
    viejo.info["huella"] = {k: v for k, v in viejo.info["huella"].items() if k != "preparacion"}
    viejo.info["marca"] = "viejo"
    joblib.dump(viejo, ruta)
    modelar.ablacion(ctx, muestra_sintetica, filas, seleccion, rehacer=False)
    assert "marca" not in joblib.load(ruta).info and "se reentrena" in capsys.readouterr().out
    assert len(puntuadas) == 2                               # y se vuelve a puntuar


def test_las_predicciones_que_son_punteros_de_lfs_cuentan_como_ausentes(ctx_sintetico, tmp_path):
    huella = ctx_sintetico.notas["huella"]
    (tmp_path / "y.npy").write_text(PUNTERO, encoding="utf-8")
    (tmp_path / "pred_gbm.npy").write_text(PUNTERO, encoding="utf-8")
    flujo.anotar_huella(tmp_path, huella)
    assert not flujo.predicciones_vigentes(tmp_path, huella, ["gbm"])
    from incendios import evaluacion
    with pytest.raises(PunteroLFS, match="git lfs pull"):
        evaluacion.cargar_predicciones(tmp_path)
    np.save(tmp_path / "y.npy", np.zeros((1, 2), np.uint8))
    np.save(tmp_path / "pred_gbm.npy", np.zeros((1, 2), np.float32))
    for nombre in ("y_tol", "nuevo", "semanas"):
        assert not flujo.predicciones_vigentes(tmp_path, huella, ["gbm"])
        np.save(tmp_path / f"{nombre}.npy", np.zeros(1 if nombre == "semanas" else (1, 2)))
    assert flujo.predicciones_vigentes(tmp_path, huella, ["gbm"])

    np.save(tmp_path / "pred_gbm.npy", np.zeros((2, 1)))
    assert not flujo.predicciones_vigentes(tmp_path, huella, ["gbm"])
    (tmp_path / "pred_gbm.npy").write_bytes(b"incompleto")
    assert not flujo.predicciones_vigentes(tmp_path, huella, ["gbm"])


def test_solo_un_ajuste_publicado_identico_hereda_la_firma(tmp_path):
    import json
    from types import SimpleNamespace
    from incendios.rutas import sha256_archivo
    ruta = tmp_path / "despliegue" / "final.joblib"
    ruta.parent.mkdir()
    meta = tmp_path / "metadatos"
    meta.mkdir()
    modelo = SimpleNamespace(info={"huella": {"preparacion": "v2"}})
    joblib.dump(modelo, ruta)
    registro = {"archivos": {"despliegue/final.joblib": sha256_archivo(ruta)},
                "insumos_entrenamiento": {"clima": "corte publicado"}}
    (meta / "insumos_publicados.json").write_text(json.dumps(registro))
    assert modelos.cargar_ajuste(ruta).info["huella"]["insumos_entrenamiento"] == registro["insumos_entrenamiento"]
    modelo.otro = True
    joblib.dump(modelo, ruta)
    assert "insumos_entrenamiento" not in modelos.cargar_ajuste(ruta).info["huella"]


@pytest.mark.parametrize("cambio", [{"n_iter": 12}, {"parametros": {"max_leaf_nodes": 31}}, {"semillas": [77]}])
def test_modelo_guardado_respeta_la_configuracion_del_gbm(ctx_sintetico, cambio):
    from types import SimpleNamespace
    seleccion = {"operativo": {"n_iter": 10}, "parametros": {}}
    firma = modelar.firma_gbm(seleccion, "operativo")
    modelo = SimpleNamespace(info={**firma, "huella": ctx_sintetico.notas["huella"]})
    assert modelar.modelo_vigente(modelo, ctx_sintetico, ajuste_gbm=firma)
    assert not modelar.modelo_vigente(modelo, ctx_sintetico, ajuste_gbm={**firma, **cambio})


def test_puntuar_con_otras_columnas_de_contexto_preserva_las_probabilidades(ctx_sintetico, muestra_sintetica):
    modelo = modelos.entrenar("gbm", "operativo", muestra_sintetica, ctx_sintetico, rapido=True)
    X = muestra_sintetica["X"][:50]
    antes = modelo.puntaje(X)
    nombres = ["capa_cartografica", *ctx_sintetico.constructor.nombres("operativo")]
    ampliada = np.column_stack([np.zeros(len(X), dtype=X.dtype), X])
    modelo.alinear_columnas(nombres)
    np.testing.assert_array_equal(antes, modelo.puntaje(ampliada))
