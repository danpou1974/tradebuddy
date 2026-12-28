# -*- coding: utf-8 -*-
"""
regime_model.py
===============
Que modelo se usa para clasificar un activo, y sobre que velas.

hmm_engine.py sabe ENTRENAR un HMM. Este archivo decide CUANDO y CON QUE, que
era donde estaba el problema. No depende de FastAPI ni de la red, asi que se
puede testear entero (test_regime_model.py).

EL PROBLEMA QUE RESUELVE

El servidor entrenaba un modelo nuevo cada 15 minutos con las ultimas velas.
Cada entrenamiento encuentra otra particion, asi que el MISMO dia, ya cerrado,
recibia otra etiqueta. Medido el 2026-12-28 sobre 30 dias pasados de BTC, ETH y
SOL: al agregar unas pocas velas cambiaban 89 de 90 etiquetas.

COMO LO RESUELVE

1. El modelo se entrena con las velas ANTERIORES a una fecha de corte fija, no
   con "las ultimas". Mientras el corte no se mueva, el modelo es el mismo.

2. El corte sale del calendario (el reloj dividido en tramos de 250 velas), no
   de cuando arranco el proceso. Render reinicia seguido y pierde la memoria:
   como el corte es el mismo antes y despues, reentrenar da el mismo modelo. Por
   eso no hace falta guardarlo en disco ni en Firestore.

3. Solo se clasifican velas CERRADAS. La vela en curso tiene el volumen a medio
   juntar y el modelo lo lee como una caida brusca: con ella adentro, SOL
   cambiaba de etiqueta dentro del mismo dia en 18 de 45 dias.

LO QUE NO PROMETE

Estable no quiere decir acertado: esto hace que la lectura sea coherente, no que
prediga mejor. Y al moverse el corte (cada 250 velas) parte de las etiquetas
viejas cambia, porque el modelo es otro.
"""

import time
from typing import Dict, Optional, Tuple

import pandas as pd

from hmm_engine import RegimeHMM, build_features

SEGUNDOS = {
    "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800,
}

# Cuantas velas anteriores al corte se usan para entrenar.
VELAS_ENTRENAMIENTO = 1000

# Cada cuantas velas se mueve el corte. Se prefiere el tramo mas largo; los
# chicos existen para monedas nuevas, que todavia no tienen historia antes de un
# corte lejano.
TRAMOS = (250, 125, 60, 30, 15)

# Con menos que esto el modelo no aprende nada util: es preferible un corte mas
# reciente. Si ni asi alcanza, se acepta hasta el minimo absoluto.
VELAS_COMODAS = 200

# build_features descarta 20 filas y RegimeHMM.fit exige 50.
VELAS_MINIMAS = 70

# Lo que hay que pedir para cubrir el entrenamiento mas el tramo en curso.
VELAS_A_PEDIR = VELAS_ENTRENAMIENTO + max(TRAMOS)

# Con 1e-5 EM da ~50 % mas de vueltas para llegar casi a lo mismo, y el CPU de
# Render es lento: la app corta a los 45 s y el Dashboard pide seis activos.
TOLERANCIA = 1e-2


class DatosInsuficientes(Exception):
    """No hay velas cerradas suficientes para entrenar."""


def _epoch(indice: pd.DatetimeIndex):
    """Segundos desde 1970, sin depender de la resolucion interna del indice."""
    return (indice - pd.Timestamp(0)) // pd.Timedelta(seconds=1)


def velas_cerradas(df: pd.DataFrame, timeframe: str, ahora: float) -> pd.DataFrame:
    """Saca la vela en curso: la que todavia no cumplio su duracion."""
    return df[_epoch(df.index) + SEGUNDOS[timeframe] <= ahora]


def _corte(ahora: float, timeframe: str, tramo: int) -> int:
    paso = SEGUNDOS[timeframe] * tramo
    return int(ahora // paso) * paso


def ventana_de_entrenamiento(
    cerradas: pd.DataFrame, timeframe: str, ahora: float
) -> Tuple[int, pd.DataFrame]:
    """El corte vigente y las velas anteriores a el.

    Dos pasadas: primero el tramo mas largo que deje velas comodas, y si ninguno
    alcanza (moneda nueva), el mas largo que llegue al minimo.
    """
    fin_de_vela = _epoch(cerradas.index) + SEGUNDOS[timeframe]
    for minimo in (VELAS_COMODAS, VELAS_MINIMAS):
        for tramo in TRAMOS:
            corte = _corte(ahora, timeframe, tramo)
            # El principio tambien es fijo. Si dependiera de cuantas velas
            # devolvio el exchange, el modelo cambiaria con cada pedido.
            desde = corte - VELAS_ENTRENAMIENTO * SEGUNDOS[timeframe]
            ventana = cerradas[(fin_de_vela <= corte) & (fin_de_vela > desde)]
            if len(ventana) >= minimo:
                return corte, ventana
    raise DatosInsuficientes(
        "hay %d velas cerradas y hacen falta al menos %d antes del corte"
        % (len(cerradas), VELAS_MINIMAS)
    )


def cuantos_estados(velas: int) -> int:
    """Siete con historia de sobra, menos para una moneda nueva.

    Siete estados sobre 80 filas son mas parametros que datos: el modelo se
    aprende el ruido de memoria y da 100 % de confianza en cualquier cosa.
    """
    return max(3, min(7, velas // 50))


# (simbolo, temporalidad) -> (corte, modelo). Se pisa al moverse el corte, asi
# que no crece con el tiempo.
_modelos: Dict[Tuple[str, str], Tuple[int, RegimeHMM]] = {}


def modelo_para(symbol: str, timeframe: str, corte: int, ventana: pd.DataFrame) -> RegimeHMM:
    """El modelo de ese activo para ese corte, entrenandolo solo si hace falta."""
    guardado = _modelos.get((symbol, timeframe))
    if guardado and guardado[0] == corte:
        return guardado[1]
    modelo = RegimeHMM(n_states=cuantos_estados(len(ventana)), tol=TOLERANCIA)
    modelo.fit(ventana, auto_select=False)
    _modelos[(symbol, timeframe)] = (corte, modelo)
    return modelo


def regimen_actual(
    symbol: str, timeframe: str, df: pd.DataFrame, ahora: Optional[float] = None
) -> dict:
    """El regimen de la ultima vela cerrada, y hasta cuando vale."""
    if ahora is None:
        ahora = time.time()
    cerradas = velas_cerradas(df, timeframe, ahora)
    corte, ventana = ventana_de_entrenamiento(cerradas, timeframe, ahora)
    modelo = modelo_para(symbol, timeframe, corte, ventana)
    # Se clasifica desde el principio de la ventana y no desde la primera vela
    # que haya llegado: el MACD arrastra memoria, y con otro punto de partida la
    # misma vela daria otro valor.
    vistas = cerradas[cerradas.index >= ventana.index[0]]
    info = modelo.current_regime(vistas)
    info["features"] = build_features(vistas).iloc[-1].to_dict()
    # La vela que sigue a la ultima cerrada termina dos duraciones despues de
    # que esta empezo. Hasta entonces la lectura no puede cambiar.
    info["vale_hasta"] = int(_epoch(vistas.index)[-1]) + 2 * SEGUNDOS[timeframe]
    return info


# ── Lecturas ya hechas ───────────────────────────────────────────────────────
#
# Como solo cuentan las velas cerradas, la respuesta es la misma hasta que
# cierre la proxima: volver a bajar 1.250 velas en cada pedido no aporta nada y
# expone a que el exchange diga que no.

_lecturas: Dict[Tuple[str, str], Tuple[int, dict]] = {}


def guardar_lectura(symbol: str, timeframe: str, info: dict) -> None:
    _lecturas[(symbol, timeframe)] = (info["vale_hasta"], info)


def lectura_guardada(
    symbol: str, timeframe: str, ahora: Optional[float] = None, velas_de_gracia: int = 0
) -> Optional[dict]:
    """La lectura vigente, o None.

    velas_de_gracia es para cuando el exchange no contesta: la lectura de la vela
    anterior, hecha con el modelo, vale mas que ninguna.
    """
    if ahora is None:
        ahora = time.time()
    guardada = _lecturas.get((symbol, timeframe))
    if guardada and ahora < guardada[0] + velas_de_gracia * SEGUNDOS[timeframe]:
        return guardada[1]
    return None
