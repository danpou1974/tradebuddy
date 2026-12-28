# -*- coding: utf-8 -*-
"""
Tests del modelo de regimenes: que un dia ya cerrado no cambie de etiqueta.

Es el bug que habia: el servidor reentrenaba cada 15 minutos con las ultimas
velas y el mismo dia pasado salia "Lateral", "Acumulacion" o "Alcista" segun
cuando se preguntara. Medido con velas reales: cambiaban 89 de 90.

Sin red: velas sinteticas y exchanges falsos.

Corre con: python -m unittest test_regime_model
"""

import asyncio
import contextlib
import io
import sys
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, '.')

if 'stripe' not in sys.modules:
    _m = types.ModuleType('stripe')
    _m.__getattr__ = lambda k: types.SimpleNamespace()
    sys.modules['stripe'] = _m

import api_server  # noqa: E402
import data_fetcher  # noqa: E402
import regime_model as rm  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from hmm_engine import RegimeHMM, build_features  # noqa: E402

DIA = 86400
# Justo despues de un corte de 250 dias, con 40 dias por delante sin otro corte.
CORTE = 83 * 250 * DIA


def velas(n, hasta, paso=DIA, semilla=1):
    """n velas cerradas; la ultima termina en `hasta`. Tramos de sube/baja/plano."""
    rng = np.random.default_rng(semilla)
    fase = (np.arange(n) // 40) % 3
    deriva = np.array([0.006, -0.007, 0.0])[fase]
    ruido = np.array([0.012, 0.025, 0.006])[fase]
    cierre = 100 * np.exp(np.cumsum(rng.normal(deriva, ruido)))
    vol = 1000 * np.exp(rng.normal(0, 0.3, n))
    indice = pd.to_datetime([hasta - (n - i) * paso for i in range(n)], unit='s')
    return pd.DataFrame({'open': cierre, 'high': cierre * 1.01, 'low': cierre * 0.99,
                         'close': cierre, 'volume': vol}, index=indice)


def callado(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


class UnDiaCerradoNoCambia(unittest.TestCase):
    """Una serie de 1.340 dias que se va revelando de a uno."""

    @classmethod
    def setUpClass(cls):
        cls.todas = velas(1340, CORTE + 40 * DIA)

    def setUp(self):
        rm._modelos.clear()

    def hasta_el_dia(self, k):
        """Lo que devuelve el exchange a las 12:00 del dia k despues del corte."""
        ahora = CORTE + k * DIA + DIA // 2
        return self.todas[self.todas.index <= pd.to_datetime(ahora, unit='s')], ahora

    def etiquetas(self, k):
        """Las que el modelo vigente ese dia les da a los 20 dias del corte."""
        df, ahora = self.hasta_el_dia(k)
        cerradas = rm.velas_cerradas(df, '1d', ahora)
        corte, ventana = rm.ventana_de_entrenamiento(cerradas, '1d', ahora)
        modelo = callado(rm.modelo_para, 'X/USDT', '1d', corte, ventana)
        p = modelo.predict(cerradas[cerradas.index >= ventana.index[0]])
        fin = pd.to_datetime(CORTE, unit='s')
        return p['regime'][p.index < fin].iloc[-20:].tolist()

    def assertMismaLectura(self, a, b):
        # Las probabilidades se comparan redondeadas: KMeans reparte la suma
        # entre hilos y el orden mueve el decimal 11. La respuesta lleva 4.
        self.assertEqual((a['regime'], a['stability']), (b['regime'], b['stability']))
        self.assertEqual(set(a['posteriors']), set(b['posteriors']))
        for k in a['posteriors']:
            self.assertAlmostEqual(a['posteriors'][k], b['posteriors'][k], places=5)

    def test_al_llegar_velas_nuevas_no_se_reescriben_los_dias_viejos(self):
        # EL TEST QUE IMPORTA. Se limpia la memoria cada vez: es lo que hace
        # Render al reiniciar, y es donde aparecia el bug.
        primera = self.etiquetas(5)
        for k in (12, 25, 38):
            rm._modelos.clear()
            self.assertEqual(self.etiquetas(k), primera, 'cambio el pasado (dia %d)' % k)

    def test_reiniciar_el_servidor_da_lo_mismo(self):
        df, ahora = self.hasta_el_dia(30)
        antes = callado(rm.regimen_actual, 'X/USDT', '1d', df, ahora)
        rm._modelos.clear()
        self.assertMismaLectura(callado(rm.regimen_actual, 'X/USDT', '1d', df, ahora), antes)

    def test_que_el_exchange_devuelva_mas_historia_no_cambia_nada(self):
        # OKX y KuCoin no devuelven la misma cantidad. El principio es fijo.
        df, ahora = self.hasta_el_dia(30)
        antes = callado(rm.regimen_actual, 'X/USDT', '1d', df, ahora)
        rm._modelos.clear()
        recorte = df.iloc[len(df) - 1040:]
        self.assertLess(len(recorte), len(df))
        self.assertMismaLectura(callado(rm.regimen_actual, 'X/USDT', '1d', recorte, ahora), antes)

    def test_la_vela_en_curso_no_mueve_la_etiqueta(self):
        df, ahora = self.hasta_el_dia(30)
        antes = callado(rm.regimen_actual, 'X/USDT', '1d', df, ahora)
        # Un derrumbe del 40 % con casi nada de volumen, en la vela sin cerrar.
        roto = df.copy()
        roto.iloc[-1] = [60, 60, 50, 50, 1]
        self.assertMismaLectura(callado(rm.regimen_actual, 'X/USDT', '1d', roto, ahora), antes)

    def test_y_la_misma_vela_ya_cerrada_si_cuenta(self):
        # El reves del anterior: si no, no clasificar nunca nada tambien pasa.
        df, ahora = self.hasta_el_dia(30)
        cerradas = rm.velas_cerradas(df, '1d', ahora)
        self.assertEqual(len(df) - len(cerradas), 1)
        self.assertEqual(len(rm.velas_cerradas(df, '1d', ahora + DIA // 2)), len(df))

    def test_entrena_una_sola_vez_por_corte(self):
        with mock.patch.object(RegimeHMM, 'fit', autospec=True, side_effect=RegimeHMM.fit) as fit:
            for k in (5, 6, 7):
                df, ahora = self.hasta_el_dia(k)
                callado(rm.regimen_actual, 'X/USDT', '1d', df, ahora)
        self.assertEqual(fit.call_count, 1)

    def test_al_moverse_el_corte_si_se_renueva(self):
        # Un modelo que no se renueva nunca tambien seria un bug.
        df = velas(1340, CORTE + 260 * DIA)
        corte, _ = rm.ventana_de_entrenamiento(df, '1d', CORTE + 249 * DIA)
        self.assertEqual(corte, CORTE)
        corte, _ = rm.ventana_de_entrenamiento(df, '1d', CORTE + 251 * DIA)
        self.assertEqual(corte, CORTE + 250 * DIA)


class MonedasNuevas(unittest.TestCase):
    def test_con_poca_historia_usa_un_corte_mas_cercano(self):
        ahora = CORTE + 100 * DIA
        # 290 dias de vida: antes del corte largo solo hay 190, que no alcanzan.
        corte, ventana = rm.ventana_de_entrenamiento(velas(290, ahora), '1d', ahora)
        self.assertGreater(corte, CORTE)
        self.assertGreaterEqual(len(ventana), rm.VELAS_COMODAS)

    def test_con_muy_poca_llega_al_minimo(self):
        ahora = CORTE + 100 * DIA
        _, ventana = rm.ventana_de_entrenamiento(velas(110, ahora), '1d', ahora)
        self.assertGreaterEqual(len(ventana), rm.VELAS_MINIMAS)

    def test_sin_historia_lo_dice(self):
        with self.assertRaises(rm.DatosInsuficientes):
            rm.ventana_de_entrenamiento(velas(60, CORTE), '1d', CORTE)

    def test_menos_velas_menos_estados(self):
        self.assertEqual(rm.cuantos_estados(1000), 7)
        self.assertEqual(rm.cuantos_estados(200), 4)
        self.assertEqual(rm.cuantos_estados(70), 3)


class LasVelasSinVolumen(unittest.TestCase):
    def test_no_dan_infinito(self):
        # NEAR semanal devolvia un 500 por esto.
        df = velas(120, CORTE)
        df.loc[df.index[40:43], 'volume'] = 0
        f = build_features(df)
        self.assertTrue(np.isfinite(f.values).all())
        self.assertEqual(f['vol_change'].loc[df.index[41]], 0.0)
        self.assertEqual(f['vol_change'].loc[df.index[40]], -5.0)
        self.assertEqual(f['vol_change'].loc[df.index[43]], 5.0)


class LaEstabilidadCuentaElRegimen(unittest.TestCase):
    def test_dos_estados_con_el_mismo_nombre_no_cortan_la_cuenta(self):
        m = RegimeHMM(n_states=3)
        m.labels = {0: 'Lateral', 1: 'Lateral', 2: 'Alcista'}
        m.model = types.SimpleNamespace(n_components=3)
        estados = [2, 0, 1, 0, 1]
        p = pd.DataFrame({'state': estados, 'regime': [m.labels[e] for e in estados],
                          'confidence': 0.9, 'prob_0': 0.5, 'prob_1': 0.4, 'prob_2': 0.1})
        with mock.patch.object(m, 'predict', return_value=p):
            r = m.current_regime(None)
        self.assertEqual(r['stability'], 4)
        self.assertAlmostEqual(r['confidence'], 0.9)


class UnDerrumbe(unittest.TestCase):
    def test_no_rompe_la_clasificacion(self):
        # El entrenamiento usa la cuenta rapida, que se queda sin decimales con
        # un dato muy extremo. Clasificar no puede fallar justo ese dia.
        df = velas(400, CORTE)
        modelo = callado(RegimeHMM(n_states=7, tol=rm.TOLERANCIA).fit, df)
        roto = df.copy()
        roto.iloc[-1] = [10, 10, 1, 1, 1e9]
        r = modelo.current_regime(roto)
        self.assertTrue(np.isfinite(r['confidence']))

    def test_y_si_la_cuenta_rapida_falla_entrena_con_la_otra(self):
        import hmm_engine
        original, usadas = hmm_engine._ajustar, []

        def ajustar(X, c, n, t, implementation):
            usadas.append(implementation)
            if implementation == 'scaling':
                raise RuntimeError('underflow')
            return original(X, c, n, t, implementation)

        with mock.patch.object(hmm_engine, '_ajustar', side_effect=ajustar):
            callado(RegimeHMM(n_states=3).fit, velas(120, CORTE))
        self.assertEqual(usadas, ['scaling', 'log'])


class RespuestaFalsa:
    def __init__(self, cuerpo, status_code=200):
        self.cuerpo = cuerpo
        self.status_code = status_code

    def raise_for_status(self):
        pass

    def json(self):
        return self.cuerpo


class LasVelasQueSePiden(unittest.TestCase):
    def test_kucoin_se_pide_por_fechas(self):
        # Con pageSize, que KuCoin ignora, llegaban siempre 100.
        with mock.patch.object(data_fetcher.requests, 'get',
                               return_value=RespuestaFalsa({'code': '200000', 'data': []})) as get:
            data_fetcher.CryptoFetcher('BTC/USDT')._fetch_kucoin('1d', 1250)
        url = get.call_args[0][0]
        self.assertNotIn('pageSize', url)
        ini = int(url.split('startAt=')[1].split('&')[0])
        fin = int(url.split('endAt=')[1])
        self.assertEqual(fin - ini, 1250 * DIA)

    def test_okx_pagina_hacia_atras_sin_repetir_ni_saltear(self):
        historia = [[str(i * 1000), '1', '1', '1', '1', '1'] for i in range(2000)][::-1]

        def get(url, timeout):
            q = dict(x.split('=') for x in url.split('?')[1].split('&'))
            filas = [r for r in historia if 'after' not in q or int(r[0]) < int(q['after'])]
            return RespuestaFalsa({'code': '0', 'data': filas[:min(int(q['limit']), 300)]})

        with mock.patch.object(data_fetcher.requests.Session, 'get', side_effect=get) as g:
            r = data_fetcher.CryptoFetcher('BTC/USDT')._fetch_okx('1d', 1250)
        self.assertEqual([x[0] for x in r], [i * 1000 for i in range(750, 2000)])
        self.assertEqual(g.call_count, 5)

    def test_okx_termina_si_no_hay_mas_historia(self):
        pagina = [[str(i), '1', '1', '1', '1', '1'] for i in range(80)][::-1]
        with mock.patch.object(data_fetcher.requests.Session, 'get',
                               return_value=RespuestaFalsa({'code': '0', 'data': pagina})) as g:
            r = data_fetcher.CryptoFetcher('NUEVA/USDT')._fetch_okx('1d', 1250)
        self.assertEqual((len(r), g.call_count), (80, 1))

    def test_si_okx_pide_calma_se_espera_y_se_insiste(self):
        ok = RespuestaFalsa({'code': '0', 'data': [['1', '1', '1', '1', '1', '1']]})
        frenos = [RespuestaFalsa({}, 429), RespuestaFalsa({'code': '50011'}), ok]
        with mock.patch.object(data_fetcher.requests.Session, 'get', side_effect=frenos), \
                mock.patch.object(data_fetcher.time, 'sleep') as dormir:
            r = data_fetcher.CryptoFetcher('BTC/USDT')._fetch_okx('1d', 100)
        self.assertEqual((len(r), dormir.call_count), (1, 2))

    def test_pero_no_insiste_para_siempre_ni_ante_otro_error(self):
        for cuerpo, veces in (({'code': '50011'}, 4), ({'code': '51001', 'msg': 'no existe'}, 1)):
            with mock.patch.object(data_fetcher.requests.Session, 'get',
                                   return_value=RespuestaFalsa(cuerpo)) as g, \
                    mock.patch.object(data_fetcher.time, 'sleep'):
                with self.assertRaises(Exception):
                    data_fetcher.CryptoFetcher('X/USDT')._fetch_okx('1d', 100)
            self.assertEqual(g.call_count, veces)

    def test_okx_va_primero_y_kucoin_queda_de_respaldo(self):
        fila = [[i, 1, 1, 1, 1, 1] for i in range(80)]
        f = data_fetcher.CryptoFetcher('BTC/USDT')
        with mock.patch.object(f, '_fetch_okx', return_value=fila), \
                mock.patch.object(f, '_fetch_kucoin') as kucoin:
            self.assertEqual(callado(f._fetch_raw, '1d', 100), fila)
        kucoin.assert_not_called()
        with mock.patch.object(f, '_fetch_okx', side_effect=Exception('caido')), \
                mock.patch.object(f, '_fetch_kucoin', return_value=fila):
            self.assertEqual(callado(f._fetch_raw, '1d', 100), fila)

    def test_cualquier_par_usdt_va_al_exchange(self):
        for s in ('BTC/USDT', 'LTC/USDT', 'SUI/USDT', '1INCH/USDT'):
            self.assertIsInstance(data_fetcher.get_fetcher(s), data_fetcher.CryptoFetcher, s)

    def test_un_simbolo_raro_no_llega_a_la_url_del_exchange(self):
        for s in ('AAPL', 'EUR/USD', 'BTC&x=1/USDT', 'BTC/USDT&limit=1', 'a/USDT', 'BTC/USDT\n'):
            self.assertIsInstance(data_fetcher.get_fetcher(s), data_fetcher.YahooFetcher, repr(s))

    def test_las_duraciones_coinciden_en_los_dos_modulos(self):
        self.assertEqual(data_fetcher._SEGUNDOS, rm.SEGUNDOS)


class ElEndpoint(unittest.TestCase):
    """El cableado: que la ruta de verdad use regime_model."""

    def setUp(self):
        rm._modelos.clear()
        rm._lecturas.clear()
        api_server._regime_limiter._buckets.clear()

    def pedir(self, df, tf='1d'):
        pedido = types.SimpleNamespace(headers={}, client=types.SimpleNamespace(host='1.1.1.1'))
        with mock.patch.object(api_server, 'fetch_all_timeframes_universal',
                               return_value={} if df is None else {tf: df}) as f:
            self.fetch = f
            req = api_server.RegimeRequest(symbol='X/USDT', timeframe=tf)
            return callado(asyncio.run, api_server.detect_regime(req, pedido, None))

    def test_contesta_con_el_modelo_fijo_y_pide_las_velas_que_hacen_falta(self):
        import time
        df = velas(1250, int(time.time()) // DIA * DIA)
        r = self.pedir(df)
        self.assertEqual(self.fetch.call_args[0], ('X/USDT', ['1d'], rm.VELAS_A_PEDIR))
        esperado = callado(rm.regimen_actual, 'X/USDT', '1d', df)
        self.assertEqual((r.regime, r.stability), (esperado['regime'], esperado['stability']))
        self.assertIn(('X/USDT', '1d'), rm._modelos)
        self.assertEqual(set(r.features), {'log_return', 'volatility', 'rsi', 'macd_hist'})

    def test_hasta_que_cierre_la_proxima_vela_no_vuelve_al_exchange(self):
        import time
        hoy = int(time.time()) // DIA * DIA
        primera = self.pedir(velas(1250, hoy))
        self.assertEqual(self.pedir(None), primera)
        self.fetch.assert_not_called()
        # Vale hasta el cierre de la vela en curso, y ni un segundo mas.
        self.assertIsNotNone(rm.lectura_guardada('X/USDT', '1d', hoy + DIA - 1))
        self.assertIsNone(rm.lectura_guardada('X/USDT', '1d', hoy + DIA))

    def test_si_el_exchange_no_contesta_sirve_la_vela_anterior_y_no_mas(self):
        import time
        hoy = int(time.time()) // DIA * DIA
        primera = self.pedir(velas(1250, hoy))
        info = rm._lecturas[('X/USDT', '1d')][1]
        rm._lecturas[('X/USDT', '1d')] = (hoy, info)          # vencio hace poco
        self.assertEqual(self.pedir(None), primera)
        self.fetch.assert_called_once()                       # pero lo intento
        rm._lecturas[('X/USDT', '1d')] = (hoy - DIA, info)    # vencio hace mucho
        with self.assertRaises(HTTPException):
            self.pedir(None)

    def test_sin_datos_es_400_y_no_500(self):
        import time
        for df in (None, velas(40, int(time.time()) // DIA * DIA)):
            with self.assertRaises(HTTPException) as e:
                self.pedir(df)
            self.assertEqual(e.exception.status_code, 400)

    def test_temporalidad_desconocida_es_400_y_no_pide_nada(self):
        with self.assertRaises(HTTPException) as e:
            self.pedir(None, tf='3m')
        self.assertEqual(e.exception.status_code, 400)
        self.fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
