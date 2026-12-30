# -*- coding: utf-8 -*-
"""
Tests del aviso de precio con la app cerrada.

El cron consultaba solo a KuCoin y a mano solo a Binance, y los dos rechazan las
direcciones de Render: ninguna alerta salia nunca. Ademas, KuCoin contesta
`null` para "ETH" (sin el par) y eso se leia como precio 0, o sea que toda alerta
de "baja de X" se daba por cumplida.

Corre con: python -m unittest test_precios_alertas
"""

import asyncio
import sys
import unittest
from unittest import mock

sys.path.insert(0, '.')

import api_server as api  # noqa: E402
import expo_push  # noqa: E402


class Respuesta:
    def __init__(self, datos=None, codigo=200):
        self.status_code, self._d, self.text = codigo, datos, ''

    def json(self):
        return self._d


def cliente(contestar):
    class Cliente:
        def __init__(self, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url): return contestar(url)
        async def post(self, url, headers=None, json=None): return contestar(url)
    return Cliente


OKX = {'data': [{'instId': 'BTC-USDT', 'last': '48000.5'}, {'instId': 'ETH-USDT', 'last': None},
                {'instId': 'SOL-USDT', 'last': '0'}, {'instId': 'BTC-EUR', 'last': '41000'}]}
BINANCE = [{'symbol': 'BTCUSDT', 'price': '48001'}, {'symbol': 'ETHBTC', 'price': '0.03'}]


class Precios(unittest.TestCase):
    def pedir(self, contestar):
        with mock.patch.object(api.httpx, 'AsyncClient', cliente(contestar)), mock.patch('builtins.print'):
            return asyncio.run(api.precios_usdt())

    def test_lee_okx_y_descarta_lo_que_no_es_un_precio(self):
        self.assertEqual(self.pedir(lambda u: Respuesta(OKX)), {'BTC/USDT': 48000.5})

    def test_si_okx_falla_usa_binance(self):
        self.assertEqual(self.pedir(lambda u: Respuesta(BINANCE) if 'binance' in u else Respuesta(codigo=403)),
                         {'BTC/USDT': 48001.0})

    def test_si_fallan_los_dos_no_hay_precios(self):
        self.assertEqual(self.pedir(lambda u: Respuesta(codigo=451)), {})

    def test_reconoce_la_moneda_escrita_de_cualquier_forma(self):
        for s in ('eth', 'ETH', 'ETHUSDT', 'ETH/USDT', 'eth-usdt', ' ETH '):
            self.assertEqual(api.par_usdt(s), 'ETH/USDT', s)


class Avisos(unittest.TestCase):
    def setUp(self):
        self._antes = (dict(api._alerts_registry), dict(api._alert_tokens))
        api._alerts_registry.clear()
        api._alert_tokens.clear()
        api._alert_tokens['ana'] = 'ExponentPushToken[ana]'

    def tearDown(self):
        for d, v in zip((api._alerts_registry, api._alert_tokens), self._antes):
            d.clear()
            d.update(v)

    @staticmethod
    def alerta(id, simbolo='BTC/USDT', precio=40000, condicion='above'):
        return {'id': id, 'symbol': simbolo, 'targetPrice': precio, 'condition': condicion}

    def revisar(self, precios, push):
        with mock.patch.object(api, 'send_push_batch', push), mock.patch.object(api, '_get_firestore', lambda: None), \
                mock.patch('builtins.print'):
            return asyncio.run(api.check_and_send_price_alerts(precios))

    def test_un_precio_vacio_no_dispara_nada(self):
        async def push(**k): self.fail('no tenia que avisar')
        api._alerts_registry['ana'] = [self.alerta('1', 'ETH', 5, 'below')]
        self.revisar({'ETH/USDT': 0, 'BTC/USDT': 48000}, push)
        self.assertEqual(len(api._alerts_registry['ana']), 1)

    def test_avisa_aunque_la_alerta_diga_solo_eth(self):
        async def push(**k): return {'ok': True}
        api._alerts_registry['ana'] = [self.alerta('1', 'ETH', 2000, 'below')]
        self.assertEqual(self.revisar({'ETH/USDT': 1500}, push)['triggered'], 1)
        self.assertEqual(api._alerts_registry['ana'], [])

    def test_no_pierde_la_alerta_creada_mientras_se_mandaba_el_aviso(self):
        async def push(**k):
            api._alerts_registry['ana'] = [self.alerta('1'), self.alerta('nueva', precio=99999)]
            return {'ok': True}
        api._alerts_registry['ana'] = [self.alerta('1')]
        self.revisar({'BTC/USDT': 48000}, push)
        self.assertEqual([a['id'] for a in api._alerts_registry['ana']], ['nueva'])

    def test_si_el_aviso_no_sale_la_alerta_se_conserva(self):
        async def push(**k): return {'ok': False}
        api._alerts_registry['ana'] = [self.alerta('1')]
        self.revisar({'BTC/USDT': 48000}, push)
        self.assertEqual(len(api._alerts_registry['ana']), 1)


class Expo(unittest.TestCase):
    def mandar(self, datos):
        with mock.patch.object(expo_push.httpx, 'AsyncClient', cliente(lambda u: Respuesta(datos))), mock.patch('builtins.print'):
            return asyncio.run(expo_push.send_push_batch(['ExponentPushToken[x]'], 't', 'c'))

    def test_un_200_con_el_aviso_rechazado_no_cuenta_como_entregado(self):
        self.assertFalse(self.mandar({'data': [{'status': 'error', 'details': {'error': 'DeviceNotRegistered'}}]})['ok'])
        self.assertTrue(self.mandar({'data': [{'status': 'ok', 'id': '1'}]})['ok'])


class LoQueYaNoExiste(unittest.TestCase):
    def test_no_quedan_rutas_de_productos_retirados(self):
        rutas = {r.path for r in api.app.routes}
        self.assertEqual(rutas, {
            '/api/health', '/api/status', '/api/regime', '/api/push-token', '/api/errors/report', '/api/errors',
            '/api/alerts/sync', '/api/alerts/check', '/api/user/{user_id}', '/api/scan-signals',
        })


if __name__ == '__main__':
    unittest.main()
