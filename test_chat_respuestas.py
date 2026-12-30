# -*- coding: utf-8 -*-
"""
Tests del chat: que quien pregunta reciba una respuesta, y entera.

El 29/12/2026 el chat devolvia 500 en las 6 preguntas sugeridas del plan gratis.
El servidor estaba sano y la llave tambien: el modelo razona antes de contestar,
ese razonamiento sale del mismo cupo, y con 180 tokens no quedaba nada para el
texto. Ningun test lo veia porque ninguno miraba QUE se le pide al modelo.

Corre con: python -m unittest test_chat_respuestas
"""

import asyncio
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, '.')

if 'stripe' not in sys.modules:
    _m = types.ModuleType('stripe')
    _m.__getattr__ = lambda k: types.SimpleNamespace()
    sys.modules['stripe'] = _m

import api_server as api  # noqa: E402
import httpx  # noqa: E402


class Respuesta:
    def __init__(self, texto='', fin='stop', codigo=200):
        self.status_code, self.text = codigo, 'org_secreta'
        self._json = {'choices': [{'message': {'content': texto}, 'finish_reason': fin}]}

    def json(self):
        return self._json


def preguntar(*respuestas):
    """Corre pedir_a_groq con esas respuestas; devuelve (texto, cuerpos enviados)."""
    enviados, cola = [], list(respuestas)

    class Cliente:
        def __init__(self, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

        async def post(self, url, headers=None, json=None):
            enviados.append(json)
            r = cola.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

    with mock.patch.object(api.httpx, 'AsyncClient', Cliente), mock.patch('builtins.print'):
        return asyncio.run(api.pedir_a_groq([], 900)), enviados


class CupoPorPlan(unittest.TestCase):
    def test_a_todos_les_alcanza_para_pensar_y_contestar(self):
        for plan, (palabras, tokens) in api.LARGO_CHAT.items():
            # ~2 tokens por palabra en espanol; el resto queda para razonar.
            self.assertGreaterEqual(tokens, palabras * 2 + 400, plan)

    def test_pro_no_recibe_lo_mismo_que_el_plan_gratis(self):
        self.assertGreater(api.largo_chat('pro')[0], api.largo_chat('starter')[0])
        self.assertNotIn('mejore su plan', api.build_system_prompt([], 'es', 'pro'))

    def test_un_plan_desconocido_cae_en_el_gratis(self):
        self.assertEqual(api.largo_chat('inventado'), api.LARGO_CHAT['starter'])


class PedirAGroq(unittest.TestCase):
    def test_pide_poco_razonamiento(self):
        texto, enviados = preguntar(Respuesta('Hola.'))
        self.assertEqual((texto, len(enviados)), ('Hola.', 1))
        self.assertEqual(enviados[0]['reasoning_effort'], 'low')
        self.assertEqual(enviados[0]['max_completion_tokens'], 900)

    def test_a_un_modelo_que_no_razona_no_le_manda_esos_campos(self):
        with mock.patch.object(api, 'MODEL', 'otro/modelo'):
            _, enviados = preguntar(Respuesta('Hola.'))
        self.assertNotIn('reasoning_effort', enviados[0])

    def test_si_el_principal_no_contesta_prueba_el_de_respaldo(self):
        for falla in (Respuesta(''), Respuesta(codigo=429), httpx.ReadTimeout('x')):
            texto, enviados = preguntar(falla, Respuesta('Aca estoy.'))
            self.assertEqual(texto, 'Aca estoy.')
            self.assertEqual(enviados[1]['model'], api.MODEL_RESPALDO)

    def test_si_fallan_los_dos_devuelve_none(self):
        self.assertIsNone(preguntar(Respuesta(codigo=429), Respuesta(''))[0])

    def test_una_respuesta_cortada_termina_en_una_frase_entera(self):
        texto, _ = preguntar(Respuesta('BTC cotiza a $48,207.39 hoy. Esta lateral. Los analistas sue', 'length'))
        self.assertEqual(texto, 'BTC cotiza a $48,207.39 hoy. Esta lateral.')

    def test_una_respuesta_completa_no_se_toca(self):
        self.assertEqual(preguntar(Respuesta('Va lateral\n- sin punto final'))[0], 'Va lateral\n- sin punto final')


class ElErrorNoFiltraDatos(unittest.TestCase):
    def test_el_cliente_no_ve_el_texto_de_groq(self):
        async def nada(*a): return None
        pedido = api.ChatRequest(message='hola')
        with mock.patch.object(api, 'pedir_a_groq', nada), mock.patch.object(api, 'GROQ_API_KEY', 'x'), \
                mock.patch.object(api, '_allow_chat_request', lambda ip: True), \
                mock.patch.object(api, 'ip_del_cliente', lambda r: '1.1.1.1'):
            with self.assertRaises(api.HTTPException) as c:
                asyncio.run(api.chat(pedido, None))
        self.assertEqual(c.exception.status_code, 503)
        self.assertNotIn('org_', str(c.exception.detail))


if __name__ == '__main__':
    unittest.main()
