# -*- coding: utf-8 -*-
"""
Tests del rate limit de punta a punta: que el limite sea POR CLIENTE.

Que `ip_confiable` elija bien ya lo prueba test_regime_auth.py. Lo que falta
probar es el CABLEADO, que es donde estuvo el bug en los otros dos casos de esta
semana: que _limit_write y el limite del chat de verdad usen esa IP y no la
directa.

POR QUE IMPORTA

Detras del proxy de Render, la IP que el servidor ve directamente es la del
proxy: la misma para todos. Si el limite se llavea con esa, deja de ser un
limite y pasa a ser un BOTON DE APAGADO: una sola persona —o un escaner— agota
la cuota y todos los demas reciben 429 sin haber hecho nada.

El sintoma de ese bug es cruel: la app le "anda mal" a todo el mundo a la vez,
sin un solo error en los logs, porque 429 es la respuesta correcta a lo que el
servidor cree que esta pasando.

Al reves tambien tiene que andar: alguien que se invente un X-Forwarded-For
distinto en cada pedido no puede evadir el limite.

Corre con: python -m unittest test_limite_por_cliente
"""

import sys
import types
import unittest

sys.path.insert(0, '.')

if 'stripe' not in sys.modules:
    _m = types.ModuleType('stripe')
    _m.__getattr__ = lambda k: types.SimpleNamespace()
    sys.modules['stripe'] = _m

import api_server  # noqa: E402
from fastapi import HTTPException  # noqa: E402


def pedido(reenviado=None, directa='10.0.0.1', cloudflare=None):
    """Un request como el que llega detras del proxy de Render.

    `directa` es la IP del proxy, igual para todos: es justo la que NO hay que
    usar como clave.
    """
    return types.SimpleNamespace(
        headers={k: v for k, v in (('x-forwarded-for', reenviado),
                                   ('cf-connecting-ip', cloudflare)) if v},
        client=types.SimpleNamespace(host=directa),
        url=types.SimpleNamespace(path='/api/alerts/sync'),
    )


class ElLimiteEsPorCliente(unittest.TestCase):
    def setUp(self):
        # Contadores limpios: si no, lo que corrio antes cuenta.
        api_server._write_limiter._buckets.clear()
        api_server._chat_rate_limits.clear()

    def test_dos_clientes_detras_del_MISMO_proxy_no_comparten_cuota(self):
        # EL TEST QUE IMPORTA. Las dos personas llegan con la misma IP directa
        # —la del proxy de Render— y solo se distinguen por X-Forwarded-For.
        ana = pedido('203.0.113.9')
        beto = pedido('198.51.100.7')

        # Ana agota su cuota.
        for _ in range(5):
            api_server._limit_write(ana, 'prueba', 5)
        with self.assertRaises(HTTPException):
            api_server._limit_write(ana, 'prueba', 5)

        # Beto no tiene por que pagar por eso.
        try:
            api_server._limit_write(beto, 'prueba', 5)
        except HTTPException:
            self.fail('el limite es un balde compartido: Beto recibe 429 por lo '
                      'que hizo Ana, y asi la app le anda mal a todo el mundo')

    def test_ni_siquiera_si_el_ultimo_salto_es_el_mismo_borde_de_cloudflare(self):
        # Como llega de verdad en Render: el ultimo elemento es un proxy.
        ana = pedido('203.0.113.9, 172.68.0.1', cloudflare='203.0.113.9')
        beto = pedido('198.51.100.7, 172.68.0.1', cloudflare='198.51.100.7')
        for _ in range(5):
            api_server._limit_write(ana, 'prueba', 5)
        with self.assertRaises(HTTPException):
            api_server._limit_write(ana, 'prueba', 5)
        api_server._limit_write(beto, 'prueba', 5)   # no debe lanzar

    def test_el_limite_de_una_ruta_no_afecta_a_otra(self):
        # La clave lleva el nombre de la ruta: agotar la cuota de sincronizar
        # alertas no puede dejar sin crear una alerta nueva.
        ana = pedido('203.0.113.9')
        for _ in range(3):
            api_server._limit_write(ana, 'ruta_a', 3)
        with self.assertRaises(HTTPException):
            api_server._limit_write(ana, 'ruta_a', 3)

        api_server._limit_write(ana, 'ruta_b', 3)   # no debe lanzar

    def test_inventarse_una_ip_por_pedido_NO_evade_el_limite(self):
        # El otro lado del mismo problema. El cliente puede escribir lo que
        # quiera en X-Forwarded-For, pero el proxy AGREGA al final la IP que de
        # verdad vio, y es la ultima la que se usa.
        for i in range(5):
            falsa = '%d.%d.%d.%d, 203.0.113.9' % (i, i, i, i)
            api_server._limit_write(pedido(falsa), 'prueba', 5)

        with self.assertRaises(HTTPException):
            api_server._limit_write(pedido('99.99.99.99, 203.0.113.9'), 'prueba', 5)

    def test_sin_encabezado_cae_en_la_ip_directa_y_sigue_limitando(self):
        # En local no hay proxy: el limite tiene que seguir funcionando.
        for _ in range(3):
            api_server._limit_write(pedido(None, '127.0.0.1'), 'prueba', 3)
        with self.assertRaises(HTTPException):
            api_server._limit_write(pedido(None, '127.0.0.1'), 'prueba', 3)

    def test_el_limite_del_chat_tambien_es_por_cliente(self):
        # El chat tiene su propio contador, aparte del de escrituras, y le
        # cuesta plata a Groq: conviene que no sea un balde compartido tampoco.
        ana = api_server.ip_del_cliente(pedido('203.0.113.9'))
        beto = api_server.ip_del_cliente(pedido('198.51.100.7'))

        for _ in range(api_server._CHAT_RATE_LIMIT_PER_MIN):
            self.assertTrue(api_server._allow_chat_request(ana))
        self.assertFalse(api_server._allow_chat_request(ana))

        self.assertTrue(api_server._allow_chat_request(beto),
                        'el limite del chat es un balde compartido')
