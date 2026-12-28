"""
Tests de regime_auth.py

Corren con la librería estándar, sin instalar nada:
    python -m unittest test_regime_auth -v

El caso más importante es el primero: el endpoint NO se puede cerrar hoy,
porque la app que Apple está revisando llama sin header y Buddy Vision se
caería al fallback local en silencio durante la revisión.
"""

import unittest

from regime_auth import (
    LIMIT_ANONYMOUS,
    LIMIT_KEYED,
    Decision,
    RateLimiter,
    authorize,
    generate_key,
    ip_confiable,
    is_valid_key,
    key_fingerprint,
    load_keys,
    require_key,
)

LLAVE = "tbk_llave_de_prueba_123"
OTRA = "tbk_otra_llave_456"


def _auth(api_key=None, ip="1.2.3.4", keys=None, must=False, limiter=None, now=None):
    return authorize(
        api_key,
        ip,
        keys if keys is not None else {LLAVE},
        must,
        limiter or RateLimiter(),
        now=now,
    )


class ModoAbierto(unittest.TestCase):
    """Por defecto el endpoint sigue abierto: la app en revisión no manda llave."""

    def test_sin_llave_pasa_cuando_no_es_obligatoria(self):
        d = _auth(api_key=None, must=False)
        self.assertTrue(d.allowed)
        self.assertFalse(d.keyed)
        self.assertEqual(d.limit, LIMIT_ANONYMOUS)
        self.assertEqual(d.bucket, "ip:1.2.3.4")

    def test_una_llave_invalida_se_rechaza_igual_con_el_endpoint_abierto(self):
        # Mandar una llave equivocada es un error del cliente, no un anónimo.
        d = _auth(api_key="tbk_cualquier_cosa", must=False)
        self.assertFalse(d.allowed)
        self.assertEqual(d.status, 403)

    def test_llave_valida_obtiene_su_propia_cuota_mas_alta(self):
        d = _auth(api_key=LLAVE, must=False)
        self.assertTrue(d.allowed)
        self.assertTrue(d.keyed)
        self.assertEqual(d.limit, LIMIT_KEYED)
        self.assertTrue(d.bucket.startswith("key:"))


class ModoCerrado(unittest.TestCase):
    """Lo que pasa el día que se ponga REGIME_REQUIRE_KEY=true en Render."""

    def test_sin_llave_devuelve_401(self):
        d = _auth(api_key=None, must=True)
        self.assertFalse(d.allowed)
        self.assertEqual(d.status, 401)
        self.assertIn("required", d.detail)

    def test_con_llave_valida_pasa(self):
        d = _auth(api_key=LLAVE, must=True)
        self.assertTrue(d.allowed)
        self.assertTrue(d.keyed)

    def test_con_llave_invalida_devuelve_403_no_401(self):
        d = _auth(api_key="tbk_mal", must=True)
        self.assertEqual(d.status, 403)


class Cuotas(unittest.TestCase):
    def test_un_anonimo_se_corta_en_el_limite_anonimo(self):
        lim = RateLimiter()
        for i in range(LIMIT_ANONYMOUS):
            self.assertTrue(_auth(limiter=lim, now=1000.0).allowed, f"pedido {i}")
        d = _auth(limiter=lim, now=1000.0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.status, 429)

    def test_el_cliente_con_llave_sigue_pasando_cuando_su_ip_ya_se_agoto(self):
        # Este es el punto de darle bucket propio: el bot no tiene que pelear
        # con los usuarios de la app que compartan NAT.
        lim = RateLimiter()
        for _ in range(LIMIT_ANONYMOUS):
            _auth(limiter=lim, now=1000.0)
        self.assertFalse(_auth(limiter=lim, now=1000.0).allowed)
        self.assertTrue(_auth(api_key=LLAVE, limiter=lim, now=1000.0).allowed)

    def test_dos_llaves_distintas_no_comparten_cuota(self):
        lim = RateLimiter()
        keys = {LLAVE, OTRA}
        for _ in range(LIMIT_KEYED):
            _auth(api_key=LLAVE, keys=keys, limiter=lim, now=1000.0)
        self.assertFalse(_auth(api_key=LLAVE, keys=keys, limiter=lim, now=1000.0).allowed)
        self.assertTrue(_auth(api_key=OTRA, keys=keys, limiter=lim, now=1000.0).allowed)

    def test_dos_ip_distintas_no_comparten_cuota(self):
        lim = RateLimiter()
        for _ in range(LIMIT_ANONYMOUS):
            _auth(ip="1.1.1.1", limiter=lim, now=1000.0)
        self.assertFalse(_auth(ip="1.1.1.1", limiter=lim, now=1000.0).allowed)
        self.assertTrue(_auth(ip="2.2.2.2", limiter=lim, now=1000.0).allowed)

    def test_la_ventana_se_libera_al_pasar_el_minuto(self):
        lim = RateLimiter()
        for _ in range(LIMIT_ANONYMOUS):
            _auth(limiter=lim, now=1000.0)
        self.assertFalse(_auth(limiter=lim, now=1000.0).allowed)
        self.assertTrue(_auth(limiter=lim, now=1061.0).allowed)

    def test_usage_cuenta_lo_consumido_en_la_ventana(self):
        lim = RateLimiter()
        for _ in range(3):
            lim.allow("ip:9.9.9.9", 10, now=500.0)
        self.assertEqual(lim.usage("ip:9.9.9.9", now=500.0), 3)
        self.assertEqual(lim.usage("ip:9.9.9.9", now=600.0), 0)


class Llaves(unittest.TestCase):
    def test_is_valid_key_rechaza_vacios_y_conjunto_vacio(self):
        self.assertFalse(is_valid_key(None, {LLAVE}))
        self.assertFalse(is_valid_key("", {LLAVE}))
        self.assertFalse(is_valid_key(LLAVE, set()))

    def test_is_valid_key_no_acepta_prefijos_ni_sufijos(self):
        self.assertFalse(is_valid_key(LLAVE[:-1], {LLAVE}))
        self.assertFalse(is_valid_key(LLAVE + "x", {LLAVE}))
        self.assertTrue(is_valid_key(LLAVE, {LLAVE}))

    def test_la_huella_no_revela_la_llave_y_es_estable(self):
        h = key_fingerprint(LLAVE)
        self.assertEqual(h, key_fingerprint(LLAVE))
        self.assertNotIn(LLAVE, h)
        self.assertNotEqual(h, key_fingerprint(OTRA))
        self.assertEqual(len(h), 16)

    def test_generate_key_da_llaves_distintas_y_con_prefijo(self):
        a, b = generate_key(), generate_key()
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith("tbk_"))
        self.assertGreater(len(a), 20)


class Entorno(unittest.TestCase):
    def test_load_keys_parsea_lista_separada_por_coma(self):
        self.assertEqual(load_keys("a, b ,c"), {"a", "b", "c"})

    def test_load_keys_ignora_vacios_y_espacios(self):
        self.assertEqual(load_keys(" , , "), set())
        self.assertEqual(load_keys(""), set())

    def test_require_key_es_false_por_defecto(self):
        # Clave: el default NO puede cerrar el endpoint, o se rompe la app que
        # Apple está revisando.
        self.assertFalse(require_key(""))
        self.assertFalse(require_key("false"))
        self.assertFalse(require_key("0"))
        self.assertFalse(require_key("cualquier cosa"))

    def test_require_key_acepta_las_formas_afirmativas(self):
        for v in ("true", "TRUE", "1", "yes", "si", " True "):
            self.assertTrue(require_key(v), v)


class ElBordeDeLaVentana(unittest.TestCase):
    """Que pasa JUSTO al cumplirse la ventana.

    La mutacion cambio `now - t < window_sec` por `<=` en allow() y en usage() y
    ningun test se dio cuenta: nada comprobaba el borde. Es el que decide si
    alguien queda bloqueado un segundo de mas.
    """

    def test_al_cumplirse_la_ventana_el_pedido_viejo_ya_no_cuenta(self):
        lim = RateLimiter(window_sec=60)
        # Se llena el cupo en t=0.
        for i in range(3):
            self.assertTrue(lim.allow("ip", 3, now=0.0))
        self.assertFalse(lim.allow("ip", 3, now=0.0))

        # Un instante ANTES de cumplirse la ventana sigue bloqueado.
        self.assertFalse(lim.allow("ip", 3, now=59.999))
        # EXACTAMENTE al cumplirse, los viejos ya no cuentan.
        self.assertTrue(lim.allow("ip", 3, now=60.0))

    def test_usage_deja_de_contar_al_cumplirse_la_ventana(self):
        lim = RateLimiter(window_sec=60)
        lim.allow("ip", 10, now=0.0)
        self.assertEqual(lim.usage("ip", now=59.999), 1)
        self.assertEqual(lim.usage("ip", now=60.0), 0)

    def test_allow_y_usage_coinciden_en_el_borde(self):
        # Las dos funciones tienen la misma comparacion: si alguien cambia una
        # sola, el cupo que se informa deja de ser el que se aplica.
        lim = RateLimiter(window_sec=30)
        for i in range(5):
            lim.allow("ip", 10, now=0.0)
        for t in (29.999, 30.0, 30.001):
            usados = lim.usage("ip", now=t)
            permitido = lim.allow("ip", usados + 1, now=t)
            self.assertTrue(permitido, "en t=%s usage dijo %d y allow no coincide" % (t, usados))
            # Deshacer el pedido que acabamos de meter para la vuelta siguiente.
            lim._buckets["ip"] = [x for x in lim._buckets["ip"] if x != t]

    def test_cada_identidad_tiene_su_propio_cupo(self):
        lim = RateLimiter(window_sec=60)
        for i in range(3):
            self.assertTrue(lim.allow("ip-a", 3, now=0.0))
        self.assertFalse(lim.allow("ip-a", 3, now=0.0))
        # Otra IP no deberia verse afectada: este es el bug que ya se arreglo
        # cuando todos compartian cupo detras del proxy de Render.
        self.assertTrue(lim.allow("ip-b", 3, now=0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class IPDetrasDelProxy(unittest.TestCase):
    """La IP que identifica al cliente cuando hay un proxy delante.

    Es la clave de todos los rate limits. Si devuelve la misma para todos, el
    limite pasa de proteger el servicio a ser una forma de apagarlo.
    """

    def test_sin_encabezado_usa_la_ip_directa(self):
        self.assertEqual(ip_confiable(None, "203.0.113.9"), "203.0.113.9")

    def test_sin_nada_no_explota(self):
        self.assertEqual(ip_confiable(None, None), "unknown")
        self.assertEqual(ip_confiable("", ""), "unknown")

    def test_un_solo_proxy_devuelve_la_ip_que_el_proxy_vio(self):
        # Render recibe del cliente y agrega su IP. La directa es la del proxy.
        self.assertEqual(
            ip_confiable("203.0.113.9", "10.0.0.1"), "203.0.113.9"
        )

    def test_el_cliente_no_puede_inventarse_una_ip(self):
        # El cliente manda un encabezado falso; el proxy lo deja adelante y
        # agrega la IP real detras. Tomar el primero seria creerle al atacante.
        falsa_mas_real = "1.2.3.4, 203.0.113.9"
        self.assertEqual(
            ip_confiable(falsa_mas_real, "10.0.0.1"), "203.0.113.9"
        )

    def test_el_cliente_no_evade_el_limite_cambiando_la_ip_que_declara(self):
        # Lo que de verdad importa: por mas que el atacante rote el valor que
        # declara, la clave del balde no cambia, asi que el limite lo alcanza.
        claves = {
            ip_confiable("%d.%d.%d.%d, 203.0.113.9" % (i, i, i, i), "10.0.0.1")
            for i in range(1, 30)
        }
        self.assertEqual(claves, {"203.0.113.9"})

    def test_dos_clientes_distintos_no_comparten_balde(self):
        # El defecto que se arreglo: antes ambos daban la IP del proxy.
        a = ip_confiable("198.51.100.7", "10.0.0.1")
        b = ip_confiable("203.0.113.9", "10.0.0.1")
        self.assertNotEqual(a, b)

    def test_en_render_manda_la_ip_que_puso_cloudflare(self):
        # Dos personas distintas por el mismo borde de Cloudflare: el ultimo
        # elemento es el mismo proxy para las dos. Sin mirar CF-Connecting-IP
        # comparten balde, y una agota la cuota de la otra.
        proxy = "172.68.0.1"
        a = ip_confiable("198.51.100.7, " + proxy, "10.0.0.1", "198.51.100.7")
        b = ip_confiable("203.0.113.9, " + proxy, "10.0.0.1", " 203.0.113.9 ")
        self.assertEqual((a, b), ("198.51.100.7", "203.0.113.9"))

    def test_un_encabezado_de_cloudflare_vacio_no_cuenta(self):
        self.assertEqual(ip_confiable("203.0.113.9", "10.0.0.1", " "), "203.0.113.9")

    def test_tolera_espacios_y_elementos_vacios(self):
        self.assertEqual(
            ip_confiable(" 1.2.3.4 , , 203.0.113.9 , ", "10.0.0.1"),
            "203.0.113.9",
        )
