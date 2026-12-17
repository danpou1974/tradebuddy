# -*- coding: utf-8 -*-
"""
Tests de identidad.py.

El caso que más importa es el del medio: con el modo permisivo —el de hoy, para
no romper la app que Apple está revisando— un token válido que pide por OTRO
usuario se rechaza igual. Si eso no se cumpliera, el modo permisivo no estaría
protegiendo nada.

Corre con: python -m unittest test_identidad
"""

import unittest

from identidad import autorizar, require_user_auth

VICTIMA = "uid-de-la-victima"
ATACANTE = "uid-del-atacante"


class ModoPermisivo(unittest.TestCase):
    """El de hoy: la app en revisión no manda token y tiene que seguir andando."""

    def test_sin_token_pasa(self):
        d = autorizar(None, hubo_token=False, token_valido=False,
                      user_id_pedido=VICTIMA, exigir=False)
        self.assertTrue(d.allowed)
        self.assertFalse(d.verificado)

    def test_token_propio_pasa_y_queda_verificado(self):
        d = autorizar(VICTIMA, hubo_token=True, token_valido=True,
                      user_id_pedido=VICTIMA, exigir=False)
        self.assertTrue(d.allowed)
        self.assertTrue(d.verificado)

    def test_token_de_OTRO_se_rechaza_aunque_el_modo_sea_permisivo(self):
        # El caso central. Un cliente viejo no manda token, asi que esto solo
        # puede ser una sesion real pidiendo por otra persona.
        d = autorizar(ATACANTE, hubo_token=True, token_valido=True,
                      user_id_pedido=VICTIMA, exigir=False)
        self.assertFalse(d.allowed)
        self.assertEqual(d.status, 403)

    def test_token_invalido_se_rechaza(self):
        # Mandar un token roto no es ser un cliente viejo: es un intento fallido.
        d = autorizar(None, hubo_token=True, token_valido=False,
                      user_id_pedido=VICTIMA, exigir=False)
        self.assertFalse(d.allowed)
        self.assertEqual(d.status, 401)


class ModoEstricto(unittest.TestCase):
    """El de cuando haya una version publicada que mande el token."""

    def test_sin_token_se_rechaza(self):
        d = autorizar(None, hubo_token=False, token_valido=False,
                      user_id_pedido=VICTIMA, exigir=True)
        self.assertFalse(d.allowed)
        self.assertEqual(d.status, 401)

    def test_token_propio_pasa(self):
        d = autorizar(VICTIMA, hubo_token=True, token_valido=True,
                      user_id_pedido=VICTIMA, exigir=True)
        self.assertTrue(d.allowed)

    def test_token_de_otro_se_rechaza(self):
        d = autorizar(ATACANTE, hubo_token=True, token_valido=True,
                      user_id_pedido=VICTIMA, exigir=True)
        self.assertFalse(d.allowed)
        self.assertEqual(d.status, 403)


class CasosBorde(unittest.TestCase):

    def test_sin_user_id_se_rechaza_con_400(self):
        for vacio in (None, "", "   "):
            d = autorizar(VICTIMA, hubo_token=True, token_valido=True,
                          user_id_pedido=vacio, exigir=False)
            self.assertFalse(d.allowed, "deberia rechazar %r" % vacio)
            self.assertEqual(d.status, 400)

    def test_los_espacios_alrededor_no_cambian_la_identidad(self):
        d = autorizar(VICTIMA, hubo_token=True, token_valido=True,
                      user_id_pedido="  " + VICTIMA + "  ", exigir=False)
        self.assertTrue(d.allowed)

    def test_la_comparacion_distingue_mayusculas(self):
        # Los uid de Firebase distinguen mayusculas: tratarlos como iguales
        # abriria una via para hacerse pasar por otro.
        d = autorizar(VICTIMA.upper(), hubo_token=True, token_valido=True,
                      user_id_pedido=VICTIMA, exigir=False)
        self.assertFalse(d.allowed)

    def test_un_uid_parecido_no_alcanza(self):
        for parecido in (VICTIMA + "x", VICTIMA[:-1], "x" + VICTIMA):
            d = autorizar(parecido, hubo_token=True, token_valido=True,
                          user_id_pedido=VICTIMA, exigir=False)
            self.assertFalse(d.allowed, "deberia rechazar %r" % parecido)

    def test_el_motivo_no_se_queda_vacio(self):
        # Se registra en el servidor para poder ver que esta pasando.
        d = autorizar(ATACANTE, hubo_token=True, token_valido=True,
                      user_id_pedido=VICTIMA, exigir=False)
        self.assertIn(ATACANTE, d.motivo)


class BordesQueEncontroLaMutacion(unittest.TestCase):
    """Cada test de aca existe porque se rompio el codigo en ese punto y ningun
    test se dio cuenta. Son huecos que el analisis de mutacion dejo a la vista."""

    def test_un_token_invalido_da_401_y_no_403(self):
        # Cambiando `hubo_token and token_valido` por `or`, el codigo entraba a
        # comparar uid con uid_del_token=None y terminaba devolviendo 403 en vez
        # de 401. Los dos rechazan, por eso ningun test lo notaba, pero el codigo
        # que distingue "no te pude verificar" de "sos otro" es justamente el que
        # no conviene tener sin probar.
        d = autorizar(None, hubo_token=True, token_valido=False,
                      user_id_pedido=VICTIMA, exigir=False)
        self.assertEqual(d.status, 401)
        self.assertNotEqual(d.status, 403)

    def test_un_rechazo_nunca_queda_marcado_como_verificado(self):
        # El campo `verificado` decide si una ruta puede tratar al cliente como
        # identificado. En una rama de rechazo tiene que ser False siempre.
        casos = [
            (ATACANTE, True, True, VICTIMA, False),    # token de otro
            (None, True, False, VICTIMA, False),       # token invalido
            (None, False, False, VICTIMA, True),       # sin token, estricto
            (VICTIMA, True, True, "", False),          # sin user_id
        ]
        for uid, hubo, valido, pedido, exigir in casos:
            d = autorizar(uid, hubo, valido, pedido, exigir)
            self.assertFalse(d.allowed, repr(casos))
            self.assertFalse(d.verificado, "un rechazo quedo como verificado: %r" % (casos,))

    def test_solo_un_token_propio_y_valido_queda_verificado(self):
        d = autorizar(VICTIMA, hubo_token=True, token_valido=True,
                      user_id_pedido=VICTIMA, exigir=False)
        self.assertTrue(d.verificado)


class Entorno(unittest.TestCase):

    def test_por_defecto_NO_se_exige(self):
        # A proposito: la app que Apple revisa no manda token todavia.
        self.assertFalse(require_user_auth(""))
        self.assertFalse(require_user_auth(None if False else ""))

    def test_acepta_las_formas_afirmativas(self):
        for valor in ("true", "TRUE", "1", "yes", "on", " True "):
            self.assertTrue(require_user_auth(valor), valor)

    def test_cualquier_otra_cosa_es_no(self):
        for valor in ("false", "0", "no", "off", "quizas", ""):
            self.assertFalse(require_user_auth(valor), valor)


if __name__ == "__main__":
    unittest.main()
