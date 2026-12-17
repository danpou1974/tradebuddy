# -*- coding: utf-8 -*-
"""
Tests de textos_alerta.py.

El aviso de alerta estaba en espanol fijo: un usuario con la app en ingles,
japones o arabe recibia en su telefono una notificacion que decia "superó" y
"Precio actual".

Corre con: python -m unittest test_textos_alerta
"""

import unittest

from textos_alerta import IDIOMAS, texto_de_alerta, _idioma, _monto


class LosOnceIdiomas(unittest.TestCase):

    def test_hay_texto_para_los_11(self):
        for lang in IDIOMAS:
            titulo, cuerpo = texto_de_alerta(lang, "BTC/USDT", "above", 100000, 101000)
            self.assertTrue(titulo.strip(), lang)
            self.assertTrue(cuerpo.strip(), lang)

    def test_cada_idioma_dice_algo_distinto(self):
        # Si dos idiomas dieran el mismo texto, alguno quedo sin traducir.
        cuerpos = {}
        for lang in IDIOMAS:
            _, cuerpo = texto_de_alerta(lang, "BTC", "above", 100, 110)
            cuerpos.setdefault(cuerpo, []).append(lang)
        repetidos = {c: l for c, l in cuerpos.items() if len(l) > 1}
        self.assertEqual(repetidos, {}, "estos idiomas comparten texto: %s" % repetidos)

    def test_el_espanol_sigue_diciendo_lo_que_decia(self):
        _, cuerpo = texto_de_alerta("es", "BTC/USDT", "above", 100000, 101000)
        self.assertIn("superó", cuerpo)
        self.assertIn("Precio actual", cuerpo)

    def test_el_ingles_ya_no_dice_espanol(self):
        # El bug exacto.
        titulo, cuerpo = texto_de_alerta("en", "BTC/USDT", "above", 100000, 101000)
        for palabra in ("superó", "cayó", "Precio actual", "Alerta"):
            self.assertNotIn(palabra, cuerpo)
            self.assertNotIn(palabra, titulo)
        self.assertIn("rose above", cuerpo)
        self.assertIn("Current price", cuerpo)

    def test_ningun_idioma_filtra_palabras_en_espanol(self):
        # "Alerta" se escribe igual en portugues, asi que no cuenta ahi: es el
        # mismo tipo de falso positivo que tenia el chequeo de traducciones.
        for lang in IDIOMAS:
            if lang == "es":
                continue
            titulo, cuerpo = texto_de_alerta(lang, "BTC", "below", 100, 90)
            palabras = ["superó", "cayó por debajo", "Precio actual"]
            if lang != "pt":
                palabras.append("Alerta")
            for palabra in palabras:
                self.assertNotIn(palabra, cuerpo, lang)
                self.assertNotIn(palabra, titulo, lang)


class ElCodigoDeIdioma(unittest.TestCase):

    def test_acepta_la_variante_regional(self):
        self.assertEqual(_idioma("es-AR"), "es")
        self.assertEqual(_idioma("pt-BR"), "pt")
        self.assertEqual(_idioma("zh-Hans"), "zh")
        self.assertEqual(_idioma("fr_CA"), "fr")   # Quebec

    def test_lo_que_no_conoce_cae_en_ingles(self):
        for raro in ("xx", "", "klingon", None, 42, [], {}):
            self.assertEqual(_idioma(raro), "en", repr(raro))

    def test_no_distingue_mayusculas(self):
        self.assertEqual(_idioma("ES"), "es")
        self.assertEqual(_idioma("Pt-br"), "pt")


class LaDireccionDeLaAlerta(unittest.TestCase):

    def test_above_y_below_dicen_cosas_distintas(self):
        _, arriba = texto_de_alerta("en", "BTC", "above", 100, 110)
        _, abajo = texto_de_alerta("en", "BTC", "below", 100, 90)
        self.assertNotEqual(arriba, abajo)
        self.assertIn("rose", arriba)
        self.assertIn("fell", abajo)

    def test_la_flecha_acompana_la_direccion(self):
        arriba, _ = texto_de_alerta("en", "BTC", "above", 100, 110)
        abajo, _ = texto_de_alerta("en", "BTC", "below", 100, 90)
        self.assertIn("\U0001f4c8", arriba)
        self.assertIn("\U0001f4c9", abajo)

    def test_una_condicion_desconocida_se_trata_como_above(self):
        # Igual que el comparador del servidor, que usa 'above' por defecto.
        _, raro = texto_de_alerta("en", "BTC", "lo-que-sea", 100, 110)
        _, arriba = texto_de_alerta("en", "BTC", "above", 100, 110)
        self.assertEqual(raro, arriba)


class NumerosQueNoSirven(unittest.TestCase):
    """targetPrice llega como float y Pydantic acepta NaN e infinito."""

    def test_no_muestra_nan_ni_inf(self):
        for malo in (float("nan"), float("inf"), float("-inf")):
            titulo, cuerpo = texto_de_alerta("en", "BTC", "above", malo, 100)
            for basura in ("nan", "inf", "NaN", "Infinity"):
                self.assertNotIn(basura, cuerpo)
            self.assertTrue(cuerpo.strip())

    def test_sin_precio_actual_avisa_igual(self):
        _, cuerpo = texto_de_alerta("en", "BTC", "above", 100, None)
        self.assertIn("BTC", cuerpo)
        self.assertIn("100", cuerpo)

    def test_un_precio_que_no_es_numero_no_rompe(self):
        for malo in (None, "", "abc", [], {}, True):
            titulo, cuerpo = texto_de_alerta("en", "BTC", "above", malo, 100)
            self.assertTrue(cuerpo.strip(), repr(malo))

    def test_formatea_montos_grandes_y_chicos(self):
        _, grande = texto_de_alerta("en", "BTC", "above", 123456.789, 130000)
        _, chico = texto_de_alerta("en", "PEPE", "above", 0.00000123, 0.000002)
        self.assertTrue(grande.strip())
        self.assertTrue(chico.strip())
        self.assertNotIn("e-", chico)   # nada de notacion cientifica al usuario


class BordesQueEncontroLaMutacion(unittest.TestCase):
    """Los limites exactos del formateo de montos. Cada uno existe porque se
    corrio el borde a proposito y ningun test se dio cuenta."""

    def test_el_limite_de_los_mil(self):
        # Cambiar `>= 1000` por `> 1000` dejaba 1000 en la rama de abajo.
        self.assertEqual(_monto(1000), "1,000")
        self.assertEqual(_monto(999.5), "999.5")

    def test_el_limite_del_uno(self):
        # Cambiar `>= 1` por `> 1` mandaba el 1 a la rama de las monedas chicas.
        self.assertEqual(_monto(1), "1")
        self.assertEqual(_monto(0.9999), "0.9999")

    def test_el_cero(self):
        # Cambiar `> 0` por `>= 0` mandaba el 0 a formatearse con 10 decimales.
        self.assertEqual(_monto(0), "0")
        self.assertEqual(_monto(0.0), "0")

    def test_un_monto_que_no_sirve_devuelve_None_y_no_cadena_vacia(self):
        # Quien llama compara con `is None`. Si _monto devolviera cadena vacia,
        # esa comparacion daria False y el aviso saldria con un "$" sin numero.
        for malo in (float("nan"), float("inf"), float("-inf"), None, "abc", [], {}):
            self.assertIsNone(_monto(malo), repr(malo))

    def test_el_aviso_nunca_muestra_un_signo_de_peso_sin_numero(self):
        # La consecuencia de lo de arriba, vista desde afuera.
        for malo in (float("nan"), float("inf"), None, "abc", []):
            _titulo, cuerpo = texto_de_alerta("en", "BTC", "above", malo, malo)
            self.assertNotIn("$.", cuerpo)
            self.assertNotIn("$ ", cuerpo)
            self.assertFalse(cuerpo.rstrip().endswith("$"), cuerpo)

    def test_los_negativos_tambien_se_formatean(self):
        self.assertEqual(_monto(-1500), "-1,500")
        self.assertEqual(_monto(-0.5), "-0.5")


class NuncaLanza(unittest.TestCase):

    def test_con_cualquier_combinacion(self):
        simbolos = ["BTC/USDT", "", None, 42, [], {}, "x" * 200]
        condiciones = ["above", "below", "", None, 7]
        precios = [100, 0, -5, None, "abc", float("nan"), float("inf")]
        for lang in list(IDIOMAS) + ["xx", None, 42]:
            for s in simbolos:
                for c in condiciones:
                    for p in precios:
                        titulo, cuerpo = texto_de_alerta(lang, s, c, p, p)
                        self.assertIsInstance(titulo, str)
                        self.assertIsInstance(cuerpo, str)
                        self.assertTrue(titulo.strip())
                        self.assertTrue(cuerpo.strip())


if __name__ == "__main__":
    unittest.main()
