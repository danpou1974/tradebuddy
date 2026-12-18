# -*- coding: utf-8 -*-
"""
Tests de la persistencia de los codigos de referido.

Esto vivia SOLO en memoria, con un "migrar a Firestore cuando escale" al lado.
No era cosa de escala: Render reinicia por un despliegue, por una caida o por
inactividad, y en cada reinicio se perdia todo.

Lo que se perdia, en orden de gravedad:

  1. LAS CONVERSIONES. Es el registro de cuantas ventas trajo cada creador, y la
     base para pagarle el 20% que se le prometio. Si alguien trae diez ventas y
     Render reinicia, no queda ninguna prueba de que las trajo. Una deuda con un
     tercero no puede depender de que un proceso no se reinicie.
  2. El codigo en si, que deja de funcionar de un momento a otro y el creador se
     entera por sus seguidores.

El test que mas importa es test_una_conversion_sobrevive_al_reinicio: simula el
reinicio de verdad, vaciando la memoria y volviendo a cargar.

Corre con: python -m unittest test_referidos_persisten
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

if not hasattr(api_server, 'admin_firestore') or api_server.admin_firestore is None:
    api_server.admin_firestore = types.SimpleNamespace(SERVER_TIMESTAMP='<marca>')

from test_alertas_por_usuario import FirestoreFalso  # noqa: E402


class BaseReferidos(unittest.TestCase):
    def setUp(self):
        self.db = FirestoreFalso()
        self._original = api_server._get_firestore
        api_server._get_firestore = lambda: self.db
        api_server._referral_codes.clear()

    def tearDown(self):
        api_server._get_firestore = self._original
        api_server._referral_codes.clear()

    @property
    def coleccion(self):
        return self.db.collection(api_server._REFERRALS_COLLECTION)

    def codigo(self, code='CRYPTODAN', conversiones=None):
        return {
            'code': code,
            'creator_email': 'dan@ejemplo.com',
            'creator_name': 'Dan',
            'discount_pct': 10,
            'commission_pct': 20,
            'uses': len(conversiones or []),
            'active': True,
            'conversions': conversiones or [],
        }

    def reiniciar_render(self):
        """Simula lo que pasa de verdad: el proceso muere y arranca de nuevo.
        La memoria se vacia; lo unico que queda es lo que esta en Firestore."""
        api_server._referral_codes.clear()
        api_server._referral_codes.update(api_server._load_referrals())


class LoQueSePerdiaEnCadaReinicio(BaseReferidos):
    def test_una_conversion_sobrevive_al_reinicio(self):
        # EL TEST QUE IMPORTA. Un creador trae una venta; el servidor reinicia;
        # la venta tiene que seguir registrada, porque de ahi sale su comision.
        conversion = {'user_id': 'u1', 'plan': 'pro', 'amount': 99.0,
                      'commission': 19.8, 'ts': 1700000000}
        api_server._referral_codes['CRYPTODAN'] = self.codigo(conversiones=[conversion])
        api_server._save_referral('CRYPTODAN')

        self.reiniciar_render()

        rec = api_server._referral_codes.get('CRYPTODAN')
        self.assertIsNotNone(rec, 'el codigo no sobrevivio al reinicio')
        self.assertEqual(len(rec['conversions']), 1)
        self.assertEqual(rec['conversions'][0]['commission'], 19.8)
        self.assertEqual(rec['uses'], 1)

    def test_el_codigo_sigue_valido_despues_del_reinicio(self):
        api_server._referral_codes['CRYPTODAN'] = self.codigo()
        api_server._save_referral('CRYPTODAN')
        self.reiniciar_render()
        self.assertTrue(api_server._referral_codes['CRYPTODAN']['active'])

    def test_desactivar_un_codigo_tambien_sobrevive(self):
        # Al reves: si un admin lo desactiva, no puede volver activo solo.
        api_server._referral_codes['CRYPTODAN'] = self.codigo()
        api_server._save_referral('CRYPTODAN')
        api_server._referral_codes['CRYPTODAN']['active'] = False
        api_server._save_referral('CRYPTODAN')

        self.reiniciar_render()
        self.assertFalse(api_server._referral_codes['CRYPTODAN']['active'])

    def test_varias_conversiones_se_acumulan(self):
        api_server._referral_codes['CRYPTODAN'] = self.codigo()
        for i in range(5):
            api_server._referral_codes['CRYPTODAN']['conversions'].append(
                {'user_id': f'u{i}', 'amount': 99.0, 'commission': 19.8, 'ts': i})
            api_server._referral_codes['CRYPTODAN']['uses'] += 1
            api_server._save_referral('CRYPTODAN')

        self.reiniciar_render()
        self.assertEqual(len(api_server._referral_codes['CRYPTODAN']['conversions']), 5)
        self.assertEqual(api_server._referral_codes['CRYPTODAN']['uses'], 5)


class CadaCodigoEnSuDocumento(BaseReferidos):
    def test_guardar_uno_no_toca_a_los_otros(self):
        api_server._referral_codes['UNO'] = self.codigo('UNO')
        api_server._referral_codes['DOS'] = self.codigo('DOS')
        api_server._save_referral('UNO')

        self.assertEqual(self.coleccion.escrituras, ['UNO'])
        self.assertNotIn('DOS', self.coleccion.datos)

    def test_la_marca_de_tiempo_no_vuelve_al_estado_en_memoria(self):
        # updated_at es de Firestore; si volviera al diccionario, el proximo
        # guardado la escribiria como dato y se iria ensuciando sola.
        api_server._referral_codes['UNO'] = self.codigo('UNO')
        api_server._save_referral('UNO')
        self.reiniciar_render()
        self.assertNotIn('updated_at', api_server._referral_codes['UNO'])


class CuandoAlgoFalla(BaseReferidos):
    def test_sin_firestore_no_revienta(self):
        api_server._get_firestore = lambda: None
        api_server._referral_codes['UNO'] = self.codigo('UNO')
        api_server._save_referral('UNO')      # no debe lanzar
        self.assertEqual(api_server._load_referrals(), {})

    def test_guardar_un_codigo_que_no_existe_no_rompe(self):
        api_server._save_referral('NO_EXISTE')
        self.assertEqual(self.coleccion.escrituras, [])

    def test_un_error_AL_ESCRIBIR_no_tumba_el_pedido(self):
        # Mejor perder la persistencia de una conversion que devolverle un 500 a
        # quien acaba de pagar: el pago ya se hizo y el error queda en el log.
        # Esto es lo contrario del borrado de cuenta, donde el fallo SI tiene que
        # propagarse, porque ahi callarse seria mentir sobre unos datos borrados.
        class ColeccionQueFalla:
            def document(self, _):
                raise RuntimeError('firestore caido')

        api_server._get_firestore = lambda: types.SimpleNamespace(
            collection=lambda _: ColeccionQueFalla())
        api_server._referral_codes['UNO'] = self.codigo('UNO')

        api_server._save_referral('UNO')   # no debe lanzar
        # Y el estado en memoria queda intacto, asi que el pedido en curso sigue.
        self.assertEqual(api_server._referral_codes['UNO']['code'], 'UNO')


class LosEndpointsGuardanDeVerdad(BaseReferidos):
    """
    Que los ENDPOINTS persistan, no solo que _save_referral sepa persistir.

    Mismo agujero que aparecio con las alertas: probando los tests al reves se
    vio que, quitando la llamada a _save_referral de los endpoints, los nueve
    tests de arriba seguian pasando. Todos prueban la funcion por separado y
    ninguno el cableado, que es justo donde estaba el bug: la funcion existia
    desde siempre en la cabeza de quien la escribio, lo que faltaba era
    llamarla.
    """

    def _request_falso(self):
        return types.SimpleNamespace(
            client=types.SimpleNamespace(host='127.0.0.1'),
            headers={},
            url=types.SimpleNamespace(path='/api/referral/convert'),
        )

    def _correr(self, corrutina):
        import asyncio
        bucle = asyncio.get_event_loop_policy().new_event_loop()
        try:
            return bucle.run_until_complete(corrutina)
        finally:
            bucle.close()

    def test_al_registrar_una_conversion_queda_en_firestore(self):
        api_server._referral_codes['CRYPTODAN'] = self.codigo()

        limit_original = api_server._limit_write
        api_server._limit_write = lambda *a, **k: None
        try:
            req = api_server.ReferralConvertRequest(
                code='CRYPTODAN', user_id='u1', user_email='u1@ejemplo.com',
                plan='pro', billing='annual', amount=99.0,
            )
            res = self._correr(api_server.referral_convert(req, self._request_falso()))
        finally:
            api_server._limit_write = limit_original

        self.assertTrue(res['ok'])
        # Lo que importa: la venta quedo escrita, no solo contada en memoria.
        self.assertIn('CRYPTODAN', self.coleccion.datos,
                      'el endpoint conto la conversion pero no la persistio')
        guardado = self.coleccion.datos['CRYPTODAN']
        self.assertEqual(len(guardado['conversions']), 1)
        self.assertEqual(guardado['conversions'][0]['user_id'], 'u1')
        # El 20% de 99 son 19.80, que es lo que se le debe al creador.
        self.assertEqual(guardado['conversions'][0]['commission'], 19.8)
