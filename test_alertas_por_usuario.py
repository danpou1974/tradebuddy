# -*- coding: utf-8 -*-
"""
Tests del guardado de alertas, un documento por usuario.

Antes TODAS las alertas de TODOS los usuarios vivian en un solo documento de
Firestore. Eso hacia mal tres cosas, y las tres en silencio:

  1. EL TECHO. Firestore corta en 1 MiB por documento. Medido con una alerta
     tipica de 129 bytes, el techo esta entre 744 y 2.100 usuarios segun cuantas
     alertas tenga cada uno. Pasado eso el guardado falla, el except lo imprime
     y sigue: las alertas dejan de persistirse SIN QUE NADIE SE ENTERE, y al
     siguiente reinicio de Render se pierden todas las creadas desde entonces.
  2. LA CARRERA. Cada guardado reescribia el documento entero, asi que dos
     personas creando una alerta en el mismo instante se pisaban.
  3. EL COSTO. Reescribir las alertas de todos porque una sola persona toco la
     suya.

El test que mas importa es el del borrado: al pasar a un documento por usuario,
sacar a alguien del diccionario ya NO lo borra de Firestore. Como esto es el
borrado de cuenta —requisito legal y de la guia 5.1.1(v) de Apple— decir
"listo, se borro" sobre unos datos que siguen ahi es lo peor que puede pasar.

Corre con: python -m unittest test_alertas_por_usuario
"""

import sys
import types
import unittest

sys.path.insert(0, '.')

# stripe no esta instalado local; no se usa en nada de lo que se prueba aca.
if 'stripe' not in sys.modules:
    _m = types.ModuleType('stripe')
    _m.__getattr__ = lambda k: types.SimpleNamespace()
    sys.modules['stripe'] = _m

import api_server  # noqa: E402

# firebase_admin tampoco esta instalado local, asi que admin_firestore quedo sin
# definir al importar. Solo se usa para la marca de tiempo del servidor.
if not hasattr(api_server, 'admin_firestore') or api_server.admin_firestore is None:
    api_server.admin_firestore = types.SimpleNamespace(SERVER_TIMESTAMP='<marca>')


# ── Un Firestore de mentira, que anota lo que se le pide ────────────────────
class DocFalso:
    def __init__(self, coleccion, doc_id):
        self.coleccion = coleccion
        self.id = doc_id

    @property
    def exists(self):
        return self.id in self.coleccion.datos

    def to_dict(self):
        return dict(self.coleccion.datos.get(self.id, {}))

    def set(self, datos):
        self.coleccion.datos[self.id] = dict(datos)
        self.coleccion.escrituras.append(self.id)

    def delete(self):
        self.coleccion.datos.pop(self.id, None)
        self.coleccion.borrados.append(self.id)

    def get(self):
        return self


class ColeccionFalsa:
    def __init__(self, nombre):
        self.nombre = nombre
        self.datos = {}
        self.escrituras = []
        self.borrados = []

    def document(self, doc_id):
        return DocFalso(self, doc_id)

    def stream(self):
        return [DocFalso(self, k) for k in list(self.datos)]


class FirestoreFalso:
    def __init__(self):
        self.colecciones = {}

    def collection(self, nombre):
        if nombre not in self.colecciones:
            self.colecciones[nombre] = ColeccionFalsa(nombre)
        return self.colecciones[nombre]


class BaseAlertas(unittest.TestCase):
    def setUp(self):
        self.db = FirestoreFalso()
        self._get_fs_original = api_server._get_firestore
        api_server._get_firestore = lambda: self.db
        api_server._alerts_registry.clear()
        api_server._alert_tokens.clear()

    def tearDown(self):
        api_server._get_firestore = self._get_fs_original
        api_server._alerts_registry.clear()
        api_server._alert_tokens.clear()

    def alerta(self, precio=95000.0):
        return {"id": "a1", "symbol": "BTC/USDT", "targetPrice": precio,
                "condition": "above", "category": "crypto", "active": True}

    @property
    def coleccion(self):
        return self.db.collection(api_server._ALERTS_COLLECTION)


class GuardadoPorUsuario(BaseAlertas):
    def test_guarda_un_solo_documento(self):
        api_server._alerts_registry['ana'] = [self.alerta()]
        api_server._alerts_registry['beto'] = [self.alerta(50.0)]
        api_server._save_alerts_de_usuario('ana')

        # Solo el de ana: el de beto ni se toca.
        self.assertEqual(self.coleccion.escrituras, ['ana'])
        self.assertIn('ana', self.coleccion.datos)
        self.assertNotIn('beto', self.coleccion.datos)

    def test_guarda_las_alertas_y_el_token_juntos(self):
        api_server._alerts_registry['ana'] = [self.alerta()]
        api_server._alert_tokens['ana'] = 'ExponentPushToken[abc]'
        api_server._save_alerts_de_usuario('ana')

        guardado = self.coleccion.datos['ana']
        self.assertEqual(len(guardado['alerts']), 1)
        # El token va con las alertas: vivia solo en memoria y tras cada
        # reinicio volvian las alertas pero no a quien avisarle.
        self.assertEqual(guardado['token'], 'ExponentPushToken[abc]')

    def test_dos_personas_a_la_vez_no_se_pisan(self):
        # La carrera que tenia el documento unico: con un documento cada una,
        # guardar la de ana no puede borrar la de beto.
        api_server._alerts_registry['ana'] = [self.alerta()]
        api_server._alerts_registry['beto'] = [self.alerta(50.0)]
        api_server._save_alerts_de_usuario('ana')
        api_server._save_alerts_de_usuario('beto')

        self.assertEqual(len(self.coleccion.datos['ana']['alerts']), 1)
        self.assertEqual(len(self.coleccion.datos['beto']['alerts']), 1)
        self.assertEqual(self.coleccion.datos['beto']['alerts'][0]['targetPrice'], 50.0)

    def test_sin_firestore_no_revienta(self):
        api_server._get_firestore = lambda: None
        api_server._alerts_registry['ana'] = [self.alerta()]
        api_server._save_alerts_de_usuario('ana')   # no debe lanzar


class BorradoDeCuenta(BaseAlertas):
    """El requisito legal: si se dice que se borro, tiene que estar borrado."""

    def test_borra_el_documento_de_verdad(self):
        api_server._alerts_registry['ana'] = [self.alerta()]
        api_server._save_alerts_de_usuario('ana')
        self.assertIn('ana', self.coleccion.datos)

        api_server._borrar_alertas_de_usuario('ana')
        self.assertNotIn('ana', self.coleccion.datos)
        self.assertEqual(self.coleccion.borrados, ['ana'])

    def test_no_toca_a_los_demas(self):
        api_server._alerts_registry['ana'] = [self.alerta()]
        api_server._alerts_registry['beto'] = [self.alerta(50.0)]
        api_server._save_alerts_de_usuario('ana')
        api_server._save_alerts_de_usuario('beto')

        api_server._borrar_alertas_de_usuario('ana')
        self.assertIn('beto', self.coleccion.datos)

    def test_un_fallo_al_borrar_SE_PROPAGA(self):
        # A proposito sin try/except propio: el endpoint de borrado tiene que
        # poder contestar un error. Si esto se tragara la excepcion, la app
        # diria "cuenta borrada" sobre unos datos que siguen en Firestore.
        def exploto():
            raise RuntimeError('firestore caido')
        api_server._get_firestore = exploto
        with self.assertRaises(RuntimeError):
            api_server._borrar_alertas_de_usuario('ana')


class MigracionDelDocumentoUnico(BaseAlertas):
    def _cargar_documento_viejo(self, registry, tokens=None):
        self.db.collection('vip_signals').document(
            api_server._ALERTS_REGISTRY_DOC
        ).set({'registry': registry, 'tokens': tokens or {}})

    def test_migra_a_un_documento_por_usuario(self):
        self._cargar_documento_viejo(
            {'ana': [self.alerta()], 'beto': [self.alerta(50.0)]},
            {'ana': 'ExponentPushToken[ana]'},
        )

        registro = api_server._load_alerts_registry()

        self.assertEqual(set(registro), {'ana', 'beto'})
        self.assertEqual(set(self.coleccion.datos), {'ana', 'beto'})
        self.assertEqual(self.coleccion.datos['ana']['token'], 'ExponentPushToken[ana]')
        self.assertTrue(self.coleccion.datos['ana']['migrado_del_documento_unico'])
        self.assertEqual(api_server._alert_tokens['ana'], 'ExponentPushToken[ana]')

    def test_NO_borra_el_documento_viejo(self):
        # Se deja como respaldo: si la migracion sale mal, los datos siguen ahi.
        self._cargar_documento_viejo({'ana': [self.alerta()]})
        api_server._load_alerts_registry()

        viejo = self.db.collection('vip_signals').document(
            api_server._ALERTS_REGISTRY_DOC).get()
        self.assertTrue(viejo.exists)
        self.assertIn('ana', viejo.to_dict()['registry'])

    def test_si_ya_hay_coleccion_nueva_no_migra(self):
        # Una vez migrado, el documento viejo no se vuelve a mirar: si no,
        # alertas ya borradas volverian a aparecer en cada arranque.
        self.coleccion.datos['ana'] = {'alerts': [self.alerta(1.0)], 'token': None}
        self._cargar_documento_viejo({'ana': [self.alerta(99999.0)]})

        registro = api_server._load_alerts_registry()
        self.assertEqual(registro['ana'][0]['targetPrice'], 1.0)

    def test_un_usuario_roto_no_frena_a_los_demas(self):
        self._cargar_documento_viejo({'ana': [self.alerta()], 'roto': 'esto no es una lista'})
        registro = api_server._load_alerts_registry()
        self.assertIn('ana', registro)
        self.assertNotIn('roto', registro)

    def test_sin_nada_que_migrar_devuelve_vacio(self):
        self.assertEqual(api_server._load_alerts_registry(), {})


class Carga(BaseAlertas):
    def test_carga_de_la_coleccion(self):
        self.coleccion.datos['ana'] = {
            'alerts': [self.alerta()], 'token': 'ExponentPushToken[ana]'}
        self.coleccion.datos['beto'] = {'alerts': [self.alerta(50.0)], 'token': None}

        registro = api_server._load_alerts_registry()

        self.assertEqual(set(registro), {'ana', 'beto'})
        self.assertEqual(api_server._alert_tokens.get('ana'), 'ExponentPushToken[ana]')
        self.assertNotIn('beto', api_server._alert_tokens)

    def test_un_usuario_sin_alertas_pero_con_token_conserva_el_token(self):
        # Pasa al borrar la ultima alerta sin cerrar sesion. El token tiene que
        # sobrevivir, o la proxima alerta no tiene a quien avisarle.
        self.coleccion.datos['ana'] = {'alerts': [], 'token': 'ExponentPushToken[ana]'}
        api_server._load_alerts_registry()
        self.assertEqual(api_server._alert_tokens.get('ana'), 'ExponentPushToken[ana]')


class ElEndpointDeBorradoLlamaALoQueCorresponde(BaseAlertas):
    """
    Que el ENDPOINT borre, no solo que la funcion sepa borrar.

    Este bloque existe por algo que se encontro probando los tests al reves: con
    el endpoint roto a proposito —volviendo al _save_alerts_registry() de
    antes— los catorce tests de arriba seguian pasando, porque todos prueban las
    funciones por separado. El bug que introduce la migracion es justamente el
    del cableado: sacar a alguien del diccionario y reescribir ya NO lo borra de
    Firestore, y nadie se enteraba.
    """

    def _request_falso(self):
        # Lo minimo que tocan _limit_write y exigir_identidad.
        return types.SimpleNamespace(
            client=types.SimpleNamespace(host='127.0.0.1'),
            headers={},
            url=types.SimpleNamespace(path='/api/user/x'),
        )

    def test_el_endpoint_borra_el_documento_de_firestore(self):
        import asyncio

        api_server._alerts_registry['ana'] = [self.alerta()]
        api_server._alert_tokens['ana'] = 'ExponentPushToken[ana]'
        api_server._save_alerts_de_usuario('ana')
        self.assertIn('ana', self.coleccion.datos)

        # Se saltean el limite de pedidos y la identidad: no son lo que se
        # prueba aca, y los dos tienen sus propios tests.
        limit_original = api_server._limit_write
        ident_original = api_server.exigir_identidad
        api_server._limit_write = lambda *a, **k: None
        api_server.exigir_identidad = lambda *a, **k: None
        try:
            asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
                api_server.delete_user_data('ana', self._request_falso())
            )
        finally:
            api_server._limit_write = limit_original
            api_server.exigir_identidad = ident_original

        # Lo que de verdad importa: el documento ya no esta.
        self.assertNotIn('ana', self.coleccion.datos,
                         'el endpoint dijo que borro pero el documento sigue en Firestore')
        self.assertIn('ana', self.coleccion.borrados)
