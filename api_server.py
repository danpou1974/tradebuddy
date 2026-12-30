"""
api_server.py
=============
FastAPI backend for TradeBuddy mobile app.
- Lectura del modelo (Buddy Vision), entrenado a pedido
- Alertas de precio con la app cerrada
- Reporte de errores y borrado de cuenta
"""

import os
import json
import httpx
from fastapi import FastAPI, HTTPException, Request, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict

import regime_model
from concurrent.futures import ThreadPoolExecutor
from data_fetcher import fetch_all_timeframes_universal
from expo_push import send_push_batch
import identidad
import textos_alerta
import regime_auth

# ── Firebase Admin (Firestore persistence) ────────────────────────────────────
try:
    import firebase_admin
    from firebase_admin import credentials as fb_credentials, firestore as admin_firestore
    _FIREBASE_AVAILABLE = True
except ImportError:
    _FIREBASE_AVAILABLE = False

FIREBASE_SERVICE_ACCOUNT_JSON = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "")
FIREBASE_SERVICE_ACCOUNT_B64  = os.environ.get("FIREBASE_SERVICE_ACCOUNT_B64", "")

_firestore_db = None

def _get_firestore():
    """Inicializa y retorna el cliente de Firestore. None si no está configurado."""
    global _firestore_db
    if _firestore_db is not None:
        return _firestore_db
    if not _FIREBASE_AVAILABLE:
        return None
    # Acepta JSON directo o base64 (más fácil de pegar en Render)
    raw_json = ""
    if FIREBASE_SERVICE_ACCOUNT_JSON:
        raw_json = FIREBASE_SERVICE_ACCOUNT_JSON
    elif FIREBASE_SERVICE_ACCOUNT_B64:
        try:
            import base64
            raw_json = base64.b64decode(FIREBASE_SERVICE_ACCOUNT_B64).decode("utf-8")
        except Exception as e:
            print(f"[firestore] base64 decode error: {e}")
            return None
    if not raw_json:
        return None
    try:
        if not firebase_admin._apps:
            cred = fb_credentials.Certificate(json.loads(raw_json))
            firebase_admin.initialize_app(cred)
        _firestore_db = admin_firestore.client()
        print("[firestore] conectado OK")
        return _firestore_db
    except Exception as e:
        print(f"[firestore] init error: {e}")
        return None

import asyncio
from contextlib import asynccontextmanager

# Las seis monedas que muestran Hoy y Mercado. Los modelos viven en memoria y se
# pierden en cada reinicio: sin esto, la primera persona que entraba esperaba a
# que se entrenaran los seis en fila.
MONEDAS_PRINCIPALES = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT"]


async def precalentar_regimenes():
    """Deja lista la lectura diaria de las monedas principales. No pide nada si ya esta."""
    for simbolo in MONEDAS_PRINCIPALES:
        try:
            if regime_model.lectura_guardada(simbolo, "1d") is None:
                await _leer_regimen(simbolo, "1d")
        except Exception as e:
            print(f"[regimen] no se pudo precalentar {simbolo}: {e}")


# asyncio solo guarda una referencia debil a las tareas sueltas: sin esto, el
# recolector puede llevarse una a mitad de camino.
_tareas = set()


def en_segundo_plano(corrutina):
    tarea = asyncio.create_task(corrutina)
    _tareas.add(tarea)
    tarea.add_done_callback(_tareas.discard)
    return tarea


@asynccontextmanager
async def lifespan(application):
    en_segundo_plano(precalentar_regimenes())
    yield

# Sin /docs ni /openapi.json: le regalaban a cualquiera el mapa del servidor.
app = FastAPI(title="TradeBuddy API", version="1.0.0", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)

# CORS — allow mobile app and web preview
#
# allow_credentials estaba en True junto con allow_origins=["*"], que es una
# combinación inválida según la especificación de CORS: un navegador no acepta
# "Access-Control-Allow-Origin: *" con credenciales, así que Starlette termina
# reflejando el Origin del pedido. El efecto es "cualquier sitio, con
# credenciales".
#
# Esta API no usa cookies ni sesiones de navegador para autenticar (el admin va
# por el header X-Admin-Secret y /api/regime por X-API-Key), así que no había un
# agujero explotable hoy. Pero la configuración estaba mal y no hace falta:
# ponerlo en False es estrictamente más seguro y no cambia nada para la app
# móvil, porque React Native no está sujeto a CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===== Request/Response models =====


# ===== System prompt builder =====


# ===== Endpoints =====

@app.get("/api/health")
async def health():
    # Se informa CUANTAS llaves hay configuradas y si son obligatorias, nunca
    # las llaves: alcanza para confirmar que la config tomo efecto en Render.
    return {
        "status": "ok",
        "service": "TradeBuddy API",
        "regime_auth": {
            "keys_configured": len(REGIME_API_KEYS),
            "require_key": REGIME_REQUIRE_KEY,
        },
    }


# ── Quien dice ser el que pide ────────────────────────────────────────────────
# Tres rutas trataban el user_id del cuerpo como si fuera la identidad del que
# pide, sin verificar nada. Con el uid de alguien se le podia leer la lista de
# alertas (que vigila y a que precio), dejarla vacia para que no recibiera mas
# avisos, y registrar un token de notificaciones propio bajo su uid para que sus
# avisos llegaran a otro telefono.
#
# La decision vive en identidad.py, sin FastAPI ni firebase_admin, para poder
# probarla sin levantar el servidor (test_identidad.py, 15 tests).
#
# Por defecto el modo es PERMISIVO: la app que Apple esta revisando no manda
# token y sus alertas tienen que seguir funcionando. Pero un token valido que
# pide por OTRO uid se rechaza en los dos modos, porque un cliente viejo no
# manda token: eso solo puede ser una sesion real tocando datos ajenos.
#
# Para cerrarlo del todo cuando haya una version publicada que mande el token:
# REQUIRE_USER_AUTH=true en las variables de Render.
REQUIRE_USER_AUTH = identidad.require_user_auth()


def _uid_del_token(request: Request):
    """(hubo_token, token_valido, uid). No lanza: decide el llamador."""
    cabecera = request.headers.get("authorization") or ""
    if not cabecera.lower().startswith("bearer "):
        return False, False, None
    token = cabecera[7:].strip()
    if not token:
        return False, False, None
    # _get_firestore() es lo que inicializa firebase_admin; sin eso no hay con
    # que verificar.
    _get_firestore()
    if not _FIREBASE_AVAILABLE or not firebase_admin._apps:
        # Sin credenciales no se puede verificar nada. Se trata como token
        # invalido a proposito: aceptarlo a ciegas seria peor que no pedirlo.
        print("[auth] llego un token pero Firebase Admin no esta configurado")
        return True, False, None
    try:
        from firebase_admin import auth as fb_auth
        datos = fb_auth.verify_id_token(token)
        return True, True, datos.get("uid")
    except Exception as e:
        print("[auth] token rechazado: %s" % e)
        return True, False, None


def exigir_identidad(request: Request, user_id_pedido: str) -> bool:
    """Corta el pedido si el que pide no puede probar que es ese usuario.

    Devuelve True si la identidad quedo VERIFICADA (no solo permitida), por si
    la ruta quiere tratar distinto a un cliente verificado.
    """
    hubo, valido, uid = _uid_del_token(request)
    d = identidad.autorizar(uid, hubo, valido, user_id_pedido, REQUIRE_USER_AUTH)
    if not d.allowed:
        print("[auth] rechazado en %s: %s" % (request.url.path, d.motivo))
        raise HTTPException(status_code=d.status, detail=d.detail)
    return d.verificado


# ── De quien viene el pedido, detras del proxy de Render ─────────────────────
def ip_del_cliente(request: Request) -> str:
    """La IP real del cliente, no la del proxy.

    La decision de cual valor es confiable vive en regime_auth.ip_confiable, que
    no depende de FastAPI y por eso se puede testear sin levantar el servidor
    (test_regime_auth.py). Aca solo se sacan los valores del request.
    """
    return regime_auth.ip_confiable(
        request.headers.get("x-forwarded-for"),
        request.client.host if request.client else None,
        request.headers.get("cf-connecting-ip"),
    )


# ── Autenticación y cuotas de /api/regime ────────────────────────────────────
# Entrenar el HMM es la operación más cara del servidor: sin límite, una sola IP
# podría saturarlo gratis. La lógica vive en regime_auth.py, sin dependencias de
# FastAPI, para poder testearla sin levantar el servidor (test_regime_auth.py,
# 20 tests, corre con `python -m unittest test_regime_auth`).
#
# La llave es OPCIONAL por defecto, a propósito: la app que Apple está revisando
# llama a /api/regime SIN header, y exigirla hoy tiraría Buddy Vision al
# fallback local en silencio justo durante la revisión.
#
# Para CERRAR el endpoint, el día que haya una versión publicada de la app que
# mande la llave: poner REGIME_REQUIRE_KEY=true en las variables de Render. No
# hace falta tocar código.
#
# Variables de entorno:
#   REGIME_API_KEYS     llaves válidas separadas por coma (generar con
#                       `python regime_auth.py`)
#   REGIME_REQUIRE_KEY  "true" exige llave; por defecto false
_regime_limiter = regime_auth.RateLimiter()
REGIME_API_KEYS = regime_auth.load_keys()
REGIME_REQUIRE_KEY = regime_auth.require_key()


# ── Rate limit de las rutas publicas de escritura ────────────────────────────
# Ver el comentario de cada uso: ninguna de estas rutas tiene autenticacion y
# varias escriben en Firestore (capa gratuita: 20.000 escrituras/dia).
_write_limiter = regime_auth.RateLimiter()


def _limit_write(request: Request, nombre: str, por_minuto: int) -> None:
    """Corta el pedido con 429 si esa IP se paso del tope para esa ruta."""
    ip = ip_del_cliente(request)
    if not _write_limiter.allow("%s:%s" % (nombre, ip), por_minuto):
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment.")


# ===== HMM Regime Detection =====

class RegimeRequest(BaseModel):
    symbol: str  # e.g. "BTC/USDT", "ETH/USDT", "AAPL", "EUR/USD"
    timeframe: str = "1d"  # "5m", "15m", "1h", "4h", "1d", "1w"


class RegimeResponse(BaseModel):
    symbol: str
    regime: str
    confidence: float
    stability: int
    posteriors: Dict[str, float]
    features: Dict[str, float] = {}


import time as _time

# Un solo hilo para entrenar, aparte del resto. El Dashboard pide seis activos
# juntos: con un CPU, entrenar los seis a la vez hace que lleguen todos tarde, y
# en fila el primero llega enseguida. Aparte del executor comun para que la fila
# no deje sin hilos a las demas rutas. Y como es uno solo, dos pedidos del mismo
# activo no lo entrenan dos veces: el segundo ya encuentra el modelo hecho.
_hilo_de_modelos = ThreadPoolExecutor(max_workers=1, thread_name_prefix="regimen")


async def _leer_regimen(symbol: str, timeframe: str) -> dict:
    """Baja las velas y las clasifica. 400 si no hay datos."""
    # En hilos aparte: bajar velas usa requests.get() + time.sleep() y entrenar
    # es CPU pura. En el event loop congelaban el servidor entero.
    loop = asyncio.get_event_loop()
    df = None
    try:
        data = await loop.run_in_executor(
            None, fetch_all_timeframes_universal,
            symbol, [timeframe], regime_model.VELAS_A_PEDIR,
        )
        df = data.get(timeframe)
    except Exception as e:
        print(f"Data fetch error for {symbol}: {e}")

    if df is not None:
        # Que modelo se usa y sobre que velas lo decide regime_model: ahi esta
        # explicado por que un dia ya cerrado cambiaba de etiqueta.
        try:
            info = await loop.run_in_executor(
                _hilo_de_modelos, regime_model.regimen_actual, symbol, timeframe, df
            )
            regime_model.guardar_lectura(symbol, timeframe, info)
            return info
        except regime_model.DatosInsuficientes as e:
            print(f"[regimen] {symbol} {timeframe}: {e}")

    # El exchange no contesto: sirve la lectura de la vela anterior.
    anterior = regime_model.lectura_guardada(symbol, timeframe, velas_de_gracia=1)
    if anterior is not None:
        return anterior
    raise HTTPException(
        status_code=400,
        detail=f"Insufficient data for {symbol} ({timeframe}). "
               f"Need {regime_model.VELAS_MINIMAS}+ candles.",
    )


@app.post("/api/regime", response_model=RegimeResponse)
async def detect_regime(
    req: RegimeRequest,
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
):
    """
    Real HMM regime detection using trained Gaussian HMM.
    Fetches market data and classifies the last CLOSED candle with a model that
    stays fixed between cutoffs (see regime_model.py).

    Autenticación: el header X-API-Key es opcional mientras
    REGIME_REQUIRE_KEY sea false. Un cliente con llave válida obtiene su propia
    cuota (120/min) en lugar de compartir el límite por IP (20/min).
    """
    client_ip = ip_del_cliente(request)
    decision = regime_auth.authorize(
        x_api_key, client_ip, REGIME_API_KEYS, REGIME_REQUIRE_KEY, _regime_limiter
    )
    if not decision.allowed:
        raise HTTPException(status_code=decision.status, detail=decision.detail)

    # Una temporalidad desconocida caia en silencio a velas de 1 hora: se
    # contestaba un regimen que no era el que se habia pedido.
    if req.timeframe not in regime_model.SEGUNDOS:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")

    try:
        info = regime_model.lectura_guardada(req.symbol, req.timeframe)
        if info is None:
            info = await _leer_regimen(req.symbol, req.timeframe)

        return RegimeResponse(
            symbol=req.symbol,
            regime=info["regime"],
            confidence=round(info["confidence"], 4),
            stability=info["stability"],
            posteriors={k: round(v, 4) for k, v in info["posteriors"].items()},
            features={
                k: round(float(info["features"][k]), d)
                for k, d in (("log_return", 6), ("volatility", 6), ("rsi", 2), ("macd_hist", 4))
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[regimen] {req.symbol} {req.timeframe}: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Regime detection error")


# OJO: este repo es PUBLICO. El valor por defecto que habia aca
# ("buddy-scan-secret-change-me") era legible por cualquiera, asi que mientras
# la variable no estuviera puesta en Render las dos rutas que protege quedaban
# abiertas: se podia forzar el envio de pushes a los usuarios cuando se
# quisiera. Ahora falla cerrado, igual que ADMIN_SECRET: sin la variable, las
# rutas responden 503 y el cron deja de andar — que se nota— en vez de quedar
# abierto en silencio.
# Configurar en Render: Environment -> SCAN_SECRET = <cadena larga al azar>
SCAN_SECRET = os.environ.get("SCAN_SECRET", "")

# ── Admin auth ────────────────────────────────────────────────────────────────
# Every admin endpoint requires a secret header.
# Fail-closed: if ADMIN_SECRET is not configured in env, admin endpoints return 503.
# Configure in Render dashboard: Environment → ADMIN_SECRET = <long random string>
ADMIN_SECRET = os.environ.get("ADMIN_SECRET", "")

_ADMIN_PATHS = {"/api/errors"}

# Rutas admin cuyo path lleva un parametro, asi que no se pueden comparar por
# igualdad con _ADMIN_PATHS. Hoy no hay ninguna —la unica era
# /api/referral/stats/{code}, que se fue con el sistema de referidos—, pero el
# mecanismo se deja: el dia que aparezca otra, este es el lugar donde anotarla, y
# olvidarse significaria dejar una ruta admin sin proteger.
# startswith(()) devuelve False, asi que vacia no deja pasar nada por error.
_ADMIN_PREFIXES: tuple = ()


def _es_ruta_admin(path: str) -> bool:
    return path in _ADMIN_PATHS or path.startswith(_ADMIN_PREFIXES)


@app.middleware("http")
async def admin_secret_guard(request: Request, call_next):
    """Enforce X-Admin-Secret header on all admin endpoints."""
    if _es_ruta_admin(request.url.path):
        if not ADMIN_SECRET:
            return JSONResponse(
                status_code=503,
                content={"detail": "Admin disabled: ADMIN_SECRET not configured on server"},
            )
        if request.headers.get("X-Admin-Secret") != ADMIN_SECRET:
            return JSONResponse(
                status_code=403,
                content={"detail": "Invalid or missing X-Admin-Secret header"},
            )
    return await call_next(request)


# ── Push registry — persistencia en Firestore ────────────────────────────────
_PUSH_REGISTRY_DOC = "push_registry"

def _load_push_registry() -> Dict[str, Dict]:
    """Carga push tokens desde Firestore al arrancar (sobrevive reinicios)."""
    db = _get_firestore()
    if not db:
        return {}
    try:
        doc = db.collection("vip_signals").document(_PUSH_REGISTRY_DOC).get()
        if doc.exists:
            data = doc.to_dict()
            reg = data.get("registry", {})
            if isinstance(reg, dict) and reg:
                print(f"[firestore] {len(reg)} push token(s) cargados")
                return reg
    except Exception as e:
        print(f"[firestore] push_registry load error: {e}")
    return {}

def _save_push_registry() -> None:
    """Persiste _push_registry en Firestore (fire-and-forget, silencioso)."""
    db = _get_firestore()
    if not db:
        return
    try:
        db.collection("vip_signals").document(_PUSH_REGISTRY_DOC).set({
            "registry": _push_registry,
            "updated_at": admin_firestore.SERVER_TIMESTAMP,
        })
    except Exception as e:
        print(f"[firestore] push_registry save error: {e}")


# ── Alerts registry — persistencia en Firestore ──────────────────────────────
_ALERTS_REGISTRY_DOC = "alerts_registry"

def _load_alerts_registry() -> Dict[str, List[Dict]]:
    """Carga las alertas al arrancar, de un documento por usuario.

    Si todavia no hay ninguno, migra sola desde el documento unico viejo y lo
    deja escrito en la forma nueva. La migracion corre una sola vez y no borra
    el documento viejo: si algo sale mal, los datos siguen ahi."""
    db = _get_firestore()
    if not db:
        return {}

    registro: Dict[str, List[Dict]] = {}
    try:
        for doc in db.collection(_ALERTS_COLLECTION).stream():
            datos = doc.to_dict() or {}
            alertas = datos.get("alerts", [])
            if isinstance(alertas, list) and alertas:
                registro[doc.id] = alertas
            token = datos.get("token")
            if isinstance(token, str) and token:
                _alert_tokens[doc.id] = token
    except Exception as e:
        print(f"[firestore] alerts load error: {e}")

    if registro or _alert_tokens:
        total = sum(len(v) for v in registro.values())
        print(f"[firestore] {total} alerta(s) de {len(registro)} usuario(s), "
              f"{len(_alert_tokens)} token(s)")
        return registro

    # Nada en la coleccion nueva: puede ser una instalacion limpia o una que
    # viene del documento unico. Se mira el viejo y, si tiene algo, se migra.
    return _migrar_alertas_del_documento_unico(db)


def _migrar_alertas_del_documento_unico(db) -> Dict[str, List[Dict]]:
    """Pasa las alertas del documento unico viejo a un documento por usuario.

    El documento viejo NO se borra a proposito: si la migracion sale mal, o si
    hay que volver atras, los datos siguen donde estaban."""
    try:
        doc = db.collection("vip_signals").document(_ALERTS_REGISTRY_DOC).get()
        if not doc.exists:
            return {}
        data = doc.to_dict() or {}
        reg = data.get("registry", {})
        toks = data.get("tokens", {})

        if isinstance(toks, dict) and toks:
            _alert_tokens.update(toks)
        if not isinstance(reg, dict) or not reg:
            return {}

        total = sum(len(v) for v in reg.values() if isinstance(v, list))
        print(f"[firestore] MIGRANDO {total} alerta(s) de {len(reg)} usuario(s) "
              f"del documento unico a un documento por usuario")

        for user_id, alertas in reg.items():
            if not isinstance(alertas, list):
                continue
            try:
                db.collection(_ALERTS_COLLECTION).document(user_id).set({
                    "alerts": alertas,
                    "token": toks.get(user_id) if isinstance(toks, dict) else None,
                    "updated_at": admin_firestore.SERVER_TIMESTAMP,
                    "migrado_del_documento_unico": True,
                })
            except Exception as e:
                # Que falle uno no puede dejar a los demas sin migrar.
                print(f"[firestore] migracion fallo para {user_id}: {e}")

        print("[firestore] migracion lista (el documento viejo se deja como respaldo)")
        return {k: v for k, v in reg.items() if isinstance(v, list)}
    except Exception as e:
        print(f"[firestore] alerts migration error: {e}")
    return {}

# Una coleccion con UN DOCUMENTO POR USUARIO, en vez del documento unico de
# antes. El cambio no es cosmetico: resuelve tres cosas que el documento unico
# hacia mal, y las tres en silencio.
#
#   1. EL TECHO. Firestore corta en 1 MiB por documento. Con las alertas de
#      todos adentro, el techo medido esta entre 744 y 2.100 usuarios segun
#      cuantas alertas tenga cada uno. Pasado eso el set() falla, el except lo
#      imprime y sigue, y las alertas dejan de guardarse SIN QUE NADIE SE
#      ENTERE: al siguiente reinicio de Render se pierden todas las creadas
#      desde entonces.
#   2. LA CARRERA. Cada guardado reescribia el documento entero, asi que dos
#      personas creando una alerta en el mismo instante se pisaban: la ultima
#      en escribir borraba la alerta de la primera.
#   3. EL COSTO. Reescribir las alertas de todos cada vez que una sola persona
#      toca la suya es caro y crece con los usuarios.
_ALERTS_COLLECTION = "user_alerts"

def _save_alerts_de_usuario(user_id: str) -> None:
    """Persiste las alertas y el token de UN usuario. Es lo que hay que llamar
    cuando cambia la lista de una persona: escribe su documento y nada mas."""
    db = _get_firestore()
    if not db:
        return
    try:
        alertas = _alerts_registry.get(user_id, [])
        datos = {
            "alerts": alertas,
            # El token va junto con las alertas: vivia solo en memoria y tras
            # cada reinicio de Render las alertas volvian y los tokens no, asi
            # que no habia a quien avisarle.
            "token": _alert_tokens.get(user_id),
            "updated_at": admin_firestore.SERVER_TIMESTAMP,
        }
        db.collection(_ALERTS_COLLECTION).document(user_id).set(datos)
    except Exception as e:
        print(f"[firestore] alerts save error ({user_id}): {e}")

def _borrar_alertas_de_usuario(user_id: str) -> None:
    """Borra el documento de alertas de una persona.

    HACE FALTA de verdad, no es simetria: con el documento unico, sacar a
    alguien del diccionario y reescribirlo bastaba para que desapareciera. Con
    un documento por usuario, el documento se queda donde esta hasta que alguien
    lo borre. Como esto es el borrado de cuenta —un requisito legal y de la
    guia 5.1.1(v) de Apple—, no borrarlo seria decir que se borraron unos datos
    que siguen ahi."""
    db = _get_firestore()
    if not db:
        return
    db.collection(_ALERTS_COLLECTION).document(user_id).delete()


def _firestore_remove_triggered_alerts(user_id: str, remaining: List[Dict]) -> None:
    """
    Actualiza el documento del usuario en Firestore eliminando las alertas disparadas.
    Así, cuando el usuario abra la app, no verá ni re-sincronizará las alertas ya procesadas.
    """
    db = _get_firestore()
    if not db:
        return
    try:
        db.collection("users").document(user_id).set(
            {"alerts": remaining},
            merge=True,
        )
    except Exception as e:
        print(f"[firestore] remove triggered alerts error for {user_id}: {e}")


# user_id -> {token, lang}. Persistido en Firestore: sobrevive los reinicios.
_push_registry: Dict[str, Dict] = _load_push_registry()
# OJO con el orden: _load_alerts_registry() rellena _alert_tokens, asi que
# el diccionario tiene que existir ANTES de llamarla.
_alert_tokens:    Dict[str, str] = {}   # user_id -> ExponentPushToken
_alerts_registry: Dict[str, List[Dict]] = _load_alerts_registry()  # carga al iniciar
# Error log (últimos 200 errores)
_error_log: List[Dict] = []
_ERROR_LOG_MAX = 200


class PushTokenRequest(BaseModel):
    user_id: str
    token: str
    lang: str = "en"


@app.post("/api/push-token")
def register_push_token(req: PushTokenRequest, request: Request):
    """Register / update an Expo push token for a user."""
    # Se registra una vez por arranque: 20/min es holgadisimo.
    _limit_write(request, "push_token", 20)
    # Se guarda bajo req.user_id: sin esta comprobacion, cualquiera registraba
    # su propio telefono bajo el uid de otro y le desviaba las notificaciones.
    exigir_identidad(request, req.user_id)
    if not req.token.startswith("ExponentPushToken"):
        raise HTTPException(status_code=400, detail="Invalid Expo push token")
    # Solo el token y el idioma. La app vieja manda ademas email y vip: se
    # ignoran, porque los elige el que hace el pedido.
    _push_registry[req.user_id] = {"token": req.token, "lang": req.lang[:8]}
    _save_push_registry()   # persiste en Firestore
    return {"ok": True}


# ===== Error Reporting =======================================================


class ErrorReport(BaseModel):
    message: str
    stack: Optional[str] = None
    context: Optional[str] = None      # pantalla / acción
    user_id: Optional[str] = None
    app_version: Optional[str] = None
    platform: Optional[str] = None     # "ios" | "android"


@app.post("/api/errors/report")
async def report_error(req: ErrorReport, request: Request):
    """Recibe errores del cliente y los guarda para revisión del admin."""
    # Escribe en Firestore. Un bucle de crashes podria agotar la cuota diaria. errorReporter.js NO reencola ante un fallo, asi que un 429 descarta y listo.
    _limit_write(request, "errors_report", 20)
    entry = {
        "ts": int(_time.time()),
        "message": req.message[:500],        # truncar para evitar abuse
        "stack": (req.stack or "")[:2000],
        "context": (req.context or "")[:300],
        "user_id": (req.user_id or "")[:128],
        "app_version": (req.app_version or "")[:32],
        "platform": (req.platform or "")[:32],
    }
    _error_log.insert(0, entry)
    if len(_error_log) > _ERROR_LOG_MAX:
        del _error_log[_ERROR_LOG_MAX:]
    # No levantamos excepción — el cliente no debe interrumpirse por un error de reporte
    return {"ok": True}


@app.get("/api/errors")
def get_errors(limit: int = 50):
    """Los errores que mandaron los telefonos. Lo protege admin_secret_guard."""
    return {
        "total": len(_error_log),
        "errors": _error_log[:limit],
    }


# ===== Price Alerts ==========================================================

class AlertItem(BaseModel):
    id: str
    symbol: str          # "BTC/USDT" o "BTCUSDT"
    targetPrice: float
    condition: str       # "above" | "below"
    category: str = "crypto"
    active: bool = True

class AlertsSyncRequest(BaseModel):
    user_id: str
    alerts: List[AlertItem]
    push_token: Optional[str] = None


@app.post("/api/alerts/sync")
def sync_alerts(req: AlertsSyncRequest, request: Request):
    """
    El frontend sincroniza su lista completa de alertas al backend.
    También registra el push token, para poder avisarle.
    """
    # Escribe en Firestore. Se llama al cambiar las alertas, no en bucle.
    _limit_write(request, "alerts_sync", 30)
    # La linea de abajo REEMPLAZA la lista entera de ese uid: sin esta
    # comprobacion, cualquiera dejaba a otro sin alertas mandando una vacia.
    exigir_identidad(request, req.user_id)
    _alerts_registry[req.user_id] = [a.dict() for a in req.alerts if a.active]

    if req.push_token and req.push_token.startswith("ExponentPushToken"):
        _alert_tokens[req.user_id] = req.push_token

    # Persistir en Firestore (sobreviven reinicios de Render). Solo el
    # documento de esta persona: antes se reescribia el de todos, y dos
    # personas sincronizando a la vez se pisaban.
    _save_alerts_de_usuario(req.user_id)

    return {"ok": True, "stored": len(_alerts_registry[req.user_id])}


@app.delete("/api/user/{user_id}")
def delete_user_data(user_id: str, request: Request):
    """Borra todo lo que el backend guarda de un usuario.

    La politica de privacidad publicada promete eliminar el email, el token de
    notificaciones y los datos de alertas dentro de los 30 dias de un pedido de
    borrado. No existia ninguna ruta para hacerlo: deleteAccount() en la app
    borra Firebase Auth y el documento de Firestore, y el backend se quedaba con
    todo lo demas para siempre.

    Pide identidad como las demas rutas de usuario. Sin eso, seria una forma
    comoda de borrarle los datos a cualquiera.
    """
    _limit_write(request, "user_delete", 5)
    verificado = exigir_identidad(request, user_id)

    borrado = {
        "push_registry": _push_registry.pop(user_id, None) is not None,
        "alerts": _alerts_registry.pop(user_id, None) is not None,
        "alert_token": _alert_tokens.pop(user_id, None) is not None,
    }

    # Persistir, o vuelve a aparecer en el proximo arranque desde Firestore.
    # El borrado del documento va SIN try propio a proposito: si falla, tiene
    # que llegar al except de abajo y contestar un error. Decir "listo, se
    # borro" sobre unos datos que siguen en Firestore es lo unico que no se
    # puede hacer aca.
    try:
        _save_push_registry()
        _borrar_alertas_de_usuario(user_id)
        # El perfil (email, nombre, favoritos). La app lo borra tambien, pero si
        # se corta la conexion a mitad de camino quedaba para siempre. Solo si el
        # que pide probo quien es: sin eso, un uid ajeno alcanzaria para borrarlo.
        db = _get_firestore()
        if verificado and db:
            db.collection("users").document(user_id).delete()
    except Exception as e:
        # No se le dice al usuario que se borro si no se pudo persistir: al
        # reiniciar el servidor los datos volverian desde Firestore.
        print("[delete_user_data] no se pudo persistir el borrado de %s: %s" % (user_id, e))
        raise HTTPException(
            status_code=500,
            detail="Could not complete deletion. Please try again.",
        )

    print("[delete_user_data] %s -> %s" % (user_id, borrado))
    return {"ok": True, "deleted": borrado}


def _precio_valido(x) -> Optional[float]:
    """El precio como numero, o None. KuCoin contesta null y se leia como 0: con
    eso, toda alerta de "baja de X" se daba por cumplida."""
    try:
        p = float(x)
    except (TypeError, ValueError):
        return None
    return p if 0 < p < float("inf") else None


async def precios_usdt() -> Dict[str, float]:
    """{"BTC/USDT": 48207.39, ...} de todos los pares, en un solo pedido.

    OKX primero porque es el unico que le contesta a Render: Binance y KuCoin
    rechazan sus direcciones, y con ellos este cron no avisaba nunca nada.
    """
    fuentes = (
        ("OKX", "https://www.okx.com/api/v5/market/tickers?instType=SPOT",
         lambda j: ((d.get("instId", "").replace("-", "/"), d.get("last")) for d in j.get("data") or [])),
        ("Binance", "https://api.binance.com/api/v3/ticker/price",
         lambda j: ((d["symbol"][:-4] + "/USDT", d.get("price")) for d in j if d.get("symbol", "").endswith("USDT"))),
    )
    async with httpx.AsyncClient(timeout=10.0) as client:
        for nombre, url, leer in fuentes:
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    print(f"[alertas] {nombre}: {resp.status_code}")
                    continue
                precios = {par: _precio_valido(p) for par, p in leer(resp.json()) if par.endswith("/USDT")}
                precios = {par: p for par, p in precios.items() if p}
                if precios:
                    return precios
            except Exception as e:
                print(f"[alertas] {nombre}: {type(e).__name__}")
    return {}


def par_usdt(simbolo: str) -> str:
    """"eth", "ETHUSDT" y "ETH/USDT" son la misma moneda."""
    s = (simbolo or "").strip().upper().replace("-", "/")
    if "/" in s:
        return s
    return f"{s[:-4] if s.endswith('USDT') and len(s) > 4 else s}/USDT"


async def check_and_send_price_alerts(prices: Dict[str, float]) -> Dict:
    """
    Compara alertas registradas contra precios actuales.
    Envía push a los usuarios cuyas alertas se dispararon y las elimina del registro.
    """
    if not prices:
        return {"checked": 0, "triggered": 0}

    total_checked = 0
    total_triggered = 0

    for user_id, alerts in list(_alerts_registry.items()):
        if not alerts:
            continue

        remaining = []
        consumidas = set()
        push_token = _alert_tokens.get(user_id) or (
            _push_registry.get(user_id, {}).get("token")
        )
        total_checked += len(alerts)

        for alert in alerts:
            symbol = alert.get("symbol", "")
            current_price = _precio_valido(prices.get(par_usdt(symbol)))

            if current_price is None:
                remaining.append(alert)
                continue

            target = float(alert.get("targetPrice", 0))
            # Pydantic acepta NaN e infinito en un float. Con NaN toda
            # comparacion da False, asi que la alerta no disparaba nunca y
            # tampoco se borraba: se quedaba ocupando una de las 5 o 10 que
            # permite el plan, en silencio. Se descarta en vez de dejarla viva.
            if target != target or target in (float("inf"), float("-inf")) or target <= 0:
                print(f"[alerts] {user_id}: {symbol} con precio imposible, se descarta")
                consumidas.add(alert.get("id"))
                continue
            # Cualquier valor que no sea "below" cuenta como "above", igual
            # que hace la app (condition === above ? arriba : abajo) y que
            # textos_alerta.py. Antes, un valor inesperado no disparaba NUNCA
            # y la alerta quedaba viva para siempre.
            condition = "below" if alert.get("condition") == "below" else "above"
            if condition == "above":
                hit = current_price >= target
            else:
                hit = current_price <= target

            if hit:
                total_triggered += 1
                # Una alerta solo se CONSUME si el aviso salio de verdad. Antes
                # se descartaba igual sin token o con el push fallado, asi que
                # el usuario perdia la alerta que configuro sin recibir nada.
                entregada = False
                if push_token:
                    # El aviso estaba escrito en espanol fijo: un usuario con la
                    # app en ingles, japones, coreano o arabe recibia en su
                    # telefono "supero" y "Precio actual". El idioma ya se
                    # guardaba en /api/push-token y no se usaba.
                    #
                    # El formato anterior era ",.4g", que ademas daba notacion
                    # cientifica: una alerta de PEPE avisaba "$1.23e-06".
                    lang_usuario = (_push_registry.get(user_id) or {}).get("lang", "en")
                    titulo_aviso, cuerpo_aviso = textos_alerta.texto_de_alerta(
                        lang_usuario, symbol, condition, target, current_price,
                    )
                    try:
                        res = await send_push_batch(
                            tokens=[push_token],
                            title=titulo_aviso,
                            body=cuerpo_aviso,
                            data={
                                "type": "price-alert",
                                "symbol": symbol,
                                "targetPrice": target,
                                "currentPrice": current_price,
                            },
                            channel_id="price-alerts",
                        )
                        # send_push_batch devuelve {"ok": False} ante un error
                        # de Expo, y ese valor no se miraba nunca.
                        entregada = bool(res.get("ok", True)) if isinstance(res, dict) else True
                    except Exception as e:
                        print(f"[alerts] push error for {user_id}: {e}")
                else:
                    print(f"[alerts] {user_id} sin push token: la alerta de {symbol} se conserva")

                if entregada:
                    consumidas.add(alert.get("id"))
                else:
                    # Se conserva para reintentar en la proxima pasada.
                    remaining.append(alert)
            else:
                remaining.append(alert)

        # Mientras se mandaba el push la persona pudo crear o borrar alertas. Se
        # parte de la lista de AHORA y se sacan las ya avisadas: guardar la que
        # se leyo al empezar le borraba la alerta recien creada.
        remaining = [a for a in _alerts_registry.get(user_id, []) if a.get("id") not in consumidas]
        _alerts_registry[user_id] = remaining
        if consumidas:   # al menos una alerta se disparó
            # Persiste el estado actualizado (sin las disparadas), solo el de
            # esta persona.
            await asyncio.to_thread(_save_alerts_de_usuario, user_id)
            # También actualiza el documento del usuario en Firestore
            # para que la app no re-sincronice alertas ya procesadas
            await asyncio.to_thread(_firestore_remove_triggered_alerts, user_id, remaining)

    return {"checked": total_checked, "triggered": total_triggered}


@app.post("/api/alerts/check")
async def manual_alert_check(x_scan_secret: Optional[str] = Header(default=None)):
    """
    Endpoint manual para revisar alertas (se puede llamar desde cron-job.org).
    Puede ejecutarse con más frecuencia que scan-signals (cada 5 min).
    """
    if not SCAN_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Scan disabled: SCAN_SECRET not configured on server",
        )
    if x_scan_secret != SCAN_SECRET:
        raise HTTPException(status_code=403, detail="Bad secret")
    prices = await precios_usdt()
    result = await check_and_send_price_alerts(prices)
    return {"ok": True, **result, "users_with_alerts": len(_alerts_registry)}


@app.post("/api/scan-signals")
async def scan_signals(x_scan_secret: Optional[str] = Header(default=None)):
    """
    Triggered by cron-job.org every 15 min.
    Devuelve 200 OK inmediatamente y corre el scan en background.
    Así nunca hace timeout en cron-job.org (límite 30s).
    """
    if not SCAN_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Scan disabled: SCAN_SECRET not configured on server",
        )
    if x_scan_secret != SCAN_SECRET:
        raise HTTPException(status_code=403, detail="Bad secret")

    async def _run_scan():
        # Se conserva SOLO para chequear las alertas de precio (cron cada 15 min).
        try:
            if any(_alerts_registry.values()):
                await check_and_send_price_alerts(await precios_usdt())

        except Exception as e:
            print(f"[cron] alert check error: {e}")
        # De paso, que las lecturas del dia nuevo ya esten hechas cuando alguien entre.
        await precalentar_regimenes()

    en_segundo_plano(_run_scan())
    return {"ok": True, "status": "alert check iniciado en background"}


@app.get("/api/status")
async def system_status():
    """
    Estado público del sistema — sin autenticación.
    Útil para verificar que el backend está vivo y los registros tienen datos.
    """
    import time as _t
    total_alerts = sum(len(v) for v in _alerts_registry.values())
    return {
        "status":          "ok",
        "ts":              int(_t.time()),
        "push_registry": {
            "total_users":     len(_push_registry),
        },
        "alerts": {
            "users_with_alerts": len(_alerts_registry),
            "total_active":      total_alerts,
        },
    }


