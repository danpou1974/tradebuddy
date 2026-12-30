"""
regime_auth.py
==============
Autenticación y cuotas de /api/regime.

Vive en su propio módulo, SIN dependencias de FastAPI ni pandas, para que se
pueda testear sin levantar el servidor y sin instalar nada (ver
test_regime_auth.py, que corre con el unittest de la librería estándar).

CONTEXTO DE LA DECISIÓN MÁS IMPORTANTE DE ACÁ
---------------------------------------------
La llave arranca OPCIONAL (REGIME_REQUIRE_KEY=false) a propósito.

La app que Apple está revisando ahora mismo llama a /api/regime SIN ningún
header. Si se exigiera la llave hoy, Buddy Vision —la función principal de la
app— se caería al fallback local justo durante la revisión, en silencio, porque
el cliente atrapa el error y sigue. Sería dispararse en el pie.

Entonces:
  1. Hoy: el endpoint sigue abierto para la app, limitado por IP como siempre.
     Un cliente CON llave válida obtiene su propia cuota, más alta.
  2. El día que haya una versión de la app publicada que mande la llave, se
     pone REGIME_REQUIRE_KEY=true en Render y el endpoint se cierra. No hace
     falta tocar código ni volver a desplegar: es solo la variable de entorno.

LÍMITE HONESTO DE ESTE ESQUEMA
------------------------------
Una llave que viaja dentro del binario de una app móvil se puede extraer. No
hay forma de evitarlo sin un backend de sesiones por usuario. Lo que la llave
sí da, y es útil:
  - al bot, una cuota propia y predecible, que no pelea con los usuarios de la
    app que estén detrás del mismo NAT;
  - la posibilidad de REVOCAR un cliente puntual sin afectar a los demás;
  - la posibilidad de cerrar el endpoint del todo más adelante.
Para el camino de la app, la protección real sigue siendo el rate limit.
"""

import hashlib
import os
import secrets
import time
from typing import Dict, List, NamedTuple, Optional, Set

# Cuotas por minuto.
LIMIT_ANONYMOUS = 60    # abrir la app pide seis monedas; entrenar ya va en fila de a uno
LIMIT_KEYED = 120       # un cliente identificado puede pedir varios símbolos
WINDOW_SEC = 60

KEY_PREFIX = "tbk_"     # para reconocer una llave de TradeBuddy de un pegote


class Decision(NamedTuple):
    """Resultado de autorizar un pedido. El servidor traduce esto a HTTP."""
    allowed: bool
    status: int          # 0 cuando allowed=True
    detail: str
    bucket: str          # identidad para el rate limit
    limit: int           # cuota por minuto que le corresponde
    keyed: bool          # vino con llave válida


# ─── Configuración desde el entorno ──────────────────────────────────────────
def load_keys(raw: Optional[str] = None) -> Set[str]:
    """Lee REGIME_API_KEYS: varias llaves separadas por coma."""
    if raw is None:
        raw = os.getenv("REGIME_API_KEYS", "")
    return {k.strip() for k in raw.split(",") if k.strip()}


def require_key(raw: Optional[str] = None) -> bool:
    """Lee REGIME_REQUIRE_KEY. Por defecto False: ver la nota de arriba."""
    if raw is None:
        raw = os.getenv("REGIME_REQUIRE_KEY", "false")
    return str(raw).strip().lower() in ("1", "true", "yes", "si", "sí")


# ─── Validación de la llave ──────────────────────────────────────────────────
def is_valid_key(api_key: Optional[str], keys: Set[str]) -> bool:
    """
    Comparación en tiempo constante, para no filtrar la llave por el tiempo que
    tarda en comparar. Con `api_key in keys` el tiempo depende de cuántos
    caracteres coinciden.
    """
    if not api_key or not keys:
        return False
    return any(secrets.compare_digest(api_key, k) for k in keys)


def key_fingerprint(api_key: str) -> str:
    """
    Identificador corto y estable de una llave, para usar en el rate limit y en
    los logs. Nunca se registra la llave en crudo.
    """
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def generate_key() -> str:
    """Genera una llave nueva. `python regime_auth.py` la imprime."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


# ─── Rate limit con ventana deslizante ───────────────────────────────────────
def ip_confiable(encabezado_reenviado, ip_directa, ip_segun_cloudflare=None):
    """Cual de las IP de un pedido proxeado es la que NO controla el cliente.

    Detras de un proxy (Render), la IP que el servidor ve directamente es la del
    proxy: la misma para todos los usuarios. Usarla como clave de rate limit
    convierte el limite en un balde compartido por todo el mundo, o sea un boton
    de apagado: un atacante con una sola IP agota la cuota y el resto de los
    usuarios recibe 429.

    Primero, CF-Connecting-IP. Render tiene Cloudflare adelante, que pone ahi la
    IP real y no deja que la elija el cliente: probado el 2026-12-28 contra el
    servidor en vivo, un pedido con ese encabezado inventado recibe un 403 de
    Cloudflare y no llega.

    Si no esta (en local, o si algun dia cambia el proxy), X-Forwarded-For. En
    Render NO alcanza solo: su proxy agrega una IP propia al final, asi que el
    ultimo elemento puede ser el de un proxy que comparten muchos usuarios.

    Se toma el ULTIMO elemento de X-Forwarded-For a proposito. Cada proxy AGREGA
    al final la IP que efectivamente vio. Si el cliente manda un encabezado
    inventado, queda adelante y la IP real detras; tomar el primero dejaria que
    cualquiera se invente una IP por pedido y evada el limite por completo. El
    ultimo es el unico valor que el cliente no puede elegir.
    """
    if ip_segun_cloudflare and ip_segun_cloudflare.strip():
        return ip_segun_cloudflare.strip()
    if encabezado_reenviado:
        partes = [p.strip() for p in encabezado_reenviado.split(",") if p.strip()]
        if partes:
            return partes[-1]
    return ip_directa or "unknown"


class RateLimiter:
    """
    Mismo mecanismo que ya usaban el chat y el regime, pero con la cuota por
    pedido en vez de fija, para poder darle una distinta a cada tipo de cliente.

    Es en memoria: si Render reinicia el proceso, los contadores arrancan de
    cero. Para este uso alcanza; un límite compartido entre instancias
    necesitaría Redis.
    """

    def __init__(self, window_sec: int = WINDOW_SEC):
        self.window_sec = window_sec
        self._buckets: Dict[str, List[float]] = {}

    def allow(self, bucket_id: str, limit: int, now: Optional[float] = None) -> bool:
        if now is None:
            now = time.time()
        bucket = [t for t in self._buckets.get(bucket_id, []) if now - t < self.window_sec]
        if len(bucket) >= limit:
            self._buckets[bucket_id] = bucket   # guardamos la purga igual
            return False
        bucket.append(now)
        self._buckets[bucket_id] = bucket
        return True

    def usage(self, bucket_id: str, now: Optional[float] = None) -> int:
        if now is None:
            now = time.time()
        return len([t for t in self._buckets.get(bucket_id, []) if now - t < self.window_sec])


# ─── Decisión de autorización ────────────────────────────────────────────────
def authorize(
    api_key: Optional[str],
    client_ip: str,
    keys: Set[str],
    must_have_key: bool,
    limiter: RateLimiter,
    now: Optional[float] = None,
) -> Decision:
    """
    Decide si el pedido pasa. No lanza excepciones: devuelve una Decision y el
    servidor la traduce a HTTP. Así se puede testear sin FastAPI.
    """
    keyed = is_valid_key(api_key, keys)

    # Una llave presente pero inválida se rechaza SIEMPRE, incluso con el
    # endpoint abierto: mandar una llave equivocada es un error del cliente,
    # no un visitante anónimo, y conviene que se entere rápido.
    if api_key and not keyed:
        return Decision(False, 403, "Invalid API key", f"ip:{client_ip}", LIMIT_ANONYMOUS, False)

    if must_have_key and not keyed:
        return Decision(False, 401, "API key required", f"ip:{client_ip}", LIMIT_ANONYMOUS, False)

    if keyed:
        bucket, limit = f"key:{key_fingerprint(api_key)}", LIMIT_KEYED
    else:
        bucket, limit = f"ip:{client_ip}", LIMIT_ANONYMOUS

    if not limiter.allow(bucket, limit, now=now):
        return Decision(
            False, 429, "Too many requests. Please wait a moment.", bucket, limit, keyed
        )

    return Decision(True, 0, "", bucket, limit, keyed)


if __name__ == "__main__":
    print(generate_key())
