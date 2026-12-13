"""
identidad.py
============
Decide si un pedido puede tocar los datos del usuario que dice ser.

El problema que resuelve: tres rutas trataban el `user_id` del cuerpo como si
fuera la identidad del que pide, sin verificar nada. Con el uid de alguien se
podía leer su lista de alertas (qué vigila y a qué precio: su perfil
financiero), reemplazarla por una vacía para que dejara de recibir avisos, y
registrar un token de notificaciones propio bajo su uid para que los avisos de
esa persona llegaran a otro teléfono.

Es el mismo patrón que ya se cerró dos veces en este backend —el campo `vip` y
después el `email`— aplicado esta vez a la identidad entera.

La decisión vive acá, sin FastAPI ni firebase_admin, para poder probarla sin
levantar el servidor ni tener credenciales (test_identidad.py). api_server.py
solo pone los dos datos: qué uid trae el token verificado, y qué user_id pide
el cuerpo.

ACTIVACIÓN GRADUAL, a propósito
-------------------------------
La app que Apple está revisando NO manda token. Si el servidor lo exigiera hoy,
las alertas de esos usuarios dejarían de funcionar en silencio.

Por eso hay dos modos, y el permisivo es el de por defecto:

  permisivo (hoy)  sin token          -> pasa, y se registra
                   token válido y coincide  -> pasa
                   token válido y NO coincide -> SE RECHAZA IGUAL
                   token inválido     -> se rechaza

  estricto         sin token          -> se rechaza
                   (el resto, igual)

Lo importante del modo permisivo: un token válido que pide por OTRO uid se
rechaza siempre, en los dos modos. Eso no puede ser un cliente viejo, porque un
cliente viejo no manda token: solo puede ser alguien usando su propia sesión
para tocar los datos de otra persona.

Para cerrarlo del todo cuando haya una versión publicada que mande el token:
poner REQUIRE_USER_AUTH=true en las variables de Render. No hace falta tocar
código.
"""

import os
from typing import NamedTuple, Optional


class Decision(NamedTuple):
    """Resultado. El servidor lo traduce a HTTP."""
    allowed: bool
    status: int          # 0 cuando allowed=True
    detail: str
    verificado: bool     # vino con un token válido que coincide
    motivo: str          # para el registro del servidor, no para el cliente


def require_user_auth(raw: Optional[str] = None) -> bool:
    """¿Se exige token? Por defecto NO, para no romper la app en revisión."""
    valor = os.environ.get("REQUIRE_USER_AUTH", "") if raw is None else raw
    return str(valor).strip().lower() in ("1", "true", "yes", "on")


def autorizar(
    uid_del_token: Optional[str],
    hubo_token: bool,
    token_valido: bool,
    user_id_pedido: Optional[str],
    exigir: bool,
) -> Decision:
    """
    uid_del_token : el uid que trae el token ya verificado, o None
    hubo_token    : si el pedido traía encabezado Authorization
    token_valido  : si ese token se pudo verificar
    user_id_pedido: el user_id que viene en el cuerpo o en la ruta
    exigir        : modo estricto (REQUIRE_USER_AUTH)
    """
    pedido = (user_id_pedido or "").strip()
    if not pedido:
        return Decision(False, 400, "user_id required", False, "sin user_id")

    # Un token que no se pudo verificar es un intento fallido, no un cliente
    # viejo: el que no tiene token no manda encabezado.
    if hubo_token and not token_valido:
        return Decision(False, 401, "Invalid authentication token", False, "token invalido")

    if hubo_token and token_valido:
        if uid_del_token == pedido:
            return Decision(True, 0, "", True, "verificado")
        # ESTO SE RECHAZA EN LOS DOS MODOS. No puede ser un cliente viejo
        # (no mandaría token): es una sesión real pidiendo por otra persona.
        return Decision(
            False, 403,
            "Token does not match the requested user",
            False,
            "uid del token (%s) != user_id pedido (%s)" % (uid_del_token, pedido),
        )

    # Sin token.
    if exigir:
        return Decision(False, 401, "Authentication required", False, "falta token y se exige")
    return Decision(True, 0, "", False, "sin token, modo permisivo")
