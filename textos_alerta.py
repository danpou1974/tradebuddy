# -*- coding: utf-8 -*-
"""
textos_alerta.py
================
El texto de la notificacion de alerta de precio, en los 11 idiomas de la app.

EL PROBLEMA QUE RESUELVE
------------------------
El aviso estaba escrito en espanol fijo dentro de api_server.py:

    verb = "superó" if condition == "above" else "cayó bajo"
    body = f"{symbol} {verb} ${target}. Precio actual: ${current}"

O sea que un usuario con la app en ingles, japones, coreano o arabe recibia en
su telefono una notificacion que decia "superó" y "Precio actual". Es el mismo
defecto que ya se arreglo del lado de la app con los mensajes de validacion,
solo que este llega al telefono de la persona.

El backend ya sabe el idioma de cada usuario: /api/push-token lo guarda en
_push_registry[user_id]["lang"]. Solo no se estaba usando.

Vive en su propio archivo, sin FastAPI, para poder probarlo sin levantar el
servidor (test_textos_alerta.py).
"""

IDIOMAS = ("en", "es", "pt", "fr", "de", "it", "ru", "zh", "ja", "ko", "ar")

# "Alerta" / "subio por encima de" / "cayo por debajo de" / "Precio actual"
_TEXTOS = {
    "en": ("Alert", "rose above", "fell below", "Current price"),
    "es": ("Alerta", "superó", "cayó por debajo de", "Precio actual"),
    "pt": ("Alerta", "superou", "caiu abaixo de", "Preço atual"),
    "fr": ("Alerte", "a dépassé", "est descendu sous", "Prix actuel"),
    "de": ("Alarm", "stieg über", "fiel unter", "Aktueller Preis"),
    "it": ("Avviso", "ha superato", "è sceso sotto", "Prezzo attuale"),
    "ru": ("Оповещение", "превысил", "опустился ниже", "Текущая цена"),
    "zh": ("提醒", "已突破", "已跌破", "当前价格"),
    "ja": ("アラート", "が上回りました", "が下回りました", "現在価格"),
    "ko": ("알림", "돌파", "하락", "현재 가격"),
    "ar": ("تنبيه", "تجاوز", "انخفض دون", "السعر الحالي"),
}


def _idioma(lang):
    """Normaliza el codigo de idioma. 'es-AR' -> 'es'. Lo que no se conoce -> 'en'."""
    if not isinstance(lang, str):
        return "en"
    base = lang.strip().lower().replace("_", "-").split("-")[0]
    return base if base in _TEXTOS else "en"


def _monto(valor):
    """Formatea un precio. Devuelve None si el numero no sirve.

    targetPrice llega como float desde la app, y Pydantic acepta NaN e Infinity:
    formatearlos daria 'nan' o 'inf' en la notificacion del usuario.
    """
    try:
        f = float(valor)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):   # NaN o infinito
        return None

    # NUNCA notacion cientifica. El formato original era ",.4g", que para
    # 0.00000123 da "1.23e-06" y para 123456.789 da "1.235e+05": el usuario
    # recibia eso en la notificacion. Y hay monedas que cotizan de verdad en
    # millonesimas (PEPE, SHIB, BONK), asi que no es un caso raro.
    a = abs(f)
    if a >= 1000:
        texto = format(f, ",.2f")
    elif a >= 1:
        texto = format(f, ",.4f")
    elif a > 0:
        # Monedas chicas: suficientes decimales para que se vea el valor.
        texto = format(f, ".10f")
    else:
        return "0"
    # Sin ceros sobrantes al final, pero dejando al menos un decimal si lo tenia.
    if "." in texto:
        texto = texto.rstrip("0").rstrip(".")
    return texto or "0"


def texto_de_alerta(lang, symbol, condition, target, current):
    """Devuelve (titulo, cuerpo) ya traducidos.

    condition: 'above' o 'below'. Cualquier otra cosa se trata como 'above',
    igual que hace el comparador del servidor.
    """
    code = _idioma(lang)
    etiqueta, subio, bajo, precio_actual = _TEXTOS[code]

    arriba = condition != "below"
    flecha = "📈" if arriba else "📉"
    verbo = subio if arriba else bajo

    simbolo = str(symbol or "?")
    titulo = "%s %s: %s" % (flecha, etiqueta, simbolo)

    t = _monto(target)
    c = _monto(current)
    if t is None:
        # Sin un precio que mostrar, se avisa igual pero sin inventar un numero.
        return titulo, "%s %s" % (simbolo, verbo)
    if c is None:
        return titulo, "%s %s $%s" % (simbolo, verbo, t)

    # El japones y el coreano ponen el verbo despues del monto.
    if code in ("ja", "ko"):
        cuerpo = "%s $%s%s %s: $%s" % (simbolo, t, verbo, precio_actual, c)
    else:
        cuerpo = "%s %s $%s. %s: $%s" % (simbolo, verbo, t, precio_actual, c)
    return titulo, cuerpo
