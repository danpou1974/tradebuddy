"""
expo_push.py
============
Thin wrapper around Expo's Push Notification API (free, no key).
https://docs.expo.dev/push-notifications/sending-notifications/
"""

from __future__ import annotations
from typing import List, Dict, Optional
import httpx

EXPO_PUSH_URL = "https://exp.host/--/api/v2/push/send"


async def send_push_batch(
    tokens: List[str],
    title: str,
    body: str,
    data: Optional[Dict] = None,
    sound: str = "default",
    priority: str = "high",
    channel_id: str = "price-alerts",
) -> Dict:
    """
    Send the same notification to many Expo tokens at once.
    Tokens must look like "ExponentPushToken[xxxxxxxxxxx]".
    """
    # Filter valid-looking tokens
    valid = [t for t in tokens if isinstance(t, str) and t.startswith("ExponentPushToken")]
    if not valid:
        return {"ok": False, "error": "no valid tokens", "sent": 0}

    messages = [
        {
            "to": t,
            "title": title,
            "body": body,
            "data": data or {},
            "sound": sound,
            "priority": priority,
            "channelId": channel_id,
        }
        for t in valid
    ]

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                EXPO_PUSH_URL,
                headers={
                    "Accept": "application/json",
                    "Accept-Encoding": "gzip, deflate",
                    "Content-Type": "application/json",
                },
                json=messages,
            )
        # Expo contesta 200 aunque no haya podido entregar: el resultado de cada
        # aviso viene adentro. Mirando solo el 200, la alerta se borraba igual.
        tickets = (resp.json().get("data") or []) if resp.status_code == 200 else []
        entregados = sum(1 for t in tickets if t.get("status") == "ok")
        if entregados < len(valid):
            print(f"[push] {entregados} de {len(valid)}: {resp.status_code} {resp.text[:300]}")
        return {"ok": entregados > 0, "status": resp.status_code, "sent": entregados}
    except Exception as e:
        return {"ok": False, "error": str(e), "sent": 0}
