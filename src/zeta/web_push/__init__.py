"""Web Push for the hosted web app: a phone or desktop alert with no tab open.

``store`` owns ``run/web-push*`` (subscriptions, VAPID key, attention watermark),
``crypto`` the RFC 8291/8292 message and header, ``sender`` presence and delivery.
"""

from .sender import WebPush
from .store import KINDS, WebPushError, WebPushStore

__all__ = ["KINDS", "WebPush", "WebPushError", "WebPushStore"]
