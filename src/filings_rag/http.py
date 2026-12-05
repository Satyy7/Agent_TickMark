"""Shared HTTP client factory. Uses the OS certificate store so requests work behind
TLS-inspecting proxies."""

import ssl
from typing import Any

import httpx
import truststore


def make_http_client(timeout_s: float = 60.0, **kwargs: Any) -> httpx.Client:
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return httpx.Client(verify=context, timeout=timeout_s, follow_redirects=True, **kwargs)
