"""Fetch URL + HTML to text with SSRF protection."""

import ipaddress
import socket
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from app.services.ingest.parsers.base import BaseParser

_BLOCKED_SCHEMES = frozenset({"file", "ftp", "gopher", "data", "javascript"})

_PRIVATE_RANGES = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
]


def _is_private_ip(host: str) -> bool:
    """Check if a hostname resolves to a private/internal IP."""
    try:
        addr = ipaddress.ip_address(host)
        return any(addr in net for net in _PRIVATE_RANGES) or addr.is_loopback or addr.is_link_local
    except ValueError:
        pass
    try:
        for _, _, _, _, sockaddr in socket.getaddrinfo(host, None, socket.AF_UNSPEC, socket.SOCK_STREAM):
            ip = sockaddr[0]
            addr = ipaddress.ip_address(ip)
            if any(addr in net for net in _PRIVATE_RANGES) or addr.is_loopback or addr.is_link_local:
                return True
    except socket.gaierror:
        return True
    return False


def validate_url(source: str) -> bool:
    """Validate URL against SSRF: only http/https, no internal IPs."""
    try:
        parsed = urlparse(source)
    except ValueError:
        return False

    if not parsed.scheme or not parsed.hostname:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if parsed.scheme.lower() in _BLOCKED_SCHEMES:
        return False
    if _is_private_ip(parsed.hostname):
        return False
    return True


class URLParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if not source.startswith(("http://", "https://")):
            return ""
        if not validate_url(source):
            raise ValueError(f"URL blocked by SSRF policy: {source}")
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, max_redirects=5) as client:
            resp = await client.get(source)
            resp.raise_for_status()
            text = resp.text
        soup = BeautifulSoup(text, "html.parser")
        return soup.get_text(separator="\n", strip=True)
