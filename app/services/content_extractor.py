"""Article content extraction, URL normalization, SSRF protection, and HTML text cleaning.

Step 5 of 8: Safely validates URLs, pins DNS resolution to public IPs, enforces bounded
redirects and streaming size caps, and cleans HTML text for evidence analysis.
"""

import asyncio
import codecs
from dataclasses import dataclass
import ipaddress
import re
import socket
from typing import Any, Awaitable, Callable, Iterable, List, Optional, Set, Tuple, Union
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlsplit, urlunparse
import zlib

from bs4 import BeautifulSoup
import httpcore
import httpx

from app.config import settings

USER_AGENT = "FactFusionAI/0.1.0 (Evidence-Based Verification Research; +http://localhost:8000)"

ALLOWED_SCHEMES = frozenset({"http", "https"})
ALLOWED_PORTS = frozenset({80, 443})
ALLOWED_CONTENT_TYPES = frozenset({"text/html", "application/xhtml+xml"})
REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
SUPPORTED_ENCODINGS = frozenset({"identity", "gzip", "x-gzip", "deflate"})

PROHIBITED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "broadcasthost",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)

PROHIBITED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".intranet",
    ".corp",
    ".home",
    ".lan",
    ".home.arpa",
)

PROHIBITED_NETWORKS = (
    # IPv4 non-public, reserved, CGNAT, link-local, metadata, multicast
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT (RFC 6598) & Alibaba metadata 100.100.100.200
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local & AWS/GCP/Azure metadata 169.254.169.254
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.88.99.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("255.255.255.255/32"),
    # IPv6 non-public, loopback, mapped/compatible, NAT64, ULA, metadata, link-local
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("::/96"),  # Deprecated IPv4-compatible IPv6
    ipaddress.ip_network("::ffff:0:0/96"),  # IPv4-mapped IPv6
    ipaddress.ip_network("64:ff9b::/96"),  # NAT64 well-known prefix
    ipaddress.ip_network("64:ff9b:1::/48"),  # NAT64 local-use
    ipaddress.ip_network("100::/64"),
    ipaddress.ip_network("2001::/32"),  # Teredo
    ipaddress.ip_network("2001:2::/48"),
    ipaddress.ip_network("2001:db8::/32"),
    ipaddress.ip_network("fc00::/7"),  # ULA
    ipaddress.ip_network("fd00:ec2::/32"),  # AWS EC2 IPv6 metadata
    ipaddress.ip_network("fe80::/10"),  # Link-local
    ipaddress.ip_network("fec0::/10"),  # Deprecated site-local
    ipaddress.ip_network("ff00::/8"),  # Multicast
)

DNSResolver = Callable[[str, int], Union[List[str], Awaitable[List[str]]]]
IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


class SSRFValidationError(ValueError):
    """Raised when a URL, hostname, IP address, DNS result, or redirect fails SSRF validation."""


class _ResponseRejectedError(Exception):
    """Raised when a public response is rejected for non-HTML type or size limit overflow."""


@dataclass(frozen=True)
class ValidatedURL:
    """Validated public HTTP(S) URL metadata."""

    url: str
    scheme: str
    ascii_host: str
    port: int
    is_ip_literal: bool
    canonical_key: str


def is_public_ip(ip_obj: IPAddress) -> bool:
    """Return True strictly if ip_obj is a globally routable public unicast IP address."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.scope_id is not None:
            return False
        if ip_obj.ipv4_mapped is not None:
            return False
        if ip_obj.sixtofour is not None and not is_public_ip(ip_obj.sixtofour):
            return False
        if ip_obj.teredo is not None:
            return False

    if (
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return False

    return not any(ip_obj in network for network in PROHIBITED_NETWORKS)


def _is_canonical_ipv4(host: str) -> Optional[ipaddress.IPv4Address]:
    """Parse strict dotted-quad canonical IPv4 without leading zeros or shorthand."""
    try:
        ip_obj = ipaddress.IPv4Address(host)
    except ValueError:
        return None
    if str(ip_obj) != host:
        return None
    return ip_obj


def _is_alternative_ipv4(host: str) -> bool:
    """Detect obfuscated IPv4 forms (decimal integer, hex, octal, shorthand like 127.1)."""
    if _is_canonical_ipv4(host) is not None:
        return False
    try:
        socket.inet_aton(host)
        return True
    except OSError:
        pass

    labels = host.split(".")
    if labels and all(re.fullmatch(r"(?:0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)", lbl) for lbl in labels):
        return True
    return False


def validate_article_url(raw_url: str) -> ValidatedURL:
    """Strictly parse and validate an external article URL against SSRF vectors.

    Rejects non-HTTP(S) schemes, credentials/userinfo, malformed authorities, control
    characters, backslashes, non-80/443 ports, alternative IPv4 formats, localhost/internal
    hostnames, and all non-public IPv4/IPv6 ranges including metadata and CGNAT.
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise SSRFValidationError("URL must be a non-empty string.")

    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_url) or "\\" in raw_url:
        raise SSRFValidationError("URL contains forbidden control characters or backslashes.")

    candidate = raw_url.strip()
    if any(ch.isspace() for ch in candidate) or candidate.startswith("//"):
        raise SSRFValidationError("URL contains whitespace or protocol-relative ambiguity.")

    try:
        parsed = urlsplit(candidate)
    except ValueError as exc:
        raise SSRFValidationError(f"Malformed URL syntax: {exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise SSRFValidationError(f"Unsupported URL scheme: {parsed.scheme!r}")

    if not parsed.netloc:
        raise SSRFValidationError("URL is missing host authority.")

    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or ";" in parsed.netloc
        or "," in parsed.netloc
    ):
        raise SSRFValidationError("URL authority contains credentials or forbidden delimiters.")

    # Reject dangling empty port like 'http://example.com:/' or 'http://[::1]:/'
    netloc_tail = parsed.netloc.rsplit("]", 1)[-1] if "]" in parsed.netloc else parsed.netloc
    if netloc_tail.endswith(":"):
        raise SSRFValidationError("URL contains an empty port specifier.")

    try:
        parsed_port = parsed.port
    except ValueError as exc:
        raise SSRFValidationError(f"Invalid URL port: {exc}") from exc

    effective_port = parsed_port if parsed_port is not None else (443 if scheme == "https" else 80)
    if effective_port not in ALLOWED_PORTS:
        raise SSRFValidationError(f"Port {effective_port} is not permitted.")

    try:
        hx = httpx.URL(candidate)
    except httpx.InvalidURL as exc:
        raise SSRFValidationError(f"HTTPX rejected URL syntax: {exc}") from exc

    if hx.scheme not in ALLOWED_SCHEMES or hx.userinfo:
        raise SSRFValidationError("URL failed secondary parser verification.")

    hx_port = hx.port if hx.port is not None else (443 if hx.scheme == "https" else 80)
    if hx_port != effective_port:
        raise SSRFValidationError("URL parser mismatch on port.")

    if not parsed.hostname or not hx.raw_host:
        raise SSRFValidationError("URL hostname is empty.")

    if "%" in hx.host or "%" in parsed.netloc.split("]")[0]:
        raise SSRFValidationError("IPv6 zone identifiers or percent-encoded hosts are forbidden.")

    try:
        hx_ascii_host = hx.raw_host.decode("ascii").lower()
    except UnicodeDecodeError as exc:
        raise SSRFValidationError("Host encoding invalid.") from exc

    is_ipv6 = ":" in hx_ascii_host or "[" in parsed.netloc
    if is_ipv6:
        try:
            ipv6_obj = ipaddress.IPv6Address(hx_ascii_host)
        except ValueError as exc:
            raise SSRFValidationError(f"Invalid IPv6 host: {exc}") from exc
        if not is_public_ip(ipv6_obj):
            raise SSRFValidationError(f"Prohibited non-public IPv6 address: {ipv6_obj}")
        canonical_host = str(ipv6_obj)
        is_ip_literal = True
    else:
        try:
            split_ascii_host = parsed.hostname.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise SSRFValidationError(f"Invalid IDN hostname: {exc}") from exc

        if split_ascii_host != hx_ascii_host:
            raise SSRFValidationError("URL parser mismatch on hostname.")

        if ".." in split_ascii_host:
            raise SSRFValidationError("Malformed hostname with empty DNS label.")

        canonical_host = split_ascii_host.rstrip(".")
        if not canonical_host:
            raise SSRFValidationError("Hostname is empty after normalization.")

        if canonical_host in PROHIBITED_HOSTNAMES or any(
            canonical_host.endswith(suffix) for suffix in PROHIBITED_HOST_SUFFIXES
        ):
            raise SSRFValidationError(f"Prohibited local or internal hostname: {canonical_host}")

        if _is_alternative_ipv4(canonical_host):
            raise SSRFValidationError(f"Prohibited alternative IPv4 notation: {canonical_host}")

        ipv4_obj = _is_canonical_ipv4(canonical_host)
        if ipv4_obj is not None:
            if not is_public_ip(ipv4_obj):
                raise SSRFValidationError(f"Prohibited non-public IPv4 address: {ipv4_obj}")
            is_ip_literal = True
        else:
            labels = canonical_host.split(".")
            if len(labels) < 2 or any(not lbl for lbl in labels) or labels[-1].isdigit():
                raise SSRFValidationError(f"Invalid or non-public DNS hostname: {canonical_host}")
            is_ip_literal = False

    normalized_target = str(hx.copy_with(fragment=None))
    canonical_key = f"{hx.scheme}://{canonical_host}:{effective_port}{hx.raw_path.decode('ascii', errors='replace')}"
    return ValidatedURL(
        url=normalized_target,
        scheme=hx.scheme,
        ascii_host=canonical_host,
        port=effective_port,
        is_ip_literal=is_ip_literal,
        canonical_key=canonical_key,
    )


async def _default_dns_resolve(host: str, port: int) -> List[str]:
    """Resolve hostname via OS getaddrinfo on a worker thread and return deduplicated IP strings."""
    infos = await asyncio.to_thread(
        socket.getaddrinfo,
        host,
        port,
        socket.AF_UNSPEC,
        socket.SOCK_STREAM,
    )
    ips: List[str] = []
    for _family, _type, _proto, _canonname, sockaddr in infos:
        ip_str = sockaddr[0]
        if "%" in ip_str:
            ip_str = ip_str.split("%", 1)[0]
        if ip_str not in ips:
            ips.append(ip_str)
    return ips


async def resolve_and_validate_host(
    host: str,
    port: int,
    resolver: Optional[DNSResolver] = None,
) -> List[str]:
    """Resolve a host once and reject unless every returned IP is strictly public."""
    if port not in ALLOWED_PORTS:
        raise SSRFValidationError(f"Blocked connection to disallowed port {port}.")

    clean_host = host.strip().rstrip(".").lower()
    if not clean_host:
        raise SSRFValidationError("Empty host cannot be resolved.")

    if "%" in clean_host:
        raise SSRFValidationError("Zone IDs are prohibited.")

    # Direct IP literal check
    try:
        literal_ip = ipaddress.ip_address(clean_host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if isinstance(literal_ip, ipaddress.IPv4Address) and str(literal_ip) != clean_host:
            raise SSRFValidationError("Non-canonical IPv4 address rejected.")
        if not is_public_ip(literal_ip):
            raise SSRFValidationError(f"Prohibited IP address: {literal_ip}")
        return [str(literal_ip)]

    if clean_host in PROHIBITED_HOSTNAMES or any(
        clean_host.endswith(suffix) for suffix in PROHIBITED_HOST_SUFFIXES
    ):
        raise SSRFValidationError(f"Prohibited hostname: {clean_host}")

    if _is_alternative_ipv4(clean_host):
        raise SSRFValidationError(f"Prohibited alternative IPv4 notation: {clean_host}")

    active_resolver = resolver or _default_dns_resolve
    try:
        resolved = active_resolver(clean_host, port)
        if asyncio.iscoroutine(resolved) or isinstance(resolved, Awaitable):
            raw_ips = await resolved
        else:
            raw_ips = resolved
    except SSRFValidationError:
        raise
    except Exception as exc:
        raise SSRFValidationError(f"DNS resolution failed for {clean_host}: {exc}") from exc

    if not raw_ips:
        raise SSRFValidationError(f"DNS resolution returned no addresses for {clean_host}.")

    validated_ips: List[str] = []
    for ip_str in raw_ips:
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise SSRFValidationError(f"DNS returned invalid IP {ip_str!r}: {exc}") from exc
        if not is_public_ip(ip_obj):
            raise SSRFValidationError(
                f"DNS resolution for {clean_host} included prohibited non-public IP {ip_obj}."
            )
        normalized_ip = str(ip_obj)
        if normalized_ip not in validated_ips:
            validated_ips.append(normalized_ip)

    return validated_ips


class SSRFSafeNetworkBackend(httpcore.AsyncNetworkBackend):
    """Network backend that validates DNS once and pins TCP connections to validated public IPs."""

    def __init__(
        self,
        inner_backend: Optional[httpcore.AsyncNetworkBackend] = None,
        resolver: Optional[DNSResolver] = None,
    ) -> None:
        from httpcore._backends.auto import AutoBackend

        self._inner = inner_backend or AutoBackend()
        self._resolver = resolver

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options: Optional[Iterable[Any]] = None,
    ) -> httpcore.AsyncNetworkStream:
        """Resolve host once, validate all returned IPs, and connect directly to a pinned IP."""
        try:
            validated_ips = await resolve_and_validate_host(host, port, resolver=self._resolver)
        except SSRFValidationError as exc:
            raise httpcore.ConnectError(f"SSRF_BLOCKED: {exc}") from exc

        last_exc: Optional[Exception] = None
        for target_ip in validated_ips:
            try:
                return await self._inner.connect_tcp(
                    host=target_ip,
                    port=port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except Exception as exc:
                last_exc = exc

        if last_exc is not None:
            raise last_exc
        raise httpcore.ConnectError(f"SSRF_BLOCKED: No reachable validated IPs for {host}")

    async def connect_unix_socket(
        self,
        path: str,
        timeout: Optional[float] = None,
        socket_options: Optional[Iterable[Any]] = None,
    ) -> httpcore.AsyncNetworkStream:
        """Explicitly block Unix domain socket connections."""
        raise httpcore.ConnectError("SSRF_BLOCKED: Unix domain sockets are not permitted.")

    async def sleep(self, seconds: float) -> None:
        """Delegate async sleep to inner network backend."""
        await self._inner.sleep(seconds)


class SSRFSafeAsyncHTTPTransport(httpx.AsyncHTTPTransport):
    """HTTPX AsyncHTTPTransport enforcing DNS pinning, no proxy env trust, and no keepalive reuse."""

    def __init__(
        self,
        resolver: Optional[DNSResolver] = None,
        inner_backend: Optional[httpcore.AsyncNetworkBackend] = None,
        verify: Union[bool, str] = True,
    ) -> None:
        super().__init__(
            verify=verify,
            trust_env=False,
            http1=True,
            http2=False,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=0),
            proxy=None,
            retries=0,
        )
        ssl_ctx = httpx.create_ssl_context(verify=verify, trust_env=False)
        safe_backend = SSRFSafeNetworkBackend(inner_backend=inner_backend, resolver=resolver)
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_ctx,
            max_connections=10,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            retries=0,
            network_backend=safe_backend,
        )


def normalize_url(raw_url: str) -> str:
    """Normalize URL by stripping tracking parameters, fragments, and trailing slashes."""
    if not raw_url:
        return ""
    try:
        parsed = urlparse(raw_url.strip())
        query_params = parse_qs(parsed.query, keep_blank_values=False)
        cleaned_params = {
            k: v
            for k, v in query_params.items()
            if not k.startswith("utm_") and k not in ("fbclid", "gclid", "ref", "source")
        }
        clean_query = urlencode(cleaned_params, doseq=True)
        clean_path = parsed.path.rstrip("/") if parsed.path != "/" else "/"

        return urlunparse(
            (
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                clean_path,
                parsed.params,
                clean_query,
                "",
            )
        )
    except Exception:
        return raw_url.strip()


def clean_html_content(html: str) -> str:
    """Strip markup, scripts, styling, ads, and navigation elements from HTML text."""
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")

    for element in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg"]):
        element.decompose()

    article_tag = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", class_=re.compile(r"article|content|post", re.I))
    )
    target = article_tag if article_tag else soup.body or soup

    text_segments = []
    for tag in target.find_all(["p", "h1", "h2", "h3", "h4", "li"]):
        txt = tag.get_text(separator=" ", strip=True)
        if len(txt) > 20:
            text_segments.append(txt)

    if not text_segments:
        text = target.get_text(separator=" ", strip=True)
    else:
        text = "\n\n".join(text_segments)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_content_type(header_value: Optional[str]) -> str:
    """Extract normalized MIME type without parameters."""
    if not header_value:
        return ""
    return header_value.split(";", 1)[0].strip().lower()


def _resolve_encoding_mode(header_value: Optional[str]) -> str:
    """Validate and return single supported Content-Encoding token."""
    if not header_value:
        return "identity"
    tokens = [t.strip().lower() for t in header_value.split(",") if t.strip()]
    tokens = [t for t in tokens if t != "identity"]
    if not tokens:
        return "identity"
    if len(tokens) > 1 or tokens[0] not in SUPPORTED_ENCODINGS:
        raise _ResponseRejectedError(f"Unsupported or stacked Content-Encoding: {header_value!r}")
    return tokens[0]


def _decompress_bounded_chunk(
    chunk: bytes,
    encoding_mode: str,
    decompressor_state: dict,
    remaining_budget: int,
) -> bytes:
    """Decompress a stream chunk while enforcing a strict maximum output byte cap."""
    if encoding_mode == "identity":
        if len(chunk) > remaining_budget:
            raise _ResponseRejectedError("Response exceeded maximum allowed byte limit.")
        return chunk

    decompressor = decompressor_state.get("obj")
    if decompressor is None:
        wbits = (zlib.MAX_WBITS | 16) if encoding_mode in ("gzip", "x-gzip") else zlib.MAX_WBITS
        decompressor = zlib.decompressobj(wbits)
        decompressor_state["obj"] = decompressor

    try:
        out = decompressor.decompress(chunk, max_length=remaining_budget + 1)
    except zlib.error:
        if encoding_mode == "deflate" and not decompressor_state.get("tried_raw"):
            decompressor_state["tried_raw"] = True
            decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
            decompressor_state["obj"] = decompressor
            try:
                out = decompressor.decompress(chunk, max_length=remaining_budget + 1)
            except zlib.error as exc:
                raise _ResponseRejectedError(f"Corrupt deflate stream: {exc}") from exc
        else:
            raise _ResponseRejectedError("Corrupt compressed response stream.")

    if decompressor.unconsumed_tail or len(out) > remaining_budget:
        raise _ResponseRejectedError("Decompressed response exceeded maximum allowed byte limit.")
    return out


async def _read_bounded_html_body(resp: httpx.Response, max_bytes: int) -> str:
    """Verify HTML/XHTML Content-Type and stream response up to max_bytes raw and decompressed."""
    media_type = _parse_content_type(resp.headers.get("content-type"))
    if media_type not in ALLOWED_CONTENT_TYPES:
        raise _ResponseRejectedError(f"Unsupported Content-Type: {media_type!r}")

    content_length_hdr = resp.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            declared_len = int(content_length_hdr.strip())
        except ValueError as exc:
            raise _ResponseRejectedError("Invalid Content-Length header.") from exc
        if declared_len < 0 or declared_len > max_bytes:
            raise _ResponseRejectedError("Declared Content-Length exceeds size limit.")

    encoding_mode = _resolve_encoding_mode(resp.headers.get("content-encoding"))

    if hasattr(resp, "_content"):
        # Pre-buffered test mock response (httpx.Response(text=...) or Response(content=...))
        raw_bytes = resp._content
        if len(raw_bytes) > max_bytes:
            raise _ResponseRejectedError("Mock response content exceeds maximum byte limit.")
        body_bytes = raw_bytes
    else:
        raw_total = 0
        decompressed_total = 0
        chunks: List[bytes] = []
        decompressor_state: dict = {}

        async for raw_chunk in resp.aiter_raw(chunk_size=16384):
            raw_total += len(raw_chunk)
            if raw_total > max_bytes:
                raise _ResponseRejectedError("Raw response stream exceeded maximum byte limit.")

            remaining = max_bytes - decompressed_total
            decoded_chunk = _decompress_bounded_chunk(
                raw_chunk, encoding_mode, decompressor_state, remaining
            )
            decompressed_total += len(decoded_chunk)
            if decompressed_total > max_bytes:
                raise _ResponseRejectedError("Decompressed response exceeded maximum byte limit.")
            if decoded_chunk:
                chunks.append(decoded_chunk)

        decompressor = decompressor_state.get("obj")
        if decompressor is not None:
            remaining = max_bytes - decompressed_total
            try:
                tail = decompressor.flush(remaining + 1)
            except zlib.error as exc:
                raise _ResponseRejectedError(f"Compressed stream flush failed: {exc}") from exc
            decompressed_total += len(tail)
            if decompressed_total > max_bytes or decompressor.unconsumed_tail:
                raise _ResponseRejectedError("Decompressed stream tail exceeded maximum byte limit.")
            if tail:
                chunks.append(tail)

        body_bytes = b"".join(chunks)

    charset = resp.encoding or "utf-8"
    try:
        codecs.lookup(charset)
    except LookupError:
        charset = "utf-8"
    return body_bytes.decode(charset, errors="replace")


def _fallback_result(fallback_snippet: str) -> Tuple[str, str]:
    """Return existing safe snippet-only fallback or fetch_failed when no snippet exists."""
    if fallback_snippet and fallback_snippet.strip():
        return fallback_snippet.strip(), "snippet_only"
    return "", "fetch_failed"


async def extract_article_content(
    url: str,
    fallback_snippet: str = "",
    timeout_seconds: Optional[float] = None,
    http_client: Optional[httpx.AsyncClient] = None,
    max_bytes: Optional[int] = None,
    max_redirects: Optional[int] = None,
    dns_resolver: Optional[DNSResolver] = None,
) -> Tuple[str, str]:
    """Safely fetch HTML article text from a validated public URL or fall back cleanly.

    Args:
        url: Candidate article URL.
        fallback_snippet: Search snippet to return on non-SSRF content/network unavailability.
        timeout_seconds: Total wall-clock timeout across redirects and body download.
        http_client: Optional AsyncClient (must use SSRFSafeAsyncHTTPTransport or MockTransport).
        max_bytes: Maximum raw and decompressed response size in bytes (default from config: 2 MB).
        max_redirects: Maximum validated HTTP redirects allowed (default from config: 5).
        dns_resolver: Optional injectable DNS resolver for testing.

    Returns:
        Tuple of (clean_text, extraction_status) where status is 'success', 'snippet_only', or 'fetch_failed'.
    """
    effective_timeout = (
        timeout_seconds if timeout_seconds is not None else settings.article_fetch_timeout_seconds
    )
    effective_max_bytes = (
        max_bytes if max_bytes is not None else settings.article_max_response_bytes
    )
    effective_max_redirects = (
        max_redirects if max_redirects is not None else settings.article_max_redirects
    )

    try:
        current = validate_article_url(url)
    except SSRFValidationError:
        return "", "fetch_failed"

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
        "Accept-Encoding": "gzip, deflate",
    }

    owns_client = http_client is None
    if http_client is not None:
        transport = getattr(http_client, "_transport", None)
        is_mock_transport = isinstance(transport, httpx.MockTransport)
        is_safe_transport = isinstance(transport, SSRFSafeAsyncHTTPTransport)
        if not is_mock_transport and not is_safe_transport:
            # Fail closed when caller supplies an unpinned network transport
            return "", "fetch_failed"
        client = http_client
    else:
        is_mock_transport = False
        transport = SSRFSafeAsyncHTTPTransport(resolver=dns_resolver)
        client = httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    visited_keys: Set[str] = {current.canonical_key}
    loop = asyncio.get_running_loop()
    deadline = loop.time() + effective_timeout

    try:
        async with asyncio.timeout(effective_timeout):
            for redirect_hop in range(effective_max_redirects + 1):
                if is_mock_transport and dns_resolver is not None and not current.is_ip_literal:
                    await resolve_and_validate_host(
                        current.ascii_host, current.port, resolver=dns_resolver
                    )

                remaining_timeout = max(0.01, deadline - loop.time())
                async with client.stream(
                    "GET",
                    current.url,
                    headers=headers,
                    follow_redirects=False,
                    timeout=remaining_timeout,
                ) as resp:
                    if resp.status_code in REDIRECT_STATUS_CODES:
                        if redirect_hop >= effective_max_redirects:
                            return "", "fetch_failed"
                        location = resp.headers.get("location")
                        if not location:
                            return "", "fetch_failed"
                        next_raw_url = urljoin(current.url, location)
                        next_validated = validate_article_url(next_raw_url)
                        if next_validated.canonical_key in visited_keys:
                            return "", "fetch_failed"
                        visited_keys.add(next_validated.canonical_key)
                        current = next_validated
                        continue

                    if resp.status_code == 200:
                        html_text = await _read_bounded_html_body(resp, effective_max_bytes)
                        clean_text = clean_html_content(html_text)
                        if len(clean_text) >= 150:
                            return clean_text, "success"
                        return _fallback_result(fallback_snippet)

                    return _fallback_result(fallback_snippet)

        return "", "fetch_failed"
    except SSRFValidationError:
        return "", "fetch_failed"
    except httpx.ConnectError as exc:
        if "SSRF_BLOCKED" in str(exc):
            return "", "fetch_failed"
        return _fallback_result(fallback_snippet)
    except _ResponseRejectedError:
        return _fallback_result(fallback_snippet)
    except (TimeoutError, httpx.TimeoutException):
        return _fallback_result(fallback_snippet)
    except Exception:
        return _fallback_result(fallback_snippet)
    finally:
        if owns_client:
            await client.aclose()
