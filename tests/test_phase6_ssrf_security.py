"""Security tests for Phase 6 SSRF, DNS rebinding, redirect, and response protections.

Tests are 100% offline and deterministic using mocks, custom AsyncNetworkBackend fakes,
and streaming MockTransport fixtures without consuming network or API credits.
"""

import asyncio
import gzip
import io
from typing import Any, List
import zlib

import httpcore
import httpx
import pytest

from app.services.content_extractor import (
    SSRFSafeAsyncHTTPTransport,
    SSRFSafeNetworkBackend,
    SSRFValidationError,
    extract_article_content,
    resolve_and_validate_host,
    validate_article_url,
)
from app.services.embedding_service import embedding_service
from app.services.live_evidence_service import retrieve_live_evidence_for_plans
from app.schemas.plan_schemas import ClaimVerificationPlan


@pytest.fixture(autouse=True)
def enable_mock_embeddings():
    """Ensure fast deterministic mock embeddings for offline test isolation."""
    embedding_service.enable_mock_mode()
    yield
    embedding_service.disable_mock_mode()


@pytest.fixture
def anyio_backend():
    return "asyncio"


LONG_ARTICLE_BODY = (
    "<article>"
    "<h1>Reserve Bank Monetary Policy Review</h1>"
    "<p>The Monetary Policy Committee voted unanimously to maintain a calibrated stance "
    "to ensure inflation aligns durably with the medium-term target while supporting growth.</p>"
    "<p>Official macroeconomic projections remain grounded in verified domestic data.</p>"
    "</article>"
)


# ---------------------------------------------------------------------------
# 1. URL Validation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_url",
    [
        "https://example.com/news/article-1",
        "http://example.com/news/article-1",
        "HTTPS://EXAMPLE.COM:443/Path/To/Story",
        "HTTP://example.com:80/index.html",
        "https://medium.com/@author/fact-check-story",
        "https://தமிழ்.example.com/செய்தி/கட்டுரை?page=1",
        "https://www.dinamani.com/tamil-news/தமிழ்-செய்தி",
        "https://xn--rlcus7b3d.example.com/news",
        "https://93.184.216.34/article",
        "https://[2606:2800:220:1:248:1893:25c8:1946]/article",
    ],
)
def test_validate_article_url_accepts_public_urls(valid_url: str):
    """Verify legitimate public HTTP/HTTPS URLs including IDN and Tamil paths are accepted."""
    validated = validate_article_url(valid_url)
    assert validated.scheme in ("http", "https")
    assert validated.port in (80, 443)
    assert validated.ascii_host


@pytest.mark.parametrize(
    "blocked_url",
    [
        # Unsupported schemes
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "gopher://127.0.0.1:70/_INFO",
        "javascript:alert(1)",
        "data:text/html,<html>hello</html>",
        # Malformed & ambiguous formats
        "",
        "   ",
        "not-a-url",
        "//127.0.0.1/admin",
        "https:///missing-host",
        "https://example.com: /bad",
        "https://example.com:/empty-port",
        "https://example.com/line\nbreak",
        "https://example.com/null\x00byte",
        "http://trusted.com\\@127.0.0.1/",
        "https://example.com/path\\backslash",
        "https://example..com/empty-label",
        # Embedded credentials / userinfo
        "https://trusted.com@127.0.0.1/",
        "https://user:pass@example.com/article",
        "http://user:@example.com/article",
        # Localhost and internal DNS names/suffixes
        "http://localhost/admin",
        "http://localhost./admin",
        "http://sub.localhost/admin",
        "http://localhost.localdomain/admin",
        "http://service.local/status",
        "http://backend.internal/api",
        "http://db.localdomain/health",
        "http://app.corp/secret",
        "http://nas.home/files",
        "http://printer.lan/",
        "http://gateway.home.arpa/",
        "http://redis/keys",
        # IPv4 loopback, private, link-local, reserved
        "http://127.0.0.1/",
        "http://127.255.0.1/",
        "http://0.0.0.0/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://172.31.255.254/",
        "http://192.168.1.1/",
        "http://169.254.1.1/",
        "http://224.0.0.1/",
        "http://240.0.0.1/",
        "http://192.0.2.1/",
        "http://198.18.0.1/",
        # IPv6 loopback, private, link-local, mapped, NAT64, compatible
        "http://[::1]/",
        "http://[::]/",
        "http://[fc00::1]/",
        "http://[fd12:3456::1]/",
        "http://[fe80::1]/",
        "http://[fe80::1%eth0]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:7f00:1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://[::127.0.0.1]/",
        "http://[64:ff9b::127.0.0.1]/",
        "http://[2002:7f00:1::]/",
        # CGNAT & cloud metadata
        "http://100.64.0.1/",
        "http://100.127.255.254/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://metadata/computeMetadata/v1/",
        # Disallowed ports
        "https://example.com:8000/health",
        "https://example.com:8080/article",
        "https://example.com:8443/article",
        "http://example.com:22/",
        "http://example.com:6379/",
        "http://example.com:0/",
        # Alternative IPv4 obfuscations
        "http://127.1/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0177.0.0.1/",
        "http://0x7f.0.0.1/",
        "http://127.000.000.001/",
    ],
)
def test_validate_article_url_rejects_ssrf_and_malformed_urls(blocked_url: str):
    """Verify all prohibited schemes, IPs, ports, obfuscations, and local hosts raise SSRFValidationError."""
    with pytest.raises(SSRFValidationError):
        validate_article_url(blocked_url)


# ---------------------------------------------------------------------------
# 2. DNS Protection & Connection Pinning (TOCTOU / Rebinding) Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_dns_resolution_public_vs_prohibited():
    """Verify public DNS IPs pass, private/mixed/empty/failed DNS fail closed."""
    async def public_resolver(host: str, port: int) -> List[str]:
        return ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]

    ips = await resolve_and_validate_host("example.com", 443, resolver=public_resolver)
    assert ips == ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]

    async def private_resolver(host: str, port: int) -> List[str]:
        return ["10.0.0.5"]

    with pytest.raises(SSRFValidationError):
        await resolve_and_validate_host("internal.example.com", 80, resolver=private_resolver)

    async def mixed_resolver(host: str, port: int) -> List[str]:
        return ["93.184.216.34", "169.254.169.254"]

    with pytest.raises(SSRFValidationError):
        await resolve_and_validate_host("mixed.example.com", 443, resolver=mixed_resolver)

    async def failing_resolver(host: str, port: int) -> List[str]:
        raise OSError("DNS lookup failed")

    with pytest.raises(SSRFValidationError):
        await resolve_and_validate_host("nxdomain.example.com", 443, resolver=failing_resolver)

    async def empty_resolver(host: str, port: int) -> List[str]:
        return []

    with pytest.raises(SSRFValidationError):
        await resolve_and_validate_host("empty.example.com", 443, resolver=empty_resolver)

    # Verify extract_article_content handles DNS failure safely without MockTransport fallback leak
    text, status = await extract_article_content(
        "https://nxdomain.example.com/article",
        fallback_snippet="Fallback ignored on DNS block",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text="unreachable"))
        ),
        dns_resolver=failing_resolver,
    )
    assert status == "fetch_failed"
    assert text == ""


class _FakeNetworkStream(httpcore.AsyncNetworkStream):
    """Minimal in-memory HTTP/1.1 AsyncNetworkStream returning scripted bytes."""

    def __init__(self, response_bytes: bytes, sni_log: List[str]) -> None:
        self._buffer = response_bytes
        self._offset = 0
        self.written: List[bytes] = []
        self.closed = False
        self._sni_log = sni_log

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if self._offset >= len(self._buffer):
            return b""
        chunk = self._buffer[self._offset : self._offset + max_bytes]
        self._offset += len(chunk)
        return chunk

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.written.append(buffer)

    async def aclose(self) -> None:
        self.closed = True

    async def start_tls(
        self, ssl_context: Any, server_hostname: str | None = None, timeout: float | None = None
    ) -> httpcore.AsyncNetworkStream:
        if server_hostname is not None:
            self._sni_log.append(server_hostname)
        return self

    def get_extra_info(self, info: str) -> Any:
        if info == "ssl_object":
            return None
        return None


class _RecordingBackend(httpcore.AsyncNetworkBackend):
    """Fake inner backend recording the exact TCP host/port and TLS SNI passed by SSRFSafeNetworkBackend."""

    def __init__(self, html_body: str, redirect_to: str | None = None) -> None:
        self.connect_calls: List[tuple] = []
        self.sni_hostnames: List[str] = []
        self.streams: List[_FakeNetworkStream] = []
        self._html_body = html_body
        self._redirect_to = redirect_to

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        self.connect_calls.append((host, port))
        if self._redirect_to and len(self.connect_calls) == 1:
            raw_http = (
                b"HTTP/1.1 302 Found\r\n"
                + f"Location: {self._redirect_to}\r\nContent-Length: 0\r\n\r\n".encode("ascii")
            )
        else:
            payload = self._html_body.encode("utf-8")
            raw_http = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/html; charset=utf-8\r\n"
                + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                + payload
            )
        stream = _FakeNetworkStream(raw_http, self.sni_hostnames)
        self.streams.append(stream)
        return stream

    async def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options: Any = None):
        raise AssertionError("connect_unix_socket must never be invoked")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


@pytest.mark.anyio
async def test_dns_pinning_prevents_rebinding_and_preserves_host_header():
    """Verify TCP connects strictly to the validated IP with single DNS lookup and Host header preserved."""
    dns_calls: List[str] = []

    async def rebinding_resolver(host: str, port: int) -> List[str]:
        dns_calls.append(host)
        if len(dns_calls) == 1:
            return ["93.184.216.34"]
        # Second DNS resolution attempts to rebind to loopback
        return ["127.0.0.1"]

    backend = _RecordingBackend(f"<html><body>{LONG_ARTICLE_BODY}</body></html>")
    transport = SSRFSafeAsyncHTTPTransport(resolver=rebinding_resolver, inner_backend=backend)

    async with httpx.AsyncClient(transport=transport, follow_redirects=False, trust_env=False) as client:
        # First connection: resolves once, connects directly to pinned IP 93.184.216.34
        text, status = await extract_article_content(
            "https://rebind.example.com/story", http_client=client
        )
        assert status == "success"
        assert "Monetary Policy Committee" in text
        assert dns_calls == ["rebind.example.com"]
        assert backend.connect_calls == [("93.184.216.34", 443)]
        assert backend.sni_hostnames == ["rebind.example.com"]
        sent_http = b"".join(backend.streams[0].written)
        assert b"Host: rebind.example.com" in sent_http
        assert backend.streams[0].closed is True

        # Second connection: rebinding resolver returns 127.0.0.1 -> blocked before connect_tcp
        text2, status2 = await extract_article_content(
            "https://rebind.example.com/story", fallback_snippet="Should not use on SSRF", http_client=client
        )
        assert status2 == "fetch_failed"
        assert text2 == ""
        assert len(backend.connect_calls) == 1  # No TCP attempt to 127.0.0.1


@pytest.mark.anyio
async def test_redirect_revalidates_dns_and_blocks_internal_target():
    """Verify each redirect hop undergoes fresh DNS validation via SSRFSafeAsyncHTTPTransport."""
    async def hop_resolver(host: str, port: int) -> List[str]:
        if host == "public.example.com":
            return ["93.184.216.34"]
        if host == "evil-internal.example.com":
            return ["192.168.1.50"]
        return []

    backend = _RecordingBackend(
        f"<html><body>{LONG_ARTICLE_BODY}</body></html>",
        redirect_to="https://evil-internal.example.com/secret",
    )
    transport = SSRFSafeAsyncHTTPTransport(resolver=hop_resolver, inner_backend=backend)
    async with httpx.AsyncClient(transport=transport, follow_redirects=False, trust_env=False) as client:
        text, status = await extract_article_content(
            "https://public.example.com/article", http_client=client
        )

    assert status == "fetch_failed"
    assert text == ""
    assert backend.connect_calls == [("93.184.216.34", 443)]


@pytest.mark.anyio
async def test_owned_client_is_closed_reliably(monkeypatch):
    """Verify internally created AsyncClient is closed on both blocked and valid fetches."""
    close_calls = 0
    orig_aclose = httpx.AsyncClient.aclose

    async def tracked_aclose(self):
        nonlocal close_calls
        close_calls += 1
        return await orig_aclose(self)

    monkeypatch.setattr(httpx.AsyncClient, "aclose", tracked_aclose)

    async def fail_dns(host: str, port: int) -> List[str]:
        return ["127.0.0.1"]

    text, status = await extract_article_content(
        "https://blocked-by-dns.example.com/news", dns_resolver=fail_dns
    )
    assert status == "fetch_failed"
    assert text == ""
    assert close_calls == 1


@pytest.mark.anyio
async def test_unhardened_external_http_client_fails_closed():
    """Verify extract_article_content rejects standard unpinned AsyncHTTPTransport clients."""
    async with httpx.AsyncClient() as unpinned_client:
        text, status = await extract_article_content(
            "https://example.com/article", fallback_snippet="Safe snippet", http_client=unpinned_client
        )
    assert status == "fetch_failed"
    assert text == ""


# ---------------------------------------------------------------------------
# 3. Redirect Protection Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_redirect_legitimate_and_relative_locations():
    """Verify relative and public redirects succeed up to max_redirects=5."""
    hops_seen: List[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hops_seen.append(str(request.url))
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/step-1"})
        if request.url.path == "/step-1":
            return httpx.Response(301, headers={"Location": "https://cdn.example.com/final"})
        if request.url.host == "cdn.example.com" and request.url.path == "/final":
            return httpx.Response(
                200,
                text=f"<html><body>{LONG_ARTICLE_BODY}</body></html>",
                headers={"Content-Type": "text/html"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        text, status = await extract_article_content(
            "https://example.com/start", http_client=client
        )

    assert status == "success"
    assert "Monetary Policy Committee" in text
    assert hops_seen == [
        "https://example.com/start",
        "https://example.com/step-1",
        "https://cdn.example.com/final",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "malicious_location",
    [
        "http://127.0.0.1/secret",
        "http://localhost:8000/health",
        "http://10.0.0.5/internal",
        "http://169.254.169.254/latest/meta-data/",
        "https://example.com:8443/admin",
        "//127.0.0.1/pivot",
        "file:///etc/passwd",
    ],
)
async def test_redirect_to_prohibited_destination_blocked(malicious_location: str):
    """Verify public URLs redirecting to internal, metadata, or disallowed targets are blocked."""
    requested_urls: List[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.host == "public.example.com":
            return httpx.Response(302, headers={"Location": malicious_location})
        raise AssertionError(f"Blocked redirect destination was requested: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        text, status = await extract_article_content(
            "https://public.example.com/news",
            fallback_snippet="Fallback should not leak SSRF target",
            http_client=client,
        )

    assert status == "fetch_failed"
    assert text == ""
    assert requested_urls == ["https://public.example.com/news"]


@pytest.mark.anyio
async def test_redirect_loop_and_max_limit_enforced():
    """Verify redirect loops and chains exceeding 5 redirects fail safely."""
    async def loop_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/a":
            return httpx.Response(302, headers={"Location": "/b"})
        return httpx.Response(302, headers={"Location": "/a"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(loop_handler)) as client:
        text, status = await extract_article_content("https://example.com/a", http_client=client)
    assert status == "fetch_failed"
    assert text == ""

    async def chain_handler(request: httpx.Request) -> httpx.Response:
        step = int(request.url.path.strip("/") or "0")
        if step < 6:
            return httpx.Response(302, headers={"Location": f"/{step + 1}"})
        return httpx.Response(
            200,
            text=f"<html><body>{LONG_ARTICLE_BODY}</body></html>",
            headers={"Content-Type": "text/html"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(chain_handler)) as client:
        # 5 hops allowed (0 -> 1 -> 2 -> 3 -> 4 -> 5), 6th redirect rejected
        text_over, status_over = await extract_article_content(
            "https://example.com/0", max_redirects=5, http_client=client
        )
        assert status_over == "fetch_failed"
        assert text_over == ""

        # Exactly 5 redirects succeeds (1 -> 2 -> 3 -> 4 -> 5 -> 6)
        text_ok, status_ok = await extract_article_content(
            "https://example.com/1", max_redirects=5, http_client=client
        )
        assert status_ok == "success"
        assert "Monetary Policy Committee" in text_ok


# ---------------------------------------------------------------------------
# 4. Response Protection & Resource Consumption Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_content_type_allowlist_and_non_html_fallback():
    """Verify HTML and XHTML are extracted, while JSON and plain text fall back safely."""
    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/html":
            return httpx.Response(
                200,
                text=f"<html><body>{LONG_ARTICLE_BODY}</body></html>",
                headers={"Content-Type": "text/html; charset=utf-8"},
            )
        if path == "/xhtml":
            return httpx.Response(
                200,
                text=f"<html><body>{LONG_ARTICLE_BODY}</body></html>",
                headers={"Content-Type": "application/xhtml+xml"},
            )
        if path == "/json":
            return httpx.Response(
                200,
                text='{"secret": "internal-json-payload-' + "x" * 200 + '"}',
                headers={"Content-Type": "application/json"},
            )
        if path == "/plain":
            return httpx.Response(
                200,
                text=f"<html><body>{LONG_ARTICLE_BODY}</body></html>",
                headers={"Content-Type": "text/plain"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        html_text, html_status = await extract_article_content("https://example.com/html", http_client=client)
        xhtml_text, xhtml_status = await extract_article_content("https://example.com/xhtml", http_client=client)
        json_text, json_status = await extract_article_content(
            "https://example.com/json", fallback_snippet="Safe snippet", http_client=client
        )
        plain_text, plain_status = await extract_article_content(
            "https://example.com/plain", fallback_snippet="Safe snippet", http_client=client
        )

    assert html_status == "success"
    assert "Monetary Policy Committee" in html_text
    assert xhtml_status == "success"
    assert "Monetary Policy Committee" in xhtml_text
    assert json_status == "snippet_only"
    assert json_text == "Safe snippet"
    assert plain_status == "snippet_only"
    assert plain_text == "Safe snippet"


class _TrackedByteStream(httpx.AsyncByteStream):
    """Streaming response helper verifying aclose() is always invoked."""

    def __init__(self, chunks: List[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.anyio
async def test_streaming_size_limit_and_compression_bomb_protection():
    """Verify streaming byte caps and bounded gzip decompression abort oversized payloads and close streams."""
    streams_created: List[_TrackedByteStream] = []

    # 200 KB of repeated HTML compressed into < 1 KB gzip stream
    huge_html = b"<html><body><p>" + (b"A" * (200 * 1024)) + b"</p></body></html>"
    compressed_bomb = gzip.compress(huge_html)
    assert len(compressed_bomb) < 4096

    raw_huge = b"<html><body><p>" + (b"B" * (30 * 1024)) + b"</p></body></html>"

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/bomb":
            stream = _TrackedByteStream([compressed_bomb[i : i + 256] for i in range(0, len(compressed_bomb), 256)])
            streams_created.append(stream)
            return httpx.Response(
                200,
                stream=stream,
                headers={"Content-Type": "text/html", "Content-Encoding": "gzip"},
            )
        if request.url.path == "/oversized-raw":
            stream = _TrackedByteStream([raw_huge[i : i + 4096] for i in range(0, len(raw_huge), 4096)])
            streams_created.append(stream)
            return httpx.Response(200, stream=stream, headers={"Content-Type": "text/html"})
        if request.url.path == "/oversized-header":
            stream = _TrackedByteStream([b"<html><body>short</body></html>"])
            streams_created.append(stream)
            return httpx.Response(
                200,
                stream=stream,
                headers={"Content-Type": "text/html", "Content-Length": "999999999"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        bomb_text, bomb_status = await extract_article_content(
            "https://example.com/bomb",
            fallback_snippet="Safe fallback",
            max_bytes=8192,
            http_client=client,
        )
        raw_text, raw_status = await extract_article_content(
            "https://example.com/oversized-raw",
            fallback_snippet="Safe fallback",
            max_bytes=8192,
            http_client=client,
        )
        hdr_text, hdr_status = await extract_article_content(
            "https://example.com/oversized-header",
            fallback_snippet="Safe fallback",
            max_bytes=8192,
            http_client=client,
        )

    assert bomb_status == "snippet_only"
    assert bomb_text == "Safe fallback"
    assert raw_status == "snippet_only"
    assert raw_text == "Safe fallback"
    assert hdr_status == "snippet_only"
    assert hdr_text == "Safe fallback"
    assert len(streams_created) == 3
    assert all(s.closed for s in streams_created)


@pytest.mark.anyio
async def test_total_timeout_enforced_across_redirects():
    """Verify wall-clock timeout spans the entire redirect chain rather than resetting per hop."""
    async def slow_redirect_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.08)
        step = int(request.url.path.strip("/") or "0")
        if step < 4:
            return httpx.Response(302, headers={"Location": f"/{step + 1}"})
        return httpx.Response(
            200,
            text=f"<html><body>{LONG_ARTICLE_BODY}</body></html>",
            headers={"Content-Type": "text/html"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_redirect_handler)) as client:
        # 5 hops * 0.08s = 0.40s > 0.20s total timeout
        text, status = await extract_article_content(
            "https://example.com/0",
            fallback_snippet="Timeout fallback",
            timeout_seconds=0.20,
            http_client=client,
        )

    assert status == "snippet_only"
    assert text == "Timeout fallback"


@pytest.mark.anyio
async def test_live_evidence_pipeline_blocks_ssrf_url_from_search(monkeypatch):
    """Verify malicious internal URLs from search results never produce evidence documents."""
    monkeypatch.setattr("app.tools.tavily_client.settings.tavily_api_key", "mock_key")
    monkeypatch.setattr("app.tools.google_fact_check_client.settings.google_fact_check_api_key", "mock_key")

    plan = ClaimVerificationPlan(
        claim_id="claim_ssrf_1",
        claim_text="Test claim for SSRF filtering.",
        verification_objective="Ensure internal URLs are rejected.",
        live_search_queries=["test query"],
        historical_search_queries=[],
        preferred_source_categories=["established_news"],
        required_languages=["en"],
        planning_rationale="Security verification.",
    )

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "api.tavily.com" in url_str:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Internal Metadata",
                            "url": "http://169.254.169.254/latest/meta-data/",
                            "content": "Sensitive metadata should not be fetched.",
                            "source": "169.254.169.254",
                        },
                        {
                            "title": "Valid Public News",
                            "url": "https://example.com/valid-news",
                            "content": "Valid news snippet.",
                            "source": "example.com",
                        },
                    ]
                },
            )
        if "factchecktools.googleapis.com" in url_str:
            return httpx.Response(200, json={"claims": []})
        if "169.254.169.254" in url_str:
            raise AssertionError("Metadata endpoint must never be fetched")
        if "example.com/valid-news" in url_str:
            return httpx.Response(
                200,
                text=f"<html><body>{LONG_ARTICLE_BODY}</body></html>",
                headers={"Content-Type": "text/html"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
        payload = await retrieve_live_evidence_for_plans(
            plans=[plan], enable_article_fetching=True, http_client=client
        )

    docs = payload.claim_evidences[0].evidence_documents
    assert len(docs) == 1
    assert docs[0].original_url == "https://example.com/valid-news"
    assert docs[0].extraction_status == "success"
