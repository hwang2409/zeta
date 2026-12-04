"""Search the web through Codex hosted search with DuckDuckGo fallback."""

from __future__ import annotations

import asyncio
import json
from html.parser import HTMLParser
from typing import Any, TypedDict
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

from ...codex import CodexLoginRequiredError
from ...core.abort import AbortSignal
from ...protocol.types import StructuredToolResult
from .._web_clients import SessionWebClients
from ..fetch import MAX_RESPONSE_BYTES, get_response, response_text
from ..registry import ToolRegistry, _success_result, text_block
from . import codex

DDG_HTML_ENDPOINT = "https://html.duckduckgo.com/html/"
DDG_LITE_ENDPOINT = "https://lite.duckduckgo.com/lite/"
DIAGNOSTIC_BODY_PREFIX_BYTES = 200
DDG_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DDG_BROWSER_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class WebsearchError(ValueError):
    """Base class for errors returned by the websearch providers."""


class SearchProviderChallengeError(WebsearchError):
    """The provider returned a homepage or challenge instead of search results."""


class SearchParserError(WebsearchError):
    """The provider response did not match a known result page."""


class SearchResult(TypedDict):
    title: str
    url: str
    snippet: str


_DDG_EMPTY_CONTAINER_CLASSES = frozenset({"no-results__container", "result__title"})
_DDG_EMPTY_MARKER_CLASSES = frozenset({"no-results"})
_DDG_EMPTY_MESSAGE_CLASSES = frozenset({"no-results__message"})
_DDG_SNIPPET_TAGS = frozenset({"a", "div"})
_DDG_LITE_SNIPPET_TAGS = frozenset({"a", "td"})
_DDG_HOMEPAGE_HOSTS = frozenset({"duckduckgo.com", "www.duckduckgo.com"})
_DDG_HOMEPAGE_PATHS = frozenset({"", "/"})


class _DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._title: tuple[str, list[str]] | None = None
        self._snippet: list[str] | None = None
        self._empty_container_depth = 0
        self._empty_marker_seen = False
        self._empty_message_depth = 0
        self._empty_heading_depth = 0
        self._empty_heading_text: list[str] = []
        self.saw_empty_state = False
        self.saw_homepage = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._empty_container_depth:
            self._empty_container_depth += 1
            if tag == "span" and attrs:
                cls = _attr_value(attrs, "class")
                if cls and set(cls.split()) == _DDG_EMPTY_MARKER_CLASSES:
                    self._empty_marker_seen = True
            elif tag == "div" and attrs:
                cls = _attr_value(attrs, "class")
                if cls and set(cls.split()) == _DDG_EMPTY_MESSAGE_CLASSES:
                    self._empty_message_depth = 1
                elif self._empty_message_depth:
                    self._empty_message_depth += 1
            elif self._empty_message_depth:
                self._empty_message_depth += 1
            if tag == "h1" and self._empty_message_depth:
                self._empty_heading_depth = 1
                self._empty_heading_text = []
            elif self._empty_heading_depth:
                self._empty_heading_depth += 1
            return
        if not attrs:
            return
        if tag == "a":
            cls = _attr_value(attrs, "class")
            if not cls:
                return
            classes = cls.split()
            if "result__a" in classes:
                href = _decode_result_url(_attr_value(attrs, "href") or "")
                self._title = (href, [])
            elif "result__snippet" in classes:
                self._snippet = []
        elif tag == "div":
            cls = _attr_value(attrs, "class")
            if not cls:
                return
            classes = set(cls.split())
            if classes == _DDG_EMPTY_CONTAINER_CLASSES:
                self._empty_container_depth = 1
            elif "result__snippet" in classes:
                self._snippet = []
        elif tag == "link":
            rel = _attr_value(attrs, "rel")
            if rel and "canonical" in rel.lower().split():
                self.saw_homepage = _is_ddg_homepage(_attr_value(attrs, "href") or "")
        elif tag == "body":
            cls = _attr_value(attrs, "class")
            if cls and "body--home" in cls.split():
                self.saw_homepage = True

    def handle_endtag(self, tag: str) -> None:
        if self._empty_heading_depth:
            self._empty_heading_depth -= 1
            if self._empty_heading_depth == 0:
                heading = " ".join("".join(self._empty_heading_text).split())
                self.saw_empty_state = self._empty_marker_seen and heading.startswith(
                    "No results found for "
                )
        if self._empty_message_depth:
            self._empty_message_depth -= 1
        if self._empty_container_depth:
            self._empty_container_depth -= 1
            return
        if tag == "a" and self._title is not None:
            href, title_parts = self._title
            title = "".join(title_parts).strip()
            if href and title:
                self.results.append({"title": title, "url": href, "snippet": ""})
            self._title = None
        elif tag in _DDG_SNIPPET_TAGS and self._snippet is not None:
            snippet = " ".join("".join(self._snippet).split())
            if self.results:
                self.results[-1]["snippet"] = snippet
            self._snippet = None

    def handle_data(self, data: str) -> None:
        if self._empty_heading_depth:
            self._empty_heading_text.append(data)
            return
        if self._title is not None:
            self._title[1].append(data)
        if self._snippet is not None:
            self._snippet.append(data)


def _attr_value(attrs: list[tuple[str, str | None]], name: str) -> str | None:
    for key, value in attrs:
        if key == name:
            return value
    return None


def _decode_result_url(raw_url: str) -> str:
    if raw_url.startswith("//"):
        raw_url = "https:" + raw_url
    parsed = urlsplit(raw_url)
    if parsed.path == "/l/":
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        raw_url = unquote(target)
    return raw_url


def _is_ddg_homepage(raw_url: str) -> bool:
    parsed = urlsplit(raw_url)
    return (
        parsed.hostname in _DDG_HOMEPAGE_HOSTS
        and parsed.path in _DDG_HOMEPAGE_PATHS
    )


def parse_search_results(body: str, *, max_results: int) -> list[SearchResult]:
    parser = _DuckDuckGoParser()
    parser.feed(body)
    parser.close()
    if parser.results or parser.saw_empty_state:
        return parser.results[:max_results]
    if parser.saw_homepage:
        raise SearchProviderChallengeError(
            "search provider served a no-results/challenge page"
        )
    raise SearchParserError("search backend failed: could not parse results")


class _DuckDuckGoLiteParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._title: tuple[str, list[str]] | None = None
        self._title_depth = 0
        self._snippet: list[str] | None = None
        self._snippet_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes: list[str] | None = None
        if attrs and tag in _DDG_LITE_SNIPPET_TAGS:
            cls = _attr_value(attrs, "class")
            if cls:
                classes = cls.split()
        if tag == "a" and classes is not None and "result-link" in classes:
            self._title = (_decode_result_url(_attr_value(attrs, "href") or ""), [])
            self._title_depth = 1
        elif self._title is not None:
            self._title_depth += 1
        if classes is not None and "result-snippet" in classes:
            self._snippet = []
            self._snippet_depth = 1
        elif self._snippet is not None:
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._title is not None:
            self._title_depth -= 1
            if self._title_depth == 0:
                href, title = self._title
                self.results.append(
                    {
                        "title": " ".join("".join(title).split()),
                        "url": href,
                        "snippet": "",
                    }
                )
                self._title = None
        if self._snippet is not None:
            self._snippet_depth -= 1
            if self._snippet_depth == 0:
                if self.results:
                    self.results[-1]["snippet"] = " ".join(
                        "".join(self._snippet).split()
                    )
                self._snippet = None

    def handle_data(self, data: str) -> None:
        if self._title is not None:
            self._title[1].append(data)
        if self._snippet is not None:
            self._snippet.append(data)


def parse_lite_search_results(body: str, *, max_results: int) -> list[SearchResult]:
    parser = _DuckDuckGoLiteParser()
    parser.feed(body)
    parser.close()
    if not parser.results:
        raise SearchParserError("search backend failed: could not parse lite results")
    return parser.results[:max_results]


async def _ddg_search(
    query: str, max_results: int, web_clients: SessionWebClients
) -> list[SearchResult]:
    response = await get_response(
        DDG_HTML_ENDPOINT,
        user_agent=DDG_BROWSER_USER_AGENT,
        max_bytes=MAX_RESPONSE_BYTES,
        method="POST",
        data={"q": query},
        headers=DDG_BROWSER_HEADERS,
        web_clients=web_clients,
    )
    try:
        return parse_search_results(response_text(response), max_results=max_results)
    except (SearchProviderChallengeError, SearchParserError) as primary_error:
        try:
            lite_response = await get_response(
                DDG_LITE_ENDPOINT,
                user_agent=DDG_BROWSER_USER_AGENT,
                max_bytes=MAX_RESPONSE_BYTES,
                method="POST",
                data={"q": query},
                headers=DDG_BROWSER_HEADERS,
                web_clients=web_clients,
            )
            return parse_lite_search_results(
                response_text(lite_response), max_results=max_results
            )
        except (SearchProviderChallengeError, SearchParserError):
            raise _with_response_diagnostics(primary_error, response) from primary_error


def _with_response_diagnostics(
    error: WebsearchError, response: httpx.Response
) -> WebsearchError:
    body_preview = response_text(response)[:DIAGNOSTIC_BODY_PREFIX_BYTES]
    body_preview = " ".join(body_preview.split())
    return type(error)(f"{error} (HTTP {response.status_code}, body: {body_preview!r})")


async def _websearch(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,
) -> StructuredToolResult:
    query = arguments["query"]
    max_results = arguments.get("max_results", 8)
    codex_reason: str | None = None
    try:
        context = registry.account_context
        account_kwargs = (
            await asyncio.to_thread(context.backend_kwargs, "codex")
            if context is not None
            else {}
        )
        hosted = await codex.search(
            query, abort_signal, web_clients=registry.web_clients, **account_kwargs
        )
    except CodexLoginRequiredError:
        hosted = None
    except Exception as exc:
        if abort_signal.aborted:
            raise
        codex_reason = str(exc)
        try:
            results = await _ddg_search(query, max_results, registry.web_clients)
        except Exception as ddg_exc:
            raise WebsearchError(
                f"Codex search failed: {codex_reason}; DuckDuckGo search failed: {ddg_exc}"
            ) from ddg_exc
        serialized = json.dumps(
            {
                "backend": "duckduckgo",
                "codex_failure": codex_reason,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        return _success_result(
            text_block(serialized),
            structured_content={
                "backend": "duckduckgo",
                "codex_failure": codex_reason,
                "results": results,
            },
        )
    if hosted is not None:
        answer = {
            "backend": "codex",
            "answer": hosted.answer,
            "sources": hosted.sources,
        }
        if hosted.sources_truncated:
            answer["sources_truncated"] = hosted.sources_truncated
        if hosted.sources_truncated_at_least:
            answer["sources_truncated_at_least"] = True
        if hosted.answer_truncated:
            answer["answer_truncated"] = True
        serialized_answer = hosted.answer
        if hosted.sources_truncated:
            omitted = f"{hosted.sources_truncated} more sources omitted"
            if hosted.sources_truncated_at_least:
                omitted = f"at least {omitted}"
            serialized_answer = f"({omitted})\n" + serialized_answer
        if hosted.answer_truncated:
            serialized_answer = "[answer truncated]\n" + serialized_answer
        serialized = json.dumps(
            {**answer, "answer": serialized_answer}, ensure_ascii=False, indent=2
        )
        return _success_result(
            text_block(serialized),
            structured_content=answer,
        )
    results = await _ddg_search(query, max_results, registry.web_clients)
    serialized = json.dumps(
        {"backend": "duckduckgo", "results": results},
        ensure_ascii=False,
        indent=2,
    )
    return _success_result(
        text_block(serialized),
        structured_content={"backend": "duckduckgo", "results": results},
    )


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "websearch",
        _websearch,
        binding="shared",
        approval_subject="query",
        description=(
            "Search the web using the available search backend. "
            "Network access requires approval."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "max_results": {"type": "integer", "minimum": 1},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )
