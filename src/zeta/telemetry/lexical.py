"""One monotonic, fixed-state lexical owner for canonical v2 scalar suppression.

All lexical policy lives here. State moves at most once from SAFE_POSSIBLE to
SUPPRESS and never returns. No detector retains scalar text, occurrence lists,
intervals, coordinates, or growing prefixes.
"""

from __future__ import annotations

import codecs
from collections import deque
from enum import StrEnum

REDACTED_SECRET = "[secret omitted]"

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_ASCII_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_ASCII_DIGITS = frozenset("0123456789")
_SCHEME_TAIL = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-")
_AUTH_CRED = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._~+/=-")
_AWS_BODY = frozenset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_TOKEN_BODY = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
_SLACK_BODY = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")
_IPV6_CHARS = frozenset("0123456789abcdefABCDEF:.")
_URL_TERMINATORS = frozenset("<>\"'")

_SENSITIVE_KEYWORDS = (
    "auth",
    "bearer",
    "credential",
    "cookie",
    "token",
    "password",
    "passwd",
    "secret",
    "privatekey",
    "apikey",
    "accesskey",
    "sessionkey",
    "clientkey",
    "sshkey",
    "envkey",
    "header",
)

_MAX_QUERY_FIELDS = 100_000


class LexicalDecision(StrEnum):
    EMIT = "EMIT"
    SUPPRESS = "SUPPRESS"


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _build_ac_dfa(words: tuple[str, ...]) -> tuple[tuple[dict[str, int], ...], tuple[bool, ...]]:
    """Build a small deterministic Aho-Corasick automaton over lowercase ASCII letters."""
    goto: list[dict[str, int]] = [{}]
    out: list[bool] = [False]
    for word in words:
        state = 0
        for ch in word:
            nxt = goto[state].get(ch)
            if nxt is None:
                nxt = len(goto)
                goto[state][ch] = nxt
                goto.append({})
                out.append(False)
            state = nxt
        out[state] = True
    fail = [0] * len(goto)
    queue: deque[int] = deque(goto[0].values())
    while queue:
        state = queue.popleft()
        for ch, nxt in goto[state].items():
            queue.append(nxt)
            f = fail[state]
            while f and ch not in goto[f]:
                f = fail[f]
            fail[nxt] = goto[f].get(ch, 0)
            if out[fail[nxt]]:
                out[nxt] = True
    alphabet = sorted({ch for word in words for ch in word})
    dfa: list[dict[str, int]] = []
    for state in range(len(goto)):
        row: dict[str, int] = {}
        for ch in alphabet:
            s = state
            while s and ch not in goto[s]:
                s = fail[s]
            nxt = goto[s].get(ch, 0)
            if nxt:
                row[ch] = nxt
        dfa.append(row)
    return tuple(dfa), tuple(out)


def _build_prefix_trie(words: tuple[str, ...]) -> tuple[tuple[dict[str, int], ...], tuple[bool, ...]]:
    """Build a deterministic anchored prefix trie (state 0 = idle)."""
    goto: list[dict[str, int]] = [{}]
    accept: list[bool] = [False]
    for word in words:
        state = 0
        for ch in word:
            nxt = goto[state].get(ch)
            if nxt is None:
                nxt = len(goto)
                goto[state][ch] = nxt
                goto.append({})
                accept.append(False)
            state = nxt
        accept[state] = True
    return tuple(goto), tuple(accept)


def _kmp_prefix(pattern: str) -> tuple[int, ...]:
    table = [0] * len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j > 0 and pattern[i] != pattern[j]:
            j = table[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        table[i] = j
    return tuple(table)


_SENSITIVE_DFA, _SENSITIVE_OUT = _build_ac_dfa(_SENSITIVE_KEYWORDS)
_AUTH_TRIE, _AUTH_ACCEPT = _build_prefix_trie(("basic", "bearer"))
_SPACE_KEY_TRIE, _SPACE_KEY_ACCEPT = _build_prefix_trie(("api key", "access token"))
_AWS_TRIE, _AWS_ACCEPT = _build_prefix_trie(("AKIA", "ASIA"))
_SLACK_PREFIXES = (
    "xoxa-",
    "xoxb-",
    "xoxc-",
    "xoxp-",
    "xoxr-",
    "xoxs-",
    "xapp-",
    "xoxe-",
    "xoxe.xoxb-",
    "xoxe.xoxp-",
)
_SLACK_TRIE, _SLACK_ACCEPT = _build_prefix_trie(_SLACK_PREFIXES)
# Also allow restarting a standalone xox[abcprs]/xoxe/xapp prefix right after "xoxe."
# when the char after "xoxe.xox" is c/r/s/e or after "xoxe.x" is 'a'.
_SLACK_RESTART_AFTER_DOT: dict[int, int] = {}
_PEM_BEGIN = "-----begin "
_PEM_END_LABEL = "private key"
_PEM_END_KMP = _kmp_prefix(_PEM_END_LABEL)


def _init_slack_restarts() -> None:
    """Wire fallback transitions for ``xoxe.<other-slack-prefix>`` inside ``_SLACK_TRIE``."""
    # Map states reached along "xoxe.x", "xoxe.xo", "xoxe.xox" to the root "x", "xo", "xox" states.
    def walk(prefix: str) -> int:
        s = 0
        for ch in prefix:
            s = _SLACK_TRIE[s][ch]
        return s

    for tail in ("x", "xo", "xox"):
        _SLACK_RESTART_AFTER_DOT[walk("xoxe." + tail)] = walk(tail)


_init_slack_restarts()


class SensitiveNameMatcher:
    """Streaming fixed-state equivalent of ``_sensitive(key)``."""

    __slots__ = ("_pct_h1", "_pct_state", "_state", "matched")

    def __init__(self) -> None:
        self._state = 0
        self._pct_state = 0
        self._pct_h1 = ""
        self.matched = False

    def reset(self) -> None:
        self._state = 0
        self._pct_state = 0
        self._pct_h1 = ""
        self.matched = False

    def _feed_letter(self, ch: str) -> None:
        if self.matched:
            return
        nxt = _SENSITIVE_DFA[self._state].get(ch.lower(), 0)
        self._state = nxt
        if _SENSITIVE_OUT[nxt]:
            self.matched = True

    def feed_char(self, ch: str) -> None:
        if self.matched:
            return
        if self._pct_state == 1:
            if ch in _HEX_DIGITS:
                self._pct_h1 = ch
                self._pct_state = 2
                return
            self._pct_state = 0
        elif self._pct_state == 2:
            if ch in _HEX_DIGITS:
                byte = int(self._pct_h1 + ch, 16)
                self._pct_state = 0
                self._pct_h1 = ""
                if (65 <= byte <= 90) or (97 <= byte <= 122):
                    self._feed_letter(chr(byte))
                return
            h1 = self._pct_h1
            self._pct_state = 0
            self._pct_h1 = ""
            if h1 in _ASCII_LETTERS:
                self._feed_letter(h1)
        if ch == "%":
            self._pct_state = 1
        elif ch in _ASCII_LETTERS:
            self._feed_letter(ch)

    def feed(self, chunk: str) -> None:
        if self.matched:
            return
        for ch in chunk:
            self.feed_char(ch)
            if self.matched:
                return

    def finish(self) -> bool:
        if not self.matched and self._pct_state == 2 and self._pct_h1 in _ASCII_LETTERS:
            self._feed_letter(self._pct_h1)
        self._pct_state = 0
        self._pct_h1 = ""
        return self.matched


# Provider usage counters (Anthropic, OpenAI Responses/Codex, OpenAI Chat). Their names contain "token",
# but they hold counts, not credentials. The set is closed and matched exactly (case-sensitive). A count
# name keeps its value only when the value is a JSON number; a details name only when the value is an
# object, whose own keys are classified again. Any other value under these names is suppressed.
_USAGE_COUNT_KEYS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "ephemeral_5m_input_tokens",
    "ephemeral_1h_input_tokens",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "audio_tokens",
    "accepted_prediction_tokens",
    "rejected_prediction_tokens",
)
_USAGE_DETAIL_KEYS = (
    "input_tokens_details",
    "output_tokens_details",
    "prompt_tokens_details",
    "completion_tokens_details",
)
_USAGE_TRIE, _USAGE_ACCEPT = _build_prefix_trie(_USAGE_COUNT_KEYS + _USAGE_DETAIL_KEYS)


def _trie_end(word: str) -> int:
    state = 0
    for ch in word:
        state = _USAGE_TRIE[state][ch]
    return state


_USAGE_DETAIL_ENDS = frozenset(_trie_end(word) for word in _USAGE_DETAIL_KEYS)


class KeyDecision(StrEnum):
    EMIT = "EMIT"
    SUPPRESS = "SUPPRESS"
    USAGE_COUNT = "USAGE_COUNT"


class ObjectKeyMatcher:
    """Classify one streamed JSON object key: plain, sensitive, or an exact provider usage counter.

    A USAGE_COUNT key keeps its name; ``value_admitted`` then decides from the value's first JSON
    character whether its value may be shown, so a credential string under a count name stays hidden.
    """

    __slots__ = ("_sens", "_usage")

    def __init__(self) -> None:
        self._sens = SensitiveNameMatcher()
        self._usage = 0

    def reset(self) -> None:
        self._sens.reset()
        self._usage = 0

    @property
    def suppressed(self) -> bool:
        """True once the key is sensitive and can no longer be a usage counter."""
        return self._sens.matched and self._usage < 0

    def feed(self, chunk: str) -> None:
        self._sens.feed(chunk)
        state = self._usage
        for ch in chunk:
            if state < 0:
                break
            state = _USAGE_TRIE[state].get(ch, -1)
        self._usage = state

    def finish(self) -> KeyDecision:
        if not self._sens.finish():
            return KeyDecision.EMIT
        if self._usage > 0 and _USAGE_ACCEPT[self._usage]:
            return KeyDecision.USAGE_COUNT
        return KeyDecision.SUPPRESS

    def value_admitted(self, first: str) -> bool:
        """For a USAGE_COUNT key: a details key admits an object, a count key admits a number."""
        if self._usage in _USAGE_DETAIL_ENDS:
            return first == "{"
        return first == "-" or first in _ASCII_DIGITS

class _PrivateKeyDetector:
    """Detect ``-----BEGIN [^-\r\n]*PRIVATE KEY`` (case-insensitive) in fixed state."""

    __slots__ = ("_phase", "_pos", "matched")

    def __init__(self) -> None:
        self._phase = 0
        self._pos = 0
        self.matched = False

    def reset(self) -> None:
        self._phase = 0
        self._pos = 0
        self.matched = False

    def feed_char(self, ch: str) -> bool:
        if self.matched:
            return True
        low = ch.lower()
        if self._phase == 0:
            if low == _PEM_BEGIN[self._pos]:
                self._pos += 1
                if self._pos == len(_PEM_BEGIN):
                    self._phase = 1
                    self._pos = 0
            elif low == "-":
                self._pos = 5 if self._pos == 5 else 1
            else:
                self._pos = 0
            return False
        if low == "-":
            self._phase = 0
            self._pos = 1
            return False
        if low in ("\r", "\n"):
            self._phase = 0
            self._pos = 0
            return False
        pos = self._pos
        while pos > 0 and low != _PEM_END_LABEL[pos]:
            pos = _PEM_END_KMP[pos - 1]
        if low == _PEM_END_LABEL[pos]:
            pos += 1
            if pos == len(_PEM_END_LABEL):
                self.matched = True
                return True
        self._pos = pos
        return False


class _HeaderDetector:
    """Detect ``^[ \\t+\\-]*[\\w-]+:`` where the header name satisfies ``_sensitive``."""

    __slots__ = ("_matcher", "_state", "matched")

    def __init__(self) -> None:
        self._state = 0  # 0=line_start, 1=in_name, 2=rest_of_line
        self._matcher = SensitiveNameMatcher()
        self.matched = False

    def reset(self) -> None:
        self._state = 0
        self._matcher.reset()
        self.matched = False

    def feed_char(self, ch: str) -> bool:
        if self.matched:
            return True
        if ch == "\n":
            self._state = 0
            self._matcher.reset()
            return False
        if self._state == 2:
            return False
        if self._state == 0:
            if ch in (" ", "\t", "+", "-"):
                return False
            if _is_word(ch):
                self._state = 1
                self._matcher.feed_char(ch)
                return False
            self._state = 2
            return False
        if _is_word(ch) or ch == "-":
            self._matcher.feed_char(ch)
            return False
        if ch == ":" and self._matcher.finish():
            self.matched = True
            return True
        self._state = 2
        return False


class _AuthDetector:
    """Detect ``\\b(?:basic|bearer)\\s+[A-Za-z0-9._~+/=-]+`` (case-insensitive)."""

    __slots__ = ("_phase", "_state", "matched")

    # _phase: 0=trie, 1=after_word, 2=after_ws
    def __init__(self) -> None:
        self._phase = 0
        self._state = 0
        self.matched = False

    def reset(self) -> None:
        self._phase = 0
        self._state = 0
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        if self._phase == 2:
            if ch.isspace():
                return False
            if ch in _AUTH_CRED:
                self.matched = True
                return True
            self._phase = 0
            self._state = 0
            return False
        if self._phase == 1:
            if ch.isspace():
                self._phase = 2
                return False
            self._phase = 0
            self._state = 0
            return False
        low = ch.lower()
        if self._state:
            nxt = _AUTH_TRIE[self._state].get(low, 0)
            if nxt:
                if _AUTH_ACCEPT[nxt]:
                    self._phase = 1
                    self._state = 0
                else:
                    self._state = nxt
                return False
            self._state = 0
        if not prev_is_word:
            self._state = _AUTH_TRIE[0].get(low, 0)
        return False


class _SpaceKeyStartDetector:
    """Detect ``\\b(?:\\w*_|)(?:api key|access token)[\"']?\\s*[:=]\\s*(?=\\S)``."""

    __slots__ = ("_phase", "_state", "matched")

    # _phase: 0=trie, 1=key_done, 2=after_quote, 3=after_ws, 4=after_sep
    def __init__(self) -> None:
        self._phase = 0
        self._state = 0
        self.matched = False

    def reset(self) -> None:
        self._phase = 0
        self._state = 0
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool, prev_ch: str) -> bool:
        if self.matched:
            return True
        ph = self._phase
        if ph == 4:
            if ch.isspace():
                return False
            self.matched = True
            return True
        if ph in (1, 2, 3):
            if ch in (":", "="):
                self._phase = 4
                return False
            if ph == 1 and ch in ("'", '"'):
                self._phase = 2
                return False
            if ch.isspace():
                self._phase = 3
                return False
            self._phase = 0
            self._state = 0
        else:
            low = ch.lower()
            if self._state:
                nxt = _SPACE_KEY_TRIE[self._state].get(low, 0)
                if nxt:
                    if _SPACE_KEY_ACCEPT[nxt]:
                        self._phase = 1
                        self._state = 0
                    else:
                        self._state = nxt
                    return False
                self._state = 0
        if not prev_is_word or prev_ch == "_":
            self._state = _SPACE_KEY_TRIE[0].get(ch.lower(), 0)
        return False


class _AssignmentDetector:
    """Detect sensitive-key ``key[\"']?\\s*[:=]\\s*(?=\\S)`` and ``_KEY_START``."""

    __slots__ = ("_matcher", "_space_key", "_state", "matched")

    # _state: 0=idle, 1=in_key, 2=after_quote, 3=after_key_ws, 4=expect_non_ws
    def __init__(self) -> None:
        self._state = 0
        self._matcher = SensitiveNameMatcher()
        self._space_key = _SpaceKeyStartDetector()
        self.matched = False

    def reset(self) -> None:
        self._state = 0
        self._matcher.reset()
        self._space_key.reset()
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool, prev_ch: str) -> bool:
        if self.matched:
            return True
        sk = self._space_key
        if (sk._phase or sk._state or ((not prev_is_word or prev_ch == "_") and ch in "aA")) and sk.feed_char(
            ch, prev_is_word, prev_ch
        ):
            self.matched = True
            return True
        st = self._state
        if st == 4:
            if ch.isspace():
                return False
            self.matched = True
            return True
        if st == 1:
            if _is_word(ch) or ch in (".", "-"):
                self._matcher.feed_char(ch)
                return False
            if ch in (":", "="):
                self._state = 4 if self._matcher.finish() else 0
                if not self._state:
                    self._matcher.reset()
                return False
            if ch in ("'", '"'):
                self._state = 2 if self._matcher.finish() else 0
                if not self._state:
                    self._matcher.reset()
                return False
            if ch.isspace():
                self._state = 3 if self._matcher.finish() else 0
                if not self._state:
                    self._matcher.reset()
                return False
            self._state = 0
            self._matcher.reset()
        elif st in (2, 3):
            if ch in (":", "="):
                self._state = 4
                return False
            if ch.isspace():
                self._state = 3
                return False
            self._state = 0
            self._matcher.reset()
        if not prev_is_word and _is_word(ch):
            self._state = 1
            self._matcher.reset()
            self._matcher.feed_char(ch)
        return False


class _AwsTokenDetector:
    """Detect ``\\b(?:AKIA|ASIA)[0-9A-Z]{16}\\b`` (case-sensitive)."""

    __slots__ = ("_count", "_phase", "_state", "matched")

    # _phase: 0=trie, 1=body(0..16), 2=wait_boundary
    def __init__(self) -> None:
        self._phase = 0
        self._state = 0
        self._count = 0
        self.matched = False

    def reset(self) -> None:
        self._phase = 0
        self._state = 0
        self._count = 0
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        if self._phase == 2:
            if not _is_word(ch):
                self.matched = True
                return True
            self._phase = 0
            self._state = 0
            self._count = 0
            return False
        if self._phase == 1:
            if ch in _AWS_BODY:
                self._count += 1
                if self._count == 16:
                    self._phase = 2
                return False
            self._phase = 0
            self._state = 0
            self._count = 0
        elif self._state:
            nxt = _AWS_TRIE[self._state].get(ch, 0)
            if nxt:
                if _AWS_ACCEPT[nxt]:
                    self._phase = 1
                    self._state = 0
                    self._count = 0
                else:
                    self._state = nxt
                return False
            self._state = 0
        if not prev_is_word:
            self._state = _AWS_TRIE[0].get(ch, 0)
        return False

    def finish(self) -> bool:
        if self._phase == 2:
            self.matched = True
        return self.matched


class _OpenAiGitHubTokenDetector:
    """Detect ``_TOKEN_PATTERNS[2]`` including the ``sk-learn-<w>-<w>-<w>`` exception."""

    __slots__ = (
        "_count",
        "_ex_active",
        "_ex_stage",
        "_ex_tail_len",
        "_ex_word_len",
        "_internal_boundary",
        "_kind",
        "_last_word",
        "_phase",
        "_ppos",
        "matched",
    )

    # _phase: 0=idle, 1=matching prefix, 2=body
    # _kind: 0=none, 1=sk(exact lower), 2=sk(other case), 3=ghp, 4=gh[ousr], 5=github_pat
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._phase = 0
        self._ppos = 0
        self._kind = 0
        self._count = 0
        self._last_word = False
        self._internal_boundary = False
        self._ex_active = False
        self._ex_stage = 0
        self._ex_word_len = 0
        self._ex_tail_len = 0
        self.matched = False

    def _enter_body(self, exact_sk_dash: bool) -> None:
        self._phase = 2
        self._count = 0
        self._last_word = False
        self._internal_boundary = False
        self._ex_active = exact_sk_dash
        self._ex_stage = 0
        self._ex_word_len = 0
        self._ex_tail_len = 0

    def _step_exception(self, ch: str) -> None:
        if not self._ex_active:
            return
        st = self._ex_stage
        if st < 6:
            if ch == "learn-"[st]:
                self._ex_stage = st + 1
                return
            self._ex_active = False
            return
        self._ex_tail_len += 1
        if self._ex_tail_len > 31:
            self._ex_active = False
            return
        if "a" <= ch <= "z":
            self._ex_word_len += 1
            if self._ex_word_len > 12:
                self._ex_active = False
            return
        if ch == "-" and st in (6, 7) and self._ex_word_len >= 1:
            self._ex_stage = st + 1
            self._ex_word_len = 0
            return
        self._ex_active = False

    def _end_body(self, next_ch: str | None) -> bool:
        next_is_word = _is_word(next_ch) if next_ch is not None else False
        is_exception = (
            self._ex_active
            and self._ex_stage == 8
            and 1 <= self._ex_word_len <= 12
            and 1 <= self._ex_tail_len <= 31
            and not (next_is_word or next_ch == "-")
        )
        end_boundary = self._count >= 16 and (self._last_word != next_is_word)
        if not is_exception and (self._internal_boundary or end_boundary):
            self.matched = True
            return True
        self._phase = 0
        self._kind = 0
        return False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        if self._phase == 2:
            if ch in _TOKEN_BODY:
                is_ascii_word = ch != "-"
                if self._count >= 16 and self._last_word != is_ascii_word:
                    self._internal_boundary = True
                if self._count < 16:
                    self._count += 1
                self._last_word = is_ascii_word
                self._step_exception(ch)
                return False
            if self._end_body(ch):
                return True
        elif self._phase == 1:
            low = ch.lower()
            k = self._kind
            p = self._ppos
            if k in (1, 2):
                if p == 1 and low == "k":
                    self._ppos = 2
                    if ch != "k":
                        self._kind = 2
                    return False
                if p == 2 and ch in ("-", "_"):
                    self._enter_body(exact_sk_dash=(k == 1 and ch == "-"))
                    return False
            elif k == 3:
                if p == 1 and low == "h":
                    self._ppos = 2
                    self._kind = 4 if (self._ex_active and ch == "h") else 3
                    return False
                if p == 1 and low == "i":
                    self._kind = 5
                    self._ppos = 2
                    return False
                if p == 2 and low == "p":
                    self._ppos = 3
                    return False
                if p == 3 and ch == "_":
                    self._enter_body(exact_sk_dash=False)
                    return False
            elif k == 4:
                if p == 2 and low == "p":
                    self._kind = 3
                    self._ppos = 3
                    return False
                if p == 2 and ch in ("o", "u", "s", "r"):
                    self._ppos = 3
                    return False
                if p == 3 and ch == "_":
                    self._enter_body(exact_sk_dash=False)
                    return False
            elif k == 5:
                if p < 11 and low == "github_pat_"[p]:
                    self._ppos = p + 1
                    if self._ppos == 11:
                        self._enter_body(exact_sk_dash=False)
                    return False
            self._phase = 0
            self._kind = 0
        if not prev_is_word:
            low = ch.lower()
            if low == "s":
                self._phase = 1
                self._ppos = 1
                self._kind = 1 if ch == "s" else 2
            elif low == "g":
                self._phase = 1
                self._ppos = 1
                self._kind = 3
                self._ex_active = ch == "g"
        return False

    def finish(self) -> bool:
        if not self.matched and self._phase == 2:
            self._end_body(None)
        return self.matched


class _SlackTokenDetector:
    """Detect ``\\b(?:xox[abcprs]-|xapp-|xoxe(?:\\.xox[bp])?-)[A-Za-z0-9-]{16,}``."""

    __slots__ = ("_count", "_in_body", "_state", "matched")

    def __init__(self) -> None:
        self._in_body = False
        self._state = 0
        self._count = 0
        self.matched = False

    def reset(self) -> None:
        self._in_body = False
        self._state = 0
        self._count = 0
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        if self._in_body:
            if ch in _SLACK_BODY:
                self._count += 1
                if self._count >= 16:
                    self.matched = True
                    return True
                return False
            self._in_body = False
            self._state = 0
            self._count = 0
        elif self._state:
            nxt = _SLACK_TRIE[self._state].get(ch, 0)
            if not nxt and self._state in _SLACK_RESTART_AFTER_DOT:
                nxt = _SLACK_TRIE[_SLACK_RESTART_AFTER_DOT[self._state]].get(ch, 0)
            if nxt:
                if _SLACK_ACCEPT[nxt]:
                    self._in_body = True
                    self._state = 0
                    self._count = 0
                else:
                    self._state = nxt
                return False
            self._state = 0
        if not prev_is_word:
            self._state = _SLACK_TRIE[0].get(ch, 0)
        return False


class _JwtTokenDetector:
    """Exact 3-segment NFA-subset DFA for ``\\beyJ[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{8,}\\.[A-Za-z0-9_-]{16,}``."""

    __slots__ = ("_seg1", "_seg2", "_seg3", "matched")

    def __init__(self) -> None:
        self._seg1 = -1
        self._seg2 = -1
        self._seg3 = -1
        self.matched = False

    def reset(self) -> None:
        self._seg1 = -1
        self._seg2 = -1
        self._seg3 = -1
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        if ch == ".":
            self._seg3 = 0 if self._seg2 == 8 else -1
            self._seg2 = 0 if self._seg1 == 10 else -1
            self._seg1 = -1
            return False
        if ch in _TOKEN_BODY:
            if self._seg3 >= 0:
                self._seg3 += 1
                if self._seg3 >= 16:
                    self.matched = True
                    return True
            if 0 <= self._seg2 < 8:
                self._seg2 += 1
            s1 = self._seg1
            if s1 >= 0:
                if s1 < 10:
                    self._seg1 = s1 + 1
            elif s1 == -3 and ch == "J":
                self._seg1 = 0
            elif s1 == -2 and ch == "y":
                self._seg1 = -3
            elif not prev_is_word and ch == "e":
                self._seg1 = -2
            else:
                self._seg1 = -1
            return False
        self._seg1 = self._seg2 = self._seg3 = -1
        return False


class _PercentUtf8Decoder:
    """Strict incremental percent + UTF-8 decoder with fixed state (at most 2 hex + 3 UTF-8 bytes)."""

    __slots__ = ("_pct_h1", "_pct_state", "_utf8", "invalid", "plus_as_space")

    def __init__(self, *, plus_as_space: bool = False) -> None:
        self._pct_state = 0
        self._pct_h1 = ""
        self._utf8 = codecs.getincrementaldecoder("utf-8")("strict")
        self.plus_as_space = plus_as_space
        self.invalid = False

    def reset(self, *, plus_as_space: bool = False) -> None:
        self._pct_state = 0
        self._pct_h1 = ""
        self._utf8.reset()
        self.plus_as_space = plus_as_space
        self.invalid = False

    def _flush_utf8(self) -> str:
        try:
            out = self._utf8.decode(b"", final=True)
        except UnicodeDecodeError:
            self.invalid = True
            return ""
        self._utf8.reset()
        return out

    def feed_char(self, ch: str) -> str:
        if self.invalid:
            return ""
        if self._pct_state == 1:
            if ch in _HEX_DIGITS:
                self._pct_h1 = ch
                self._pct_state = 2
                return ""
            self.invalid = True
            return ""
        if self._pct_state == 2:
            if ch in _HEX_DIGITS:
                byte = int(self._pct_h1 + ch, 16)
                self._pct_state = 0
                self._pct_h1 = ""
                try:
                    return self._utf8.decode(bytes((byte,)), final=False)
                except UnicodeDecodeError:
                    self.invalid = True
                    return ""
            self.invalid = True
            return ""
        if ch == "%":
            self._pct_state = 1
            return ""
        flushed = self._flush_utf8()
        if self.invalid:
            return ""
        return flushed + (" " if (self.plus_as_space and ch == "+") else ch)

    def finish(self) -> str:
        if self.invalid:
            return ""
        if self._pct_state != 0:
            self.invalid = True
            return ""
        return self._flush_utf8()


class _UrlDetector:
    """Streaming fixed-state conservative URL secret detector.

    Suppresses unconditionally on userinfo (plain or percent-encoded), non-empty
    fragment (plain or percent-encoded), malformed percent/authority/query state,
    sensitive query keys, or any non-URL lexical family in decoded authority/path/query.
    """

    __slots__ = (
        "_auth_after_ipv6",
        "_auth_ipv6",
        "_auth_len",
        "_auth_port",
        "_auth_port_digits",
        "_auth_port_val",
        "_decoder",
        "_key_matcher",
        "_phase",
        "_query_fields",
        "_query_has_any",
        "_sub",
        "matched",
    )

    # _phase: 0=idle, 1=scheme, 2=colon, 3=slash1, 4=auth_start, 5=authority, 6=path, 7=qkey, 8=qval, 9=frag
    def __init__(self) -> None:
        self._phase = 0
        self._decoder = _PercentUtf8Decoder()
        self._key_matcher = SensitiveNameMatcher()
        self._sub = LexicalSuppressor(_allow_url=False)
        self.matched = False
        self._reset_url_parts()

    def reset(self) -> None:
        self._phase = 0
        self._reset_url_parts()
        self.matched = False

    def _reset_url_parts(self) -> None:
        self._auth_len = 0
        self._auth_ipv6 = 0
        self._auth_after_ipv6 = False
        self._auth_port = False
        self._auth_port_val = 0
        self._auth_port_digits = 0
        self._query_has_any = False
        self._query_fields = 0
        self._decoder.reset()
        self._key_matcher.reset()
        self._sub.reset()

    def _suppress(self) -> bool:
        self.matched = True
        return True

    def _enter_query(self) -> None:
        self._phase = 7
        self._query_has_any = False
        self._query_fields = 0
        self._decoder.reset(plus_as_space=True)
        self._key_matcher.reset()
        self._sub.reset()

    def _flush_segment(self, *, check_at: bool = False, check_key: bool = False, reset_plus: bool = False) -> bool:
        flushed = self._decoder.finish()
        if self._decoder.invalid:
            return self._suppress()
        if flushed:
            if check_at and "@" in flushed:
                return self._suppress()
            if check_key:
                self._key_matcher.feed(flushed)
            self._sub.feed(flushed)
        if (check_key and self._key_matcher.finish()) or self._sub.finish() == LexicalDecision.SUPPRESS:
            return self._suppress()
        if check_key:
            self._key_matcher.reset()
        self._sub.reset()
        if reset_plus:
            self._decoder.reset(plus_as_space=True)
        return False

    def _flush_authority(self) -> bool:
        if self._flush_segment(check_at=True):
            return True
        if self._auth_ipv6 == 1 or (self._auth_port and (self._auth_port_digits == 0 or self._auth_port_val > 65535)):
            return self._suppress()
        return False

    def _end_url(self) -> bool:
        phase = self._phase
        if phase == 5 and self._flush_authority():
            return True
        if phase == 6 and self._flush_segment():
            return True
        if phase == 7 and self._query_has_any:
            return self._suppress()
        if phase == 8 and self._flush_segment(reset_plus=True):
            return True
        self._phase = 0
        self._reset_url_parts()
        return False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        phase = self._phase
        if phase >= 4:
            if ch.isspace() or ch in _URL_TERMINATORS:
                return self._end_url()
            if phase == 4:
                self._phase = phase = 5
            if phase == 5:
                return self._step_authority(ch)
            if phase == 6:
                return self._step_path(ch)
            if phase == 7:
                return self._step_query_key(ch)
            if phase == 8:
                return self._step_query_val(ch)
            return self._suppress()  # phase 9: any char after '#' is a non-empty fragment
        if phase == 1:
            if ch in _SCHEME_TAIL:
                return False
            self._phase = 2 if ch == ":" else 0
            if self._phase:
                return False
        elif phase == 2:
            if ch == "/":
                self._phase = 3
                return False
            self._phase = 0
        elif phase == 3:
            if ch == "/":
                self._phase = 4
                self._reset_url_parts()
                return False
            self._phase = 0
        if not prev_is_word and ch in _ASCII_LETTERS:
            self._phase = 1
        return False

    def _step_authority(self, ch: str) -> bool:
        if ch in ("/", "?", "#"):
            if self._flush_authority():
                return True
            if ch == "/":
                self._phase = 6
                self._decoder.reset(plus_as_space=False)
                self._sub.feed("/")
            elif ch == "?":
                self._enter_query()
            else:
                self._phase = 9
            return False
        if ch == "@" or ord(ch) < 0x20 or ord(ch) == 0x7F:
            return self._suppress()
        if self._auth_port:
            if ch not in _ASCII_DIGITS:
                return self._suppress()
            self._auth_port_digits += 1
            self._auth_port_val = min(self._auth_port_val * 10 + (ord(ch) - 48), 65536)
            if self._auth_port_digits > 5 or self._auth_port_val > 65535:
                return self._suppress()
        elif self._auth_ipv6 == 1:
            if ch == "]":
                self._auth_ipv6 = 2
                self._auth_after_ipv6 = True
            elif ch == "[" or (ch not in _IPV6_CHARS and ch != "%" and ch not in _HEX_DIGITS):
                return self._suppress()
        elif self._auth_after_ipv6:
            if ch != ":":
                return self._suppress()
            self._auth_port = True
            self._auth_port_val = self._auth_port_digits = 0
        elif ch == "[":
            if self._auth_len != 0:
                return self._suppress()
            self._auth_ipv6 = 1
        elif ch == "]":
            return self._suppress()
        elif ch == ":":
            self._auth_port = True
            self._auth_port_val = self._auth_port_digits = 0
        self._auth_len = min(self._auth_len + 1, 2)
        decoded = self._decoder.feed_char(ch)
        if self._decoder.invalid:
            return self._suppress()
        if decoded:
            if "@" in decoded:
                return self._suppress()
            self._sub.feed(decoded)
            if self._sub.suppressed:
                return self._suppress()
        return False

    def _step_path(self, ch: str) -> bool:
        if ch in ("?", "#"):
            if self._flush_segment():
                return True
            if ch == "?":
                self._enter_query()
            else:
                self._phase = 9
            return False
        decoded = self._decoder.feed_char(ch)
        if self._decoder.invalid:
            return self._suppress()
        if decoded:
            self._sub.feed(decoded)
            if self._sub.suppressed:
                return self._suppress()
        return False

    def _step_query_key(self, ch: str) -> bool:
        if ch == "#":
            if self._query_has_any:
                return self._suppress()
            self._phase = 9
            return False
        if ch == "&":
            return self._suppress()
        if ch == "=":
            self._query_has_any = True
            self._query_fields += 1
            if self._query_fields > _MAX_QUERY_FIELDS:
                return self._suppress()
            if self._flush_segment(check_key=True, reset_plus=True):
                return True
            self._phase = 8
            return False
        self._query_has_any = True
        decoded = self._decoder.feed_char(ch)
        if self._decoder.invalid:
            return self._suppress()
        if decoded:
            self._key_matcher.feed(decoded)
            if self._key_matcher.matched:
                return self._suppress()
            self._sub.feed(decoded)
            if self._sub.suppressed:
                return self._suppress()
        return False

    def _step_query_val(self, ch: str) -> bool:
        if ch in ("#", "&"):
            if self._flush_segment(reset_plus=True):
                return True
            if ch == "#":
                self._phase = 9
            else:
                self._phase = 7
                self._query_has_any = True
                self._key_matcher.reset()
            return False
        decoded = self._decoder.feed_char(ch)
        if self._decoder.invalid:
            return self._suppress()
        if decoded:
            self._sub.feed(decoded)
            if self._sub.suppressed:
                return self._suppress()
        return False

    def finish(self) -> bool:
        if not self.matched and self._phase >= 4:
            self._end_url()
        return self.matched


class LexicalSuppressor:
    """Sole monotonic conservative lexical owner for canonical v2 scalars.

    Interface: feed decoded string chunks, call finish() -> EMIT | SUPPRESS.
    State moves at most once SAFE_POSSIBLE -> SUPPRESS and never returns.
    """

    __slots__ = (
        "_assignment",
        "_auth",
        "_aws",
        "_header",
        "_jwt",
        "_openai_gh",
        "_pem",
        "_prev_ch",
        "_prev_is_word",
        "_slack",
        "_suppressed",
        "_url",
    )

    def __init__(self, *, _allow_url: bool = True) -> None:
        self._suppressed = False
        self._prev_is_word = False
        self._prev_ch = ""
        self._pem = _PrivateKeyDetector()
        self._header = _HeaderDetector()
        self._auth = _AuthDetector()
        self._assignment = _AssignmentDetector()
        self._aws = _AwsTokenDetector()
        self._openai_gh = _OpenAiGitHubTokenDetector()
        self._slack = _SlackTokenDetector()
        self._jwt = _JwtTokenDetector()
        self._url = _UrlDetector() if _allow_url else None

    @property
    def suppressed(self) -> bool:
        return self._suppressed

    def reset(self) -> None:
        self._suppressed = False
        self._prev_is_word = False
        self._prev_ch = ""
        self._pem.reset()
        self._header.reset()
        self._auth.reset()
        self._assignment.reset()
        self._aws.reset()
        self._openai_gh.reset()
        self._slack.reset()
        self._jwt.reset()
        if self._url is not None:
            self._url.reset()

    def feed(self, chunk: str) -> None:
        if self._suppressed or not chunk:
            return
        pem = self._pem
        header = self._header
        auth = self._auth
        assignment = self._assignment
        aws = self._aws
        openai_gh = self._openai_gh
        slack = self._slack
        jwt = self._jwt
        url = self._url
        prev_is_word = self._prev_is_word
        prev_ch = self._prev_ch
        for ch in chunk:
            if (
                ((pem._phase or pem._pos or ch == "-") and pem.feed_char(ch))
                or ((header._state != 2 or ch == "\n") and header.feed_char(ch))
                or ((auth._phase or auth._state or (not prev_is_word and ch in "bB")) and auth.feed_char(ch, prev_is_word))
                or assignment.feed_char(ch, prev_is_word, prev_ch)
                or ((aws._phase or aws._state or (not prev_is_word and ch == "A")) and aws.feed_char(ch, prev_is_word))
                or ((openai_gh._phase or (not prev_is_word and ch in "sSgG")) and openai_gh.feed_char(ch, prev_is_word))
                or ((slack._in_body or slack._state or (not prev_is_word and ch == "x")) and slack.feed_char(ch, prev_is_word))
                or ((jwt._seg1 != -1 or jwt._seg2 != -1 or jwt._seg3 != -1 or (not prev_is_word and ch == "e")) and jwt.feed_char(ch, prev_is_word))
                or (url is not None and (url._phase or (not prev_is_word and ch in _ASCII_LETTERS)) and url.feed_char(ch, prev_is_word))
            ):
                self._suppressed = True
                return
            prev_is_word = ch.isalnum() or ch == "_"
            prev_ch = ch
        self._prev_is_word = prev_is_word
        self._prev_ch = prev_ch

    def finish(self) -> LexicalDecision:
        if not self._suppressed and (
            self._aws.finish()
            or self._openai_gh.finish()
            or (self._url is not None and self._url.finish())
        ):
            self._suppressed = True
        return LexicalDecision.SUPPRESS if self._suppressed else LexicalDecision.EMIT
