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
    queue: deque[int] = deque()
    for ch, nxt in goto[0].items():
        queue.append(nxt)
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
    # Precompute full fallback transitions only for letters appearing in the alphabet.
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


_SENSITIVE_DFA, _SENSITIVE_OUT = _build_ac_dfa(_SENSITIVE_KEYWORDS)


class SensitiveNameMatcher:
    """Streaming fixed-state equivalent of ``_sensitive(key)``."""

    __slots__ = ("_state", "_pct_state", "_pct_h1", "matched")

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
        low = ch.lower()
        nxt = _SENSITIVE_DFA[self._state].get(low, 0)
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
            # '%' was literal (non-letter); process current char normally.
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
            # Fall through to process current char normally.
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


def is_sensitive_name(name: str) -> bool:
    """Return whether a normalized name belongs to the sensitive-name language."""
    matcher = SensitiveNameMatcher()
    matcher.feed(name)
    return matcher.finish()


# KMP prefix table for "private key" (lowercase).
_PEM_BEGIN = "-----begin "
_PEM_END_LABEL = "private key"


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


_PEM_END_KMP = _kmp_prefix(_PEM_END_LABEL)


class _PrivateKeyDetector:
    """Detect ``-----BEGIN [^-\r\n]*PRIVATE KEY`` (case-insensitive) in fixed state."""

    __slots__ = ("_phase", "_pos", "matched")

    def __init__(self) -> None:
        self._phase = 0  # 0: matching _PEM_BEGIN, 1: scanning [^-\r\n]* for "private key"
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
                # Six or more consecutive hyphens keep the 5-hyphen prefix; after
                # any letter of "begin ", a hyphen begins a fresh 1-hyphen prefix.
                self._pos = 5 if self._pos == 5 else 1
            else:
                self._pos = 0
            return False
        # Phase 1: inside label between "-----BEGIN " and "PRIVATE KEY".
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

    __slots__ = ("_state", "_matcher", "matched")

    def __init__(self) -> None:
        self._state = 0  # 0: line start/leading prefix, 1: in name, 2: rest of line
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
        # _state == 1: in header name ([\w-]+)
        if _is_word(ch) or ch == "-":
            self._matcher.feed_char(ch)
            return False
        if ch == ":":
            if self._matcher.finish():
                self.matched = True
                return True
            self._state = 2
            return False
        self._state = 2
        return False


class _AuthDetector:
    """Detect ``\\b(?:basic|bearer)\\s+[A-Za-z0-9._~+/=-]+`` (case-insensitive)."""

    __slots__ = ("_state", "matched")

    # States: 0=idle, 1=b, 2=ba, 3=bas, 4=basi, 5=be, 6=bea, 7=bear, 8=beare, 9=word_done, 10=ws
    def __init__(self) -> None:
        self._state = 0
        self.matched = False

    def reset(self) -> None:
        self._state = 0
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        st = self._state
        if st == 10:
            if ch.isspace():
                return False
            if ch in _AUTH_CRED:
                self.matched = True
                return True
            self._state = 0
            return False
        if st == 9:
            if ch.isspace():
                self._state = 10
                return False
            self._state = 0
            return False
        low = ch.lower()
        if st == 1:
            if low == "a":
                self._state = 2
                return False
            if low == "e":
                self._state = 5
                return False
        elif st == 2 and low == "s":
            self._state = 3
            return False
        elif st == 3 and low == "i":
            self._state = 4
            return False
        elif st == 4 and low == "c":
            self._state = 9
            return False
        elif st == 5 and low == "a":
            self._state = 6
            return False
        elif st == 6 and low == "r":
            self._state = 7
            return False
        elif st == 7 and low == "e":
            self._state = 8
            return False
        elif st == 8 and low == "r":
            self._state = 9
            return False
        self._state = 1 if (not prev_is_word and low == "b") else 0
        return False


class _SpaceKeyStartDetector:
    """Detect ``\\b(?:\\w*_|)(?:api key|access token)[\"']?\\s*[:=]\\s*(?=\\S)``."""

    __slots__ = ("_state", "matched")

    # Tracks exact transitions for "api key" and "access token" after \b or _.
    # States:
    # 0=idle, 1=a, 2=ap, 3=api, 4='api ', 5='api k', 6='api ke',
    # 7=ac, 8=acc, 9=acce, 10=acces, 11=access, 12='access ', 13='access t',
    # 14='access to', 15='access tok', 16='access toke',
    # 17=key_done, 18=after_quote, 19=after_ws, 20=after_sep
    def __init__(self) -> None:
        self._state = 0
        self.matched = False

    def reset(self) -> None:
        self._state = 0
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool, prev_ch: str) -> bool:
        if self.matched:
            return True
        st = self._state
        if st == 20:
            if ch.isspace():
                return False
            self.matched = True
            return True
        if st == 17:
            if ch in ("'", '"'):
                self._state = 18
                return False
            if ch in (":", "="):
                self._state = 20
                return False
            if ch.isspace():
                self._state = 19
                return False
            self._state = 0
        elif st == 18:
            if ch in (":", "="):
                self._state = 20
                return False
            if ch.isspace():
                self._state = 19
                return False
            self._state = 0
        elif st == 19:
            if ch in (":", "="):
                self._state = 20
                return False
            if ch.isspace():
                return False
            self._state = 0
        else:
            low = ch.lower()
            next_map = {
                1: {"p": 2, "c": 7},
                2: {"i": 3},
                3: {" ": 4},
                4: {"k": 5},
                5: {"e": 6},
                6: {"y": 17},
                7: {"c": 8},
                8: {"e": 9},
                9: {"s": 10},
                10: {"s": 11},
                11: {" ": 12},
                12: {"t": 13},
                13: {"o": 14},
                14: {"k": 15},
                15: {"e": 16},
                16: {"n": 17},
            }
            nxt = next_map.get(st, {}).get(low)
            if nxt is not None:
                self._state = nxt
                return False
            self._state = 0
        # Can start at word boundary or right after '_'.
        if (not prev_is_word or prev_ch == "_") and ch.lower() == "a":
            self._state = 1
        return False


class _AssignmentDetector:
    """Detect sensitive-key ``key[\"']?\\s*[:=]\\s*(?=\\S)`` and ``_KEY_START``."""

    __slots__ = ("_state", "_matcher", "_space_key", "matched")

    # States: 0=idle, 1=in_key, 2=after_quote, 3=after_key_ws, 4=expect_non_ws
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
        if self._space_key.feed_char(ch, prev_is_word, prev_ch):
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
                if self._matcher.finish():
                    self._state = 4
                else:
                    self._state = 0
                    self._matcher.reset()
                return False
            if ch in ("'", '"'):
                if self._matcher.finish():
                    self._state = 2
                else:
                    self._state = 0
                    self._matcher.reset()
                return False
            if ch.isspace():
                if self._matcher.finish():
                    self._state = 3
                else:
                    self._state = 0
                    self._matcher.reset()
                return False
            self._state = 0
            self._matcher.reset()
        elif st == 2:
            if ch in (":", "="):
                self._state = 4
                return False
            if ch.isspace():
                self._state = 3
                return False
            self._state = 0
            self._matcher.reset()
        elif st == 3:
            if ch in (":", "="):
                self._state = 4
                return False
            if ch.isspace():
                return False
            self._state = 0
            self._matcher.reset()
        # Start a new key scan at any word boundary (\b\w).
        if not prev_is_word and _is_word(ch):
            self._state = 1
            self._matcher.reset()
            self._matcher.feed_char(ch)
        return False


class _AwsTokenDetector:
    """Detect ``\\b(?:AKIA|ASIA)[0-9A-Z]{16}\\b`` (case-sensitive)."""

    __slots__ = ("_state", "_count", "matched")

    # 0=idle, 1=A, 2=AK/AS, 3=AKI/ASI, 4=body(count 0..16), 5=wait_boundary
    def __init__(self) -> None:
        self._state = 0
        self._count = 0
        self.matched = False

    def reset(self) -> None:
        self._state = 0
        self._count = 0
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        st = self._state
        if st == 5:
            if not _is_word(ch):
                self.matched = True
                return True
            self._state = 0
            self._count = 0
            return False
        if st == 4:
            if ch in _AWS_BODY:
                self._count += 1
                if self._count == 16:
                    self._state = 5
                return False
            self._state = 0
            self._count = 0
        elif st == 1 and ch in ("K", "S"):
            self._state = 2
            return False
        elif st == 2 and ch == "I":
            self._state = 3
            return False
        elif st == 3 and ch == "A":
            self._state = 4
            self._count = 0
            return False
        else:
            self._state = 0
        if not prev_is_word and ch == "A":
            self._state = 1
        return False

    def finish(self) -> bool:
        if self._state == 5:
            self.matched = True
        return self.matched


class _OpenAiGitHubTokenDetector:
    """Detect ``_TOKEN_PATTERNS[2]`` including the ``sk-learn-<w>-<w>-<w>`` exception."""

    __slots__ = (
        "_phase",
        "_ppos",
        "_kind",
        "_count",
        "_last_word",
        "_internal_boundary",
        "_ex_active",
        "_ex_stage",
        "_ex_word_len",
        "_ex_tail_len",
        "matched",
    )

    # _phase: 0=idle, 1=matching prefix, 2=body
    # _kind: 0=none, 1=sk(exact lower), 2=sk(other case), 3=ghp, 4=gh[ousr], 5=github_pat
    def __init__(self) -> None:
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
        self._ex_stage = 0  # 0..5 matching "learn-", 6=w1, 7=w2, 8=w3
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
        next_is_word_or_dash = next_is_word or next_ch == "-"
        is_exception = (
            self._ex_active
            and self._ex_stage == 8
            and 1 <= self._ex_word_len <= 12
            and 1 <= self._ex_tail_len <= 31
            and not next_is_word_or_dash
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
            # Fall through to check if ch starts a new prefix.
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
            elif k == 3:  # started with 'g'/'G'
                if p == 1:
                    if low == "h":
                        self._ppos = 2
                        # Track whether 'gh' was exact lowercase for gh[ousr]_.
                        self._kind = 4 if (self._ex_active and ch == "h") else 3
                        return False
                    if low == "i":
                        self._kind = 5
                        self._ppos = 2
                        return False
                elif p == 2:
                    if low == "p":
                        self._ppos = 3
                        return False
                elif p == 3 and ch == "_":
                    self._enter_body(exact_sk_dash=False)
                    return False
            elif k == 4:  # exact lowercase "gh"
                if p == 2:
                    if low == "p":
                        self._kind = 3
                        self._ppos = 3
                        return False
                    if ch in ("o", "u", "s", "r"):
                        self._ppos = 3
                        return False
                elif p == 3 and ch == "_":
                    self._enter_body(exact_sk_dash=False)
                    return False
            elif k == 5:  # "github_pat_"
                target = "github_pat_"
                if p < len(target) and low == target[p]:
                    self._ppos = p + 1
                    if self._ppos == len(target):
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
                self._ex_active = ch == "g"  # reuse slot to remember lowercase 'g'
        return False

    def finish(self) -> bool:
        if not self.matched and self._phase == 2:
            self._end_body(None)
        return self.matched


class _SlackTokenDetector:
    """Detect ``\\b(?:xox[abcprs]-|xapp-|xoxe(?:\\.xox[bp])?-)[A-Za-z0-9-]{16,}``."""

    __slots__ = ("_state", "_count", "matched")

    # States:
    # 0=idle, 1=x, 2=xo, 3=xox, 4=xox[abcprs], 5=xoxe,
    # 6=xoxe., 7=xoxe.x, 8=xoxe.xo, 9=xoxe.xox,
    # 10=xa, 11=xap, 12=xapp, 13=body
    def __init__(self) -> None:
        self._state = 0
        self._count = 0
        self.matched = False

    def reset(self) -> None:
        self._state = 0
        self._count = 0
        self.matched = False

    def feed_char(self, ch: str, prev_is_word: bool) -> bool:
        if self.matched:
            return True
        st = self._state
        if st == 13:
            if ch in _SLACK_BODY:
                self._count += 1
                if self._count >= 16:
                    self.matched = True
                    return True
                return False
            self._state = 0
            self._count = 0
        elif st == 1:
            if ch == "o":
                self._state = 2
                return False
            if ch == "a":
                self._state = 10
                return False
            self._state = 0
        elif st == 2:
            if ch == "x":
                self._state = 3
                return False
            self._state = 0
        elif st == 3:
            if ch in "abcprs":
                self._state = 4
                return False
            if ch == "e":
                self._state = 5
                return False
            self._state = 0
        elif st == 4:
            if ch == "-":
                self._state = 13
                self._count = 0
                return False
            self._state = 0
        elif st == 5:
            if ch == "-":
                self._state = 13
                self._count = 0
                return False
            if ch == ".":
                self._state = 6
                return False
            self._state = 0
        elif st == 6:
            if ch == "x":
                self._state = 7
                return False
            self._state = 0
        elif st == 7:
            if ch == "o":
                self._state = 8
                return False
            if ch == "a":
                self._state = 10
                return False
            self._state = 0
        elif st == 8:
            if ch == "x":
                self._state = 9
                return False
            self._state = 0
        elif st == 9:
            if ch in "abcprs":
                self._state = 4
                return False
            if ch == "e":
                self._state = 5
                return False
            self._state = 0
        elif st == 10:
            if ch == "p":
                self._state = 11
                return False
            self._state = 0
        elif st == 11:
            if ch == "p":
                self._state = 12
                return False
            self._state = 0
        elif st == 12:
            if ch == "-":
                self._state = 13
                self._count = 0
                return False
            self._state = 0
        if not prev_is_word and ch == "x":
            self._state = 1
        return False


class _JwtTokenDetector:
    """Exact 3-segment NFA-subset DFA for ``\\beyJ[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{8,}\\.[A-Za-z0-9_-]{16,}``."""

    __slots__ = ("_seg1", "_seg2", "_seg3", "matched")

    # _seg1: -1=none, -2=e, -3=ey, 0..10=eyJ + n chars (capped at 10)
    # _seg2: -1=none, 0..8=chars in seg2 (capped at 8)
    # _seg3: -1=none, 0..16=chars in seg3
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
            if self._seg2 >= 0 and self._seg2 < 8:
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
        self._seg1 = -1
        self._seg2 = -1
        self._seg3 = -1
        return False


class _PercentUtf8Decoder:
    """Strict incremental percent + UTF-8 decoder with fixed state (at most 2 hex + 3 UTF-8 bytes)."""

    __slots__ = ("_pct_state", "_pct_h1", "_utf8", "plus_as_space", "invalid")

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
        # Any unencoded character must not appear mid-UTF-8-percent-sequence.
        try:
            flushed = self._utf8.decode(b"", final=True)
        except UnicodeDecodeError:
            self.invalid = True
            return ""
        self._utf8.reset()
        out = " " if (self.plus_as_space and ch == "+") else ch
        return flushed + out

    def finish(self) -> str:
        if self.invalid:
            return ""
        if self._pct_state != 0:
            self.invalid = True
            return ""
        try:
            out = self._utf8.decode(b"", final=True)
        except UnicodeDecodeError:
            self.invalid = True
            return ""
        self._utf8.reset()
        return out


class _UrlDetector:
    """Streaming fixed-state conservative URL secret detector.

    Suppresses unconditionally on userinfo (plain or percent-encoded), non-empty
    fragment (plain or percent-encoded), malformed percent/authority/query state,
    sensitive query keys, or any non-URL lexical family in decoded authority/path/query.
    """

    __slots__ = (
        "_phase",
        "_auth_len",
        "_auth_ipv6",
        "_auth_after_ipv6",
        "_auth_port",
        "_auth_port_val",
        "_auth_port_digits",
        "_query_has_any",
        "_query_has_eq",
        "_query_field_len",
        "_query_fields",
        "_decoder",
        "_key_matcher",
        "_sub",
        "matched",
    )

    # _phase:
    # 0=idle, 1=scheme, 2=colon, 3=slash1,
    # 4=authority_start, 5=authority, 6=path, 7=query_key, 8=query_val, 9=fragment_empty
    def __init__(self) -> None:
        self._phase = 0
        self._auth_len = 0
        self._auth_ipv6 = 0  # 0=no, 1=inside [...], 2=closed ]
        self._auth_after_ipv6 = False
        self._auth_port = False
        self._auth_port_val = 0
        self._auth_port_digits = 0
        self._query_has_any = False
        self._query_has_eq = False
        self._query_field_len = 0
        self._query_fields = 0
        self._decoder = _PercentUtf8Decoder()
        self._key_matcher = SensitiveNameMatcher()
        self._sub = LexicalSuppressor(_allow_url=False)
        self.matched = False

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
        self._query_has_eq = False
        self._query_field_len = 0
        self._query_fields = 0
        self._decoder.reset()
        self._key_matcher.reset()
        self._sub.reset()

    def _suppress(self) -> bool:
        self.matched = True
        return True

    def _flush_authority(self) -> bool:
        flushed = self._decoder.finish()
        if self._decoder.invalid:
            return self._suppress()
        if flushed:
            if "@" in flushed:
                return self._suppress()
            self._sub.feed(flushed)
        if self._sub.finish() == LexicalDecision.SUPPRESS:
            return self._suppress()
        if self._auth_ipv6 == 1:
            return self._suppress()
        if self._auth_port and (self._auth_port_digits == 0 or self._auth_port_val > 65535):
            return self._suppress()
        self._sub.reset()
        return False

    def _flush_path(self) -> bool:
        flushed = self._decoder.finish()
        if self._decoder.invalid:
            return self._suppress()
        if flushed:
            self._sub.feed(flushed)
        if self._sub.finish() == LexicalDecision.SUPPRESS:
            return self._suppress()
        self._sub.reset()
        return False

    def _flush_query_key_to_val(self) -> bool:
        flushed = self._decoder.finish()
        if self._decoder.invalid:
            return self._suppress()
        if flushed:
            self._key_matcher.feed(flushed)
            self._sub.feed(flushed)
        if self._key_matcher.finish() or self._sub.finish() == LexicalDecision.SUPPRESS:
            return self._suppress()
        self._key_matcher.reset()
        self._sub.reset()
        self._decoder.reset(plus_as_space=True)
        return False

    def _flush_query_val(self) -> bool:
        flushed = self._decoder.finish()
        if self._decoder.invalid:
            return self._suppress()
        if flushed:
            self._sub.feed(flushed)
        if self._sub.finish() == LexicalDecision.SUPPRESS:
            return self._suppress()
        self._sub.reset()
        self._decoder.reset(plus_as_space=True)
        return False

    def _end_url(self) -> bool:
        phase = self._phase
        if phase == 4:
            # Bare "scheme://" with 0 chars after "://" is not a _URL match.
            self._phase = 0
            self._reset_url_parts()
            return False
        if phase == 5:
            if self._flush_authority():
                return True
        elif phase == 6:
            if self._flush_path():
                return True
        elif phase == 7:
            # Query ended while reading key: valid only if the entire query was empty ("?").
            if self._query_has_any:
                return self._suppress()
        elif phase == 8:
            if self._flush_query_val():
                return True
        elif phase == 9:
            # Empty fragment ("#") is safe.
            pass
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
                self._phase = 5
                phase = 5
            if phase == 5:
                return self._step_authority(ch)
            if phase == 6:
                return self._step_path(ch)
            if phase == 7:
                return self._step_query_key(ch)
            if phase == 8:
                return self._step_query_val(ch)
            if phase == 9:
                # Any non-terminator character after '#' is a non-empty fragment -> suppress.
                return self._suppress()
        if phase == 1:
            if ch in _SCHEME_TAIL:
                return False
            if ch == ":":
                self._phase = 2
                return False
            self._phase = 0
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
        if ch == "/":
            if self._flush_authority():
                return True
            self._phase = 6
            self._decoder.reset(plus_as_space=False)
            self._sub.reset()
            self._sub.feed("/")
            return False
        if ch == "?":
            if self._flush_authority():
                return True
            self._phase = 7
            self._query_has_any = False
            self._query_has_eq = False
            self._query_field_len = 0
            self._query_fields = 0
            self._decoder.reset(plus_as_space=True)
            self._key_matcher.reset()
            self._sub.reset()
            return False
        if ch == "#":
            if self._flush_authority():
                return True
            self._phase = 9
            return False
        if ch == "@" or ord(ch) < 0x20 or ord(ch) == 0x7F:
            return self._suppress()
        if self._auth_port:
            if ch in _ASCII_DIGITS:
                self._auth_port_digits += 1
                self._auth_port_val = min(self._auth_port_val * 10 + (ord(ch) - 48), 65536)
                if self._auth_port_digits > 5 or self._auth_port_val > 65535:
                    return self._suppress()
            else:
                return self._suppress()
        elif self._auth_ipv6 == 1:
            if ch == "]":
                self._auth_ipv6 = 2
                self._auth_after_ipv6 = True
            elif ch == "[":
                return self._suppress()
            elif ch not in _IPV6_CHARS and ch != "%" and ch not in _HEX_DIGITS:
                return self._suppress()
        elif self._auth_after_ipv6:
            if ch == ":":
                self._auth_port = True
                self._auth_port_val = 0
                self._auth_port_digits = 0
            else:
                return self._suppress()
        else:
            if ch == "[":
                if self._auth_len != 0:
                    return self._suppress()
                self._auth_ipv6 = 1
            elif ch == "]":
                return self._suppress()
            elif ch == ":":
                self._auth_port = True
                self._auth_port_val = 0
                self._auth_port_digits = 0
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
        if ch == "?":
            if self._flush_path():
                return True
            self._phase = 7
            self._query_has_any = False
            self._query_has_eq = False
            self._query_field_len = 0
            self._query_fields = 0
            self._decoder.reset(plus_as_space=True)
            self._key_matcher.reset()
            self._sub.reset()
            return False
        if ch == "#":
            if self._flush_path():
                return True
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
            # Empty field or field without '=' fails strict query parsing.
            return self._suppress()
        if ch == "=":
            self._query_has_any = True
            self._query_fields += 1
            if self._query_fields > _MAX_QUERY_FIELDS:
                return self._suppress()
            if self._flush_query_key_to_val():
                return True
            self._phase = 8
            self._query_has_eq = True
            return False
        self._query_has_any = True
        self._query_field_len = min(self._query_field_len + 1, 2)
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
        if ch == "#":
            if self._flush_query_val():
                return True
            self._phase = 9
            return False
        if ch == "&":
            if self._flush_query_val():
                return True
            # Require another non-empty field after '&' (trailing '&' fails strict parse_qsl).
            self._phase = 7
            self._query_has_any = True
            self._query_has_eq = False
            self._query_field_len = 0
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
        "_suppressed",
        "_prev_is_word",
        "_prev_ch",
        "_pem",
        "_header",
        "_auth",
        "_assignment",
        "_aws",
        "_openai_gh",
        "_slack",
        "_jwt",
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
                pem.feed_char(ch)
                or header.feed_char(ch)
                or auth.feed_char(ch, prev_is_word)
                or assignment.feed_char(ch, prev_is_word, prev_ch)
                or aws.feed_char(ch, prev_is_word)
                or openai_gh.feed_char(ch, prev_is_word)
                or slack.feed_char(ch, prev_is_word)
                or jwt.feed_char(ch, prev_is_word)
                or (url is not None and url.feed_char(ch, prev_is_word))
            ):
                self._suppressed = True
                return
            prev_is_word = _is_word(ch)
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
