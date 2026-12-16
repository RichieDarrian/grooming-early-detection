"""Preprocessing steps.

1. Order messages by time (with the original line as tie-breaker).
2. Replace author IDs with role tokens [A], [B], ... in order of appearance.
3. Normalize text (lower-case, URL / e-mail / number placeholders, shorten
   characters repeated more than three times). Emoticons and punctuation stay.
"""

from __future__ import annotations

import html
import re
import string
from dataclasses import replace

from .schema import Conversation, Message

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Numbers that are not part of an emoticon such as "<3" or ":3"
NUM_RE = re.compile(r"(?<![<:;=])\b\d+(?:[.,]\d+)*\b")
TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?\s*$", re.IGNORECASE)

# HTML entities such as &apos; &quot; &lt; &#39; (the closing semicolon is required)
ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z][a-z0-9]*);", re.IGNORECASE)

URL_TOKEN, EMAIL_TOKEN, NUM_TOKEN = "<url>", "<email>", "<num>"


def parse_minutes(t: str | None) -> float | None:
    """'14:40' -> 880.0 minutes after midnight. Returns None if it cannot be parsed."""
    if not t:
        return None
    m = TIME_RE.match(t)
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    ampm = (m.group(4) or "").lower()
    if ampm == "pm" and h < 12:
        h += 12
    if ampm == "am" and h == 12:
        h = 0
    if h > 23 or mi > 59:
        return None
    return float(h * 60 + mi)


def order_messages(messages: list[Message]) -> list[Message]:
    """Sort messages by time.

    Time stamps only have hours and minutes, so a conversation that passes
    midnight would be scrambled by a plain sort. We therefore build a running
    clock: every time the clock jumps back by more than 12 hours we assume a
    new day started. Messages without a valid time keep the clock of the
    previous message. The sort is stable on the original line number.
    """
    base = sorted(messages, key=lambda m: (m.line is None, m.line or 0))
    keys: list[float] = []
    day, prev = 0, None
    for m in base:
        t = parse_minutes(m.time)
        if t is None:
            keys.append(keys[-1] if keys else 0.0)
            continue
        if prev is not None and t < prev - 12 * 60:
            day += 1
        prev = t
        keys.append(day * 1440 + t)
    order = sorted(range(len(base)), key=lambda i: (keys[i], i))
    return [base[i] for i in order]


def role_token(index: int) -> str:
    if index < 26:
        return f"[{string.ascii_uppercase[index]}]"
    return f"[P{index + 1}]"


def unescape_entities(text: str) -> str:
    """'don&apos;t' -> "don't". Two passes, because some text is escaped twice (&amp;apos;)."""
    for _ in range(2):
        text = ENTITY_RE.sub(lambda m: html.unescape(m.group(0)), text)
    return text


def normalize_text(text: str, max_repeat: int = 3, lowercase: bool = True,
                   unescape_html: bool = False) -> str:
    if unescape_html:  # first, so that "&lt;3" becomes the emoticon "<3" before numbers are replaced
        text = unescape_entities(text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = URL_RE.sub(f" {URL_TOKEN} ", text)
    text = EMAIL_RE.sub(f" {EMAIL_TOKEN} ", text)
    if lowercase:
        text = text.lower()
    text = NUM_RE.sub(NUM_TOKEN, text)
    if max_repeat:
        text = re.sub(r"(.)\1{%d,}" % max_repeat, lambda m: m.group(1) * max_repeat, text)
    return re.sub(r"\s+", " ", text).strip()


def anonymize(conv: Conversation, replace_names_in_text: bool = True,
              min_name_length: int = 3) -> Conversation:
    """Replace author IDs with role tokens, also where a name is typed in the text."""
    mapping: dict[str, str] = {}
    for m in conv.messages:
        if m.author not in mapping:
            mapping[m.author] = role_token(len(mapping))

    name_re = None
    if replace_names_in_text:
        names = sorted((n for n in mapping if len(n) >= min_name_length), key=len, reverse=True)
        if names:
            name_re = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, names)) + r")(?!\w)",
                                 re.IGNORECASE)
            lower_map = {k.lower(): v for k, v in mapping.items()}

    msgs = []
    for m in conv.messages:
        text = m.text
        if name_re is not None:
            text = name_re.sub(lambda x: lower_map[x.group(1).lower()], text)
        msgs.append(replace(m, author=mapping[m.author], text=text))
    return replace(conv, messages=msgs)


def preprocess_conversation(conv: Conversation, cfg: dict) -> Conversation:
    pcfg = cfg.get("preprocessing", {})
    conv = replace(conv, messages=order_messages(conv.messages))
    # Normalize first so that placeholders are not confused with names,
    # then anonymize so that role tokens keep their upper-case form.
    msgs = [
        replace(m, text=normalize_text(m.text, pcfg.get("max_char_repeat", 3),
                                       pcfg.get("lowercase", True),
                                       conv.dataset in (pcfg.get("unescape_html") or [])))
        for m in conv.messages
    ]
    conv = replace(conv, messages=msgs)
    conv = anonymize(conv, pcfg.get("replace_author_names_in_text", True),
                     pcfg.get("min_name_length", 3))
    # Drop messages that are empty after normalization
    conv = replace(conv, messages=[m for m in conv.messages if m.text.strip()])
    return conv


def message_line(m: Message) -> str:
    """How a message is shown to text models: '[A] hello there'."""
    return f"{m.author} {m.text}"


def conversation_text(messages: list[Message], with_roles: bool = True) -> str:
    if with_roles:
        return "\n".join(message_line(m) for m in messages)
    return "\n".join(m.text for m in messages)
