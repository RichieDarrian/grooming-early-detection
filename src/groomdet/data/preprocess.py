"""Preprocessing of one conversation, in this order

1. Sort the messages by time, with the original line as tie-breaker.
2. Normalize the text, with HTML entities back to characters (datasets listed in ``unescape_html``),
   URL / e-mail / number placeholders, lower-case, and characters repeated more than three
   times shortened. Emoticons, punctuation, and stopwords stay, because they carry style.
3. Replace author IDs with role tokens [A], [B], ... in order of appearance, also where a
   name is typed inside a message, so names cannot leak the label.
4. Drop messages that are empty after normalization.
"""

from __future__ import annotations

import html
import re
import string
from dataclasses import replace

from .schema import Conversation, Message

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
NUM_RE = re.compile(r"(?<![<:;=])\b\d+(?:[.,]\d+)*\b")  # not the digit of an emoticon such as "<3" or ":3"
TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?\s*$", re.IGNORECASE)
# HTML entities such as &apos or &#39, always closed by a semicolon
ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z][a-z0-9]*);", re.IGNORECASE)
URL_TOKEN, EMAIL_TOKEN, NUM_TOKEN = "<url>", "<email>", "<num>"
MINUTES_PER_DAY = 24 * 60


def parse_minutes(time: str | None) -> float | None:
    """"14:40" or "2:40 pm" -> 880.0 minutes after midnight, None if it is not a valid time."""
    match = TIME_RE.match(time or "")
    if not match:
        return None
    hour, minute, am_pm = int(match.group(1)), int(match.group(2)), (match.group(4) or "").lower()
    if am_pm == "pm" and hour < 12:
        hour += 12
    if am_pm == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None
    return float(hour * 60 + minute)


def order_messages(messages: list[Message]) -> list[Message]:
    """Sort messages by time.

    Time stamps only have hours and minutes, so a plain sort would scramble a conversation that
    passes midnight. A running clock is used instead. When the time jumps back by more than 12
    hours, a new day has started. A message without a valid time keeps the clock of the message
    before it, and equal clocks keep the original line order.
    """
    by_line = sorted(messages, key=lambda m: (m.line is None, m.line or 0))
    clock, day, previous = [], 0, None
    for msg in by_line:
        minutes = parse_minutes(msg.time)
        if minutes is None:
            clock.append(clock[-1] if clock else 0.0)
            continue
        if previous is not None and minutes < previous - MINUTES_PER_DAY / 2:
            day += 1
        previous = minutes
        clock.append(day * MINUTES_PER_DAY + minutes)
    order = sorted(range(len(by_line)), key=lambda i: (clock[i], i))
    return [by_line[i] for i in order]


def role_token(index: int) -> str:
    """[A] ... [Z], then [P27], [P28], ... for very large group chats."""
    return f"[{string.ascii_uppercase[index]}]" if index < 26 else f"[P{index + 1}]"


def unescape_entities(text: str) -> str:
    """"don&apos;t" -> "don't". Two passes, because some PAN12 text is escaped twice (&amp;apos;)."""
    for _ in range(2):
        text = ENTITY_RE.sub(lambda entity: html.unescape(entity.group(0)), text)
    return text


def normalize_text(text: str, max_repeat: int = 3, lowercase: bool = True, unescape_html: bool = False) -> str:
    if unescape_html:  # first, so that "&lt;3" becomes the emoticon "<3" before numbers are replaced
        text = unescape_entities(text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = URL_RE.sub(f" {URL_TOKEN} ", text)
    text = EMAIL_RE.sub(f" {EMAIL_TOKEN} ", text)
    if lowercase:
        text = text.lower()
    text = NUM_RE.sub(NUM_TOKEN, text)
    text = re.sub(rf"(.)\1{{{max_repeat},}}", lambda run: run.group(1) * max_repeat, text)
    return re.sub(r"\s+", " ", text).strip()


def anonymize(conv: Conversation, replace_names_in_text: bool = True, min_name_length: int = 3) -> Conversation:
    """Replace author IDs with role tokens, also where a name (of at least ``min_name_length``
    characters, so short names such as "a" do not replace ordinary words) is typed in a message."""
    role_of = {}
    for msg in conv.messages:
        role_of.setdefault(msg.author, role_token(len(role_of)))

    names = sorted((name for name in role_of if len(name) >= min_name_length), key=len, reverse=True)
    name_re = None
    if replace_names_in_text and names:  # longest names first, so "bob1" is not matched as "bob"
        name_re = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, names)) + r")(?!\w)", re.IGNORECASE)
        role_of_lower = {name.lower(): role for name, role in role_of.items()}

    messages = []
    for msg in conv.messages:
        text = msg.text
        if name_re is not None:
            text = name_re.sub(lambda name: role_of_lower[name.group(1).lower()], text)
        messages.append(replace(msg, author=role_of[msg.author], text=text))
    return replace(conv, messages=messages)


def preprocess_conversation(conv: Conversation, cfg: dict) -> Conversation:
    """All steps of the module docstring with the settings of ``cfg["preprocessing"]``.
    A missing setting falls back to the defaults of ``normalize_text`` and ``anonymize``."""
    settings = cfg["preprocessing"]
    unescape_html = conv.dataset in (settings.get("unescape_html") or [])
    # Normalize before anonymizing, so that lower-casing does not touch the role tokens
    messages = [replace(msg, text=normalize_text(msg.text, settings.get("max_char_repeat", 3),
                                                 settings.get("lowercase", True), unescape_html))
                for msg in order_messages(conv.messages)]
    conv = anonymize(replace(conv, messages=messages), settings.get("replace_author_names_in_text", True),
                     settings.get("min_name_length", 3))
    return replace(conv, messages=[msg for msg in conv.messages if msg.text.strip()])


def message_line(msg: Message) -> str:
    """How a message is shown to the text models, e.g. "[A] hello there"."""
    return f"{msg.author} {msg.text}"


def conversation_text(messages: list[Message], with_roles: bool = True) -> str:
    return "\n".join(message_line(m) if with_roles else m.text for m in messages)
