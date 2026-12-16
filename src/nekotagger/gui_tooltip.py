"""Word-wrapped Qt tooltips for plain text."""

from __future__ import annotations

import re
from html import escape


def wrapped_tooltip(text: str) -> str:
    if not text:
        return ""
    # Qt wraps rich text at word boundaries. Give long tags and paths a fallback
    # break opportunity without forcing ordinary tags onto separate lines.
    text = re.sub(r"(\S{32})(?=\S)", r"\1" + "\u200b", text)
    body = escape(text).replace("\n", "<br>")
    return f"<qt>{body}</qt>"
