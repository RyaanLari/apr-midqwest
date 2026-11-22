"""Recover whole WikiText-2 articles from the pinned raw-v1 transport rows."""

from dataclasses import dataclass
import re


TITLE_ROW = re.compile(r"^[ \t]*=[ \t]+[^=\r\n].*?[ \t]+=[ \t]*$")


@dataclass(frozen=True)
class Article:
    first_row: int
    last_row: int
    heading: str
    text: str


def articles(rows):
    """Return one-based inclusive source spans, keeping all body bytes and blanks."""
    rows = list(rows)
    starts = []
    for i, text in enumerate(rows):
        if not TITLE_ROW.fullmatch(text.rstrip("\r\n")):
            continue
        before_is_blank = i == 0 or not rows[i - 1].strip()
        after_is_blank = i + 1 < len(rows) and not rows[i + 1].strip()
        if before_is_blank and after_is_blank:
            starts.append(i)
    if not starts or any(text.strip() for text in rows[:starts[0]]):
        raise ValueError("Missing article or nonempty unassigned preamble")
    for start, end in zip(starts, starts[1:] + [len(rows)]):
        title = rows[start].strip()[1:-1].strip()
        text = "".join(row if row.endswith("\n") else row + "\n" for row in rows[start:end])
        yield Article(start + 1, end, title, text)
