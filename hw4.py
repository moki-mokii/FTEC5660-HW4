"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

from collections.abc import Iterator
from itertools import islice, zip_longest

from bs4 import BeautifulSoup, Tag
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25, BM25Plus


def _html_text(element: Tag) -> str:
    return " ".join(element.get_text().split())


def _table_span(cell: Tag, attribute: str, remaining: int) -> int:
    try:
        size = int(cell.get(attribute, 1))
    except (TypeError, ValueError):
        return 1
    return remaining if attribute == "rowspan" and size == 0 else max(1, min(size, remaining))


def _table_grid(rows: list[Tag]) -> list[dict[int, str]]:
    grid: list[dict[int, str]] = [{} for _ in rows]
    group_remaining = [0] * len(rows)
    group_end = len(rows)
    for offset in range(len(rows) - 1, -1, -1):
        if offset + 1 < len(rows) and rows[offset + 1].parent is not rows[offset].parent:
            group_end = offset + 1
        # Traverse spans only within their row group, including an explicit rowspan="0".
        group_remaining[offset] = group_end - offset
    for offset, row in enumerate(rows):
        column = 0
        for cell in row.find_all(("th", "td"), recursive=False):
            while column in grid[offset]:
                column += 1
            width = _table_span(cell, "colspan", 1000)
            height = _table_span(cell, "rowspan", group_remaining[offset])
            value = _html_text(cell)
            for expanded_row in grid[offset:offset + height]:
                for position in range(column, column + width):
                    expanded_row.setdefault(position, value)
            column += width
    return grid


_REPORT_TITLES = (
    ("annual_report", re.compile(r"\bannual\s+(?:financial\s+)?report\b", re.IGNORECASE)),
    ("earnings_call", re.compile(r"\b(?:earnings|results)\s+(?:conference\s+)?call\b", re.IGNORECASE)),
    ("research_report", re.compile(r"\b(?:results\s+review|(?:equity\s+)?research\s+(?:note|report))\b", re.IGNORECASE)),
)
_REPORT_BLOCKS = ("h1", "h2", "h3", "p", "li", "table")


def _report_metadata(root: Tag, file_name: str) -> tuple[dict[str, Any], Tag]:
    heading = root.find("h1")
    if heading is None or not _html_text(heading):
        raise ValueError(f"Missing company title in {file_name}")
    company = _html_text(heading)

    # Use the dated report title even if the publication date or forecasts name later years.
    for title in (root.select_one(".subtitle"), heading.find_next("h2"), heading.find_next("p")):
        if title is None:
            continue
        title_line, _, headline = _html_text(title).partition(":")
        for doc_type, pattern in _REPORT_TITLES:
            if not pattern.search(title_line):
                continue
            # A broker's headline after the colon may mention other years.
            year = _fiscal_year(title_line) or _fiscal_year(headline)
            if year is not None:
                ticker = r"\s*\([^()]+\)$" if doc_type != "annual_report" else r"\s*\([^()]+:[^()]+\)$"
                company = re.sub(ticker, "", company)
                return {
                    "source": file_name,
                    "company": company,
                    "fiscal_year": year,
                    "doc_type": doc_type,
                }, title
    raise ValueError(f"Missing dated report title in {file_name}")


def _report_blocks(container: Tag) -> Iterator[Tag]:
    for child in container.find_all(recursive=False):
        if child.name in _REPORT_BLOCKS or child.find(_REPORT_BLOCKS) is None:
            yield child
        else:
            yield from _report_blocks(child)


def _report_chunks(
    text: str, headings: tuple[str, ...], metadata: dict[str, Any], *, table: bool = False
) -> list[Document]:
    if not text:
        return []
    prefix = "\n".join(heading for heading in headings if heading)
    if len(prefix) > MAX_CHUNK_CHARS // 3:
        text = f"{prefix}\n{text}"
        prefix = ""
    if prefix:
        prefix += "\n"
    available = MAX_CHUNK_CHARS - len(prefix)
    if len(text) <= available:
        parts = [text]
    else:
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n", " ", ""],
            chunk_size=available,
            chunk_overlap=0 if table else 100,
        )
        parts = splitter.split_text(text)
    return [Document(page_content=prefix + part, metadata=metadata) for part in parts]


def _retrieval_tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


_RETRIEVAL_STOP_WORDS = frozenset(
    "which company companies had has have was were what who how is are did does do at on as in the of and or for a an to "
    "much more higher lower less larger smaller greater held hold report reported generate spend value usd hkd eur percent "
    "millions million billions billion end date quarter year fiscal fy its it from by with s than between versus vs whose".split()
)
_DATE_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DATE_DAY = r"[0-9]{1,2}(?:st|nd|rd|th)?"
_RETRIEVAL_DATE = re.compile(rf"\b(?:{_DATE_DAY} {_DATE_MONTH}|{_DATE_MONTH} {_DATE_DAY})\b")
_RETRIEVAL_YEAR = re.compile(r"(?:fy)?(?:19|20)[0-9]{2}[ae]?")
_RETRIEVAL_SYNONYMS = (
    (re.compile(r"\b(?:head\s?counts?|staff count)\b"), "employees"),
    (re.compile(r"\b(?:how many staff|number of staff)\b"), "employees"),
    (re.compile(r"\bheadquartered\b"), "headquarters"),
    (re.compile(r"\b(?:operating profit|profit from operations)\b"), "operating income"),
    (re.compile(r"\bnet (?:earnings|profit)\b"), "net income"),
    (re.compile(r"\bgross earnings\b"), "gross profit"),
    (re.compile(r"\b(?:long term|non current) debt\b"), "long term borrowings"),
    (re.compile(r"\b(?:shareholders?|stockholders?)(?: s)? equity\b"), "equity"),
    (re.compile(r"\b(?:share|stock) buybacks?(?: program(?:me)?)?\b"), "share repurchase programme"),
    (re.compile(r"\b(?:cfo|finance chief|led finance)\b"), "chief financial officer"),
    (re.compile(r"\bceo\b"), "chief executive officer"),
    (re.compile(r"\bsigned (?:the )?audit\b"), "independent auditor"),
    (re.compile(r"\bexternal auditor\b"), "independent auditor"),
)


def _retrieval_query_terms(question: str, companies: list[str]) -> list[str]:
    tokens = _retrieval_tokens(question)
    text = " ".join(_retrieval_tokens(_QUERY_FY.sub(" ", question)))
    names = sorted((" ".join(_retrieval_tokens(company)) for company in companies), key=len, reverse=True)
    for name in names:
        if name:
            text = re.sub(rf"\b{re.escape(name)}\b", " ", text)
    text = _RETRIEVAL_DATE.sub(" ", text)
    for alias, metric in _RETRIEVAL_SYNONYMS:
        text = alias.sub(metric, text)
    if _QUERY_RATE.search(question):
        text = re.sub(r"\brate\b", "rating", text)
    return [
        token for token in text.split()
        if token not in _RETRIEVAL_STOP_WORDS and not _RETRIEVAL_YEAR.fullmatch(token)
    ] or tokens


def _retrieval_candidates(
    documents: tuple[Document, ...], positions: list[int], doc_type: str, year: int | None
) -> list[int]:
    same_type = [i for i in positions if documents[i].metadata.get("doc_type") == doc_type]
    if not same_type and doc_type != "annual_report" and any(documents[i].metadata.get("doc_type") for i in positions):
        return []
    if not same_type or year is None:
        return same_type or positions
    if doc_type == "annual_report":
        # Annual tables can also contain the previous fiscal year.
        return [
            i for i in same_type if documents[i].metadata.get("fiscal_year") in (year, year + 1)
        ]

    # A call or research report can discuss fiscal periods other than its own reporting year.
    period = re.compile(
        rf"\b(?:(?:fy[\s-]*|fiscal(?:\s+year)?\s+){year}[ae]?|"
        rf"{year}\s+(?:guidance|forecast|estimates?|outlook))\b",
        re.IGNORECASE,
    )
    sources = {
        documents[i].metadata.get("source") for i in same_type
        if documents[i].metadata.get("fiscal_year") == year or period.search(documents[i].page_content)
    }
    return [i for i in same_type if documents[i].metadata.get("source") in sources]


def _rank_positions(
    documents: tuple[Document, ...], ranker: BM25, positions: list[int], terms: list[str], year: int | None
) -> list[int]:
    scores = ranker.get_batch_scores(terms, positions)
    ranked = sorted(
        zip(positions, scores, strict=True),
        key=lambda match: (match[1], year is not None and documents[match[0]].metadata.get("fiscal_year") == year),
        reverse=True,
    )
    return [position for position, _ in ranked]


_EVIDENCE_FILLER = frozenset(
    "announce announced city firm earn give gives gave set assigns disclose disclosed say said large many amount "
    "according name number served serves signed employ employed".split()
)
_EVIDENCE_TYPE_CUES = {
    "earnings_call": frozenset(
        "call earnings results conference management guided guide guidance fourth q4 q3 q2 q1 first second third quarterly".split()
    ),
    "research_report": frozenset(
        "forecast forecasts forecasted projected projects estimate estimates predict predictions review results investment note".split()
    ),
}
_QUANTITY_QUERY = re.compile(
    r"\b(?:how\s+(?:much|many|large)|in\s+(?:usd|hkd|eur|gbp|percent|millions|billions))\b", re.IGNORECASE
)
_UNDISCLOSED = re.compile(
    r"\b(?:not|never)\s+(?:(?:separately|publicly|explicitly)\s+)?"
    r"(?:disclos(?:e|es|ed)|report(?:s|ed)?|publish(?:es|ed)?|provid(?:e|es|ed)|available)\b",
    re.IGNORECASE,
)
_EVIDENCE_YEAR = re.compile(r"(?<![\w,.])(?:fy\s*)?(?:19|20)[0-9]{2}[ae]?(?![\d\w,]|\.\d)")
_EVIDENCE_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?![\w.])")
_TABLE_YEAR = re.compile(r"(?<!\d)(?:19|20)[0-9]{2}(?!\d)")


def _evidence_word(word: str) -> str:
    if word in {"audited", "auditor", "auditors"}:
        return "audit"
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("xes", "sses", "ches", "shes")):
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _dated_table_cells(line: str) -> Iterator[tuple[int, str]]:
    for field in line.split(" | ")[1:]:
        heading, colon, _ = field.partition(":")
        period = _TABLE_YEAR.search(heading)
        if colon and period:
            yield int(period[0]), field


def _has_numeric_evidence(line: str, year: int | None, require_period: bool) -> bool:
    dated = list(_dated_table_cells(line)) if year is not None else []
    if dated:
        return any(period == year and _EVIDENCE_NUMBER.search(field.partition(":")[2]) for period, field in dated)
    if require_period and not any(int(match[0]) == year for match in _TABLE_YEAR.finditer(line)):
        return False
    if any(_EVIDENCE_NUMBER.search(field.partition(":")[2]) for field in line.split(" | ")[1:]):
        return True
    text = _EVIDENCE_YEAR.sub(" ", _RETRIEVAL_DATE.sub(" ", line.casefold()))
    text = re.sub(r"^\d+\.\s+", "", text)
    return bool(_EVIDENCE_NUMBER.search(text))


def _supports_retrieval(chunk: Document, terms: set[str], numeric: bool, year: int | None) -> bool:
    words: set[str] = set()
    has_value = False
    prior_year = year is not None and chunk.metadata.get("doc_type") == "annual_report" and chunk.metadata.get("fiscal_year") != year
    for line in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", chunk.page_content):
        if _UNDISCLOSED.search(line):
            continue
        matching = terms.intersection(_evidence_word(word) for word in _retrieval_tokens(line))
        words.update(matching)
        if numeric and matching and not has_value:
            has_value = _has_numeric_evidence(line, year, prior_year)

    # A few incidental matches are weak evidence for a specific metric.
    return len(words) * 5 >= len(terms) * 4 and (has_value or not numeric)


def _compact_table_rows(lines: list[str], headings: tuple[str, ...], metadata: dict[str, Any]) -> Iterator[Document]:
    for line in lines:
        label = line.partition(" | ")[0]
        for period, field in _dated_table_cells(line):
            if _EVIDENCE_NUMBER.search(field.partition(":")[2]):
                row_metadata = {**metadata, "table_period": period}
                yield from _report_chunks(f"{label} | {field}", headings, row_metadata, table=True)


def _direct_table_match(rows: list[Document], terms: set[str], year: int) -> Document | None:
    matches: list[tuple[tuple[bool, int, bool], Document]] = []
    for row in rows:
        headings, _, line = row.page_content.rpartition("\n")
        label, separator, _ = line.partition(" | ")
        if not separator:
            continue
        label_terms = {_evidence_word(word) for word in _retrieval_tokens(label)} - _RETRIEVAL_STOP_WORDS
        scoped_label = label_terms if "total" in terms else label_terms - {"total"}
        if not scoped_label or not scoped_label <= terms:
            continue
        context_terms = {_evidence_word(word) for word in _retrieval_tokens(headings)}
        if terms <= label_terms | context_terms:
            matches.append(((row.metadata.get("fiscal_year") == year, len(scoped_label), label_terms == terms), row))
    best = max(matches, key=lambda match: match[0], default=None)
    return best[1] if best else None


_QUERY_FY = re.compile(
    r"\b(?:FY[\s-]*|fiscal(?:\s+year)?\s+)([0-9]{4})(?!\d)(?:\s*[-–—/]\s*([0-9]{4}|[0-9]{2})(?!\d))?",
    re.IGNORECASE,
)
_QUERY_YEAR = re.compile(r"\b((?:19|20)[0-9]{2})\b")
_QUERY_CALL = re.compile(
    r"\b(?:(?:earnings|results)(?:[\s-]+conference)?|quarterly|(?:first|second|third|fourth)[\s-]+quarter|"
    r"q[1-4](?:\s+fy\s*[0-9]{4})?)[\s-]+calls?\b",
    re.IGNORECASE,
)
_QUERY_RESEARCH = re.compile(
    r"\b(?:results[\s-]+reviews?|research\s+(?:reports?|notes?)|brokers?'\s+notes?|"
    r"target\s+price|price\s+target|(?:investment|stock)\s+rating|(?:what|which)\s+rating\s+(?:does|did)|"
    r"(?:broker(?:age)?|analyst)(?:'s)?\s+(?:rating|forecast))\b",
    re.IGNORECASE,
)
_QUERY_FORECAST = re.compile(
    r"\b(?:does|did)\s+(?P<source>[^,?!:]+?)\s+(?:forecast|project|estimate|predict)\s+for\b",
    re.IGNORECASE,
)
_QUERY_RATE = re.compile(
    r"\bhow\s+(?:does|did)\s+[^,?!:]+?\s+rate\s+(?!(?:change|rise|fall|increase|decrease|compare|move|differ)\b)",
    re.IGNORECASE,
)
_QUERY_ATTRIBUTED_FORECAST = re.compile(
    r"\baccording\s+to\s+(?P<source>[^,;?!]+)[,;][^?]*?\b(?:forecasts?|estimates?|projections?)\b",
    re.IGNORECASE,
)
_QUERY_BROKER = re.compile(
    r"\b(?:broker(?:age)?|analyst|research|securities|capital|advisory|advis[eo]rs?|partners)\b", re.IGNORECASE
)
_QUERY_TARGET = re.compile(
    r"\b(?:for|(?:gives?|rates?|assigns?|covers?)(?:\s+to)?)\s+(?:the\s+(?:shares\s+of\s+)?)?", re.IGNORECASE
)
_QUERY_AUDIT_TARGET = re.compile(r"\b(?:audit(?:ed|s)?|auditor\s+(?:of|for))\s+", re.IGNORECASE)
_QUERY_COMPARISON = re.compile(
    r"(?:\bdid\b|\bwhose\b|\bwhich\s+(?:company|had|held|reported)\b|\b(?:compare|between|versus|vs)\b)",
    re.IGNORECASE,
)
_COMPARISON_CHOICES = re.compile(r"\s+(?:or|versus|vs\.?)\s+", re.IGNORECASE)
_QUERY_WORD = re.compile(r"[^\W\d_][^\W_]*(?:[-'][^\W_]+)*")
_NAME_JOIN = re.compile(r"\s*(?:&\s*|(?:and|of|the|de|van|von)\s+)*", re.IGNORECASE)
_QUERY_NON_NAMES = set(
    "what which who how when where whose why in on at as for by from or and the a an both between compare versus vs "
    "does did do is are was were has have had would could can should usd hkd eur gbp fy q1 q2 q3 q4 "
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
_QUERY_ROLE = re.compile(
    r"\b(?:chief\s+(?:executive|financial|operating|technology|investment)\s+officer|CEO|CFO|COO|CTO)\b",
    re.IGNORECASE,
)
_QUERY_POSSESSIVE = re.compile(r"\.?'(?:s\b|(?=\W|$))", re.IGNORECASE)
_QUERY_NAME_END = re.compile(
    r"[,;:?!]|\.?'(?:s\b|(?=\W|$))|\s+(?:according\s+to|as\s+(?:of|set|reported|estimated)|in|at|on|by|from|for)\b",
    re.IGNORECASE,
)
_QUERY_NAME_FILLER = re.compile(r"^(?:it|its|they|their|a|an|the|fy\b|fy\d|fiscal\s+year)\b", re.IGNORECASE)
_QUERY_COMPANY_PHRASES = (
    re.compile(
        r"\b(?:what\s+(?:was|were|is|are)|who\s+(?:was|is))\s+(?:the\s+value\s+of\s+)?(.+?)\.?'(?:s\b|(?=\W|$))",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:did|does)\s+(.+?)\s+(?:hold|report|generate|earn|spend|disclose|announce|have|post|employ)\b", re.IGNORECASE),
    re.compile(r"\b(?:is|was)\s+(.+?)\s+(?:headquartered|based|incorporated)\b", re.IGNORECASE),
    re.compile(r"\bled\s+finance\s+at\s+([^,;:?!]+)", re.IGNORECASE),
)


def _fiscal_year(text: str) -> int | None:
    if match := _QUERY_FY.search(text):
        first = int(match[1])
        last = match[2]
        if last is None:
            return first
        if len(last) == 4:
            return int(last)
        end = first // 100 * 100 + int(last)
        return end if end >= first else end + 100
    bare_year = _QUERY_YEAR.search(text)
    return int(bare_year[1]) if bare_year else None


def _query_names(text: str) -> list[tuple[str, int, int]]:
    groups: list[tuple[int, int]] = []
    for word in _QUERY_WORD.finditer(text):
        name = re.sub(r"'s$", "", word.group(), flags=re.IGNORECASE)
        if not name[0].isupper() or name.casefold() in _QUERY_NON_NAMES or _QUERY_FY.fullmatch(name):
            continue
        start, end = word.start(), word.start() + len(name)
        if groups and _NAME_JOIN.fullmatch(text[groups[-1][1]:start]):
            groups[-1] = (groups[-1][0], end)
        else:
            groups.append((start, end))
    return [(text[start:end], start, end) for start, end in groups]


def _question_target(question: str, cue: re.Pattern[str]) -> str:
    fallback = ""
    for match in cue.finditer(question):
        phrase = _QUERY_NAME_END.split(question[match.end():], maxsplit=1)[0].strip(" .")
        if not phrase or not phrase[0].isalpha() or _QUERY_NAME_FILLER.match(phrase) or _QUERY_FY.search(phrase):
            continue
        names = _query_names(phrase)
        if names and names[0][1] == 0:
            return names[0][0]
        if not fallback and not names:
            fallback = phrase
    return fallback


def _question_companies(question: str, doc_type: str) -> list[str]:
    if _QUERY_COMPARISON.search(question):
        _, colon, tail = question.rpartition(":")
        lead = re.search(r"\b(?:between|compare)\s+", question, re.IGNORECASE)
        choices = tail if colon else question[lead.end():] if lead else question
        if lead and not colon:
            choices = re.split(r"[,;]\s+(?=(?:which|who|what|did|had|held)\b)", choices, maxsplit=1, flags=re.IGNORECASE)[0]
        options = _COMPARISON_CHOICES.split(choices)
        if len(options) == 1 and (colon or lead):
            options = re.split(r"\s+and\s+", choices, flags=re.IGNORECASE)
        if len(options) > 1:
            names = []
            for option in options:
                if found := _query_names(option):
                    names.append(found[0][0])
                elif colon or lead:
                    names.append(_QUERY_NAME_END.split(option, maxsplit=1)[0].strip(" ."))
            names = [name for name in names if name]
            if len(names) > 1:
                return names

    if doc_type == "research_report":
        # The subject of "does ... forecast" is the broker. Look for the target after the verb.
        if target := _question_target(question, _QUERY_TARGET):
            return [target]

    names = _query_names(_QUERY_ROLE.sub(lambda match: " " * len(match.group()), question))
    for name, _, end in names:
        if _QUERY_POSSESSIVE.match(question, end):
            return [name]
    if _QUERY_AUDIT_TARGET.search(question):
        if target := _question_target(question, _QUERY_AUDIT_TARGET):
            return [target]
    if names:
        return [names[0][0]]

    # These grammatical cues can identify an entity even when the question is lowercased.
    for pattern in _QUERY_COMPANY_PHRASES:
        if match := pattern.search(question):
            return [match.group(1).strip()]
    if target := _question_target(question, _QUERY_TARGET):
        return [target]
    return []


def _chunk_report(file_name: str, html: str, *, compact_rows: bool) -> list[Document]:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.body or soup
    for element in root.select("nav, script, style, template"):
        element.decompose()
    for line_break in root.find_all("br"):
        line_break.replace_with(" ")
    metadata, title = _report_metadata(root, file_name)

    chunks: list[Document] = []
    paragraphs: list[str] = []
    headings = ("", "")

    def flush_prose() -> None:
        chunks.extend(_report_chunks("\n".join(paragraphs), headings, metadata))
        paragraphs.clear()

    for block in _report_blocks(root):
        if block.name == "table":
            flush_prose()
            lines = table_to_text(str(block)).splitlines()
            caption = block.find("caption", recursive=False)
            table_headings = headings
            if caption and len(lines) > 1:
                table_headings = (*headings, lines[0])
                lines = lines[1:]
            chunks.extend(_report_chunks("\n".join(lines), table_headings, metadata, table=True))
            if compact_rows and metadata["doc_type"] == "annual_report":
                chunks.extend(_compact_table_rows(lines, table_headings, metadata))
            continue

        text = _html_text(block)
        if not text:
            continue
        if block.name in ("h2", "h3") and block is not title:
            flush_prose()
            headings = (text, "") if block.name == "h2" else (headings[0], text)
        else:
            paragraphs.append(text)

    flush_prose()
    return chunks


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    ### YOUR CODE HERE
    table = BeautifulSoup(table_html, "html.parser").find("table")
    if table is None:
        return ""
    for line_break in table.find_all("br"):
        line_break.replace_with(" ")

    caption = table.find("caption", recursive=False)
    lines = [_html_text(caption)] if caption else []
    rows = [row for row in table.find_all("tr") if row.find_parent("table") is table]
    if not rows:
        return "\n".join(lines)

    thead = table.find("thead", recursive=False)
    header_rows = [row for row in rows if row.parent is thead] if thead else []
    if header_rows:
        body_rows = [row for row in rows if row.parent is not thead]
    else:
        header_rows, body_rows = rows[:1], rows[1:]
    headers: dict[int, list[str]] = {}
    for row in _table_grid(header_rows):
        for position, value in row.items():
            labels = headers.setdefault(position, [])
            if value and value not in labels:
                labels.append(value)
    for row, positions in zip(body_rows, _table_grid(body_rows), strict=True):
        cells = row.find_all(("th", "td"), recursive=False)
        if not cells:
            continue
        label = positions.get(0, "")
        if len(cells) == 1 and _table_span(cells[0], "colspan", 1000) > 1:
            if label:
                lines.append(label)
            continue
        line = label
        for column, value in sorted(positions.items()):
            if not column or not value:
                continue
            header = " / ".join(headers.get(column, ()))
            field = f"{header}: {value}" if header else value
            if line != label and len(line) + len(field) + len(" | ") > MAX_LINE_CHARS:
                lines.append(line)
                line = label
            line = f"{line} | {field}" if line else field
        if line:
            lines.append(line)

    return "\n".join(lines)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    ### YOUR CODE HERE
    return _chunk_report(file_name, html, compact_rows=True)


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    ### YOUR CODE HERE
    question = unicodedata.normalize("NFKC", question).replace("’", "'")
    doc_type = "annual_report"
    if _QUERY_CALL.search(question):
        doc_type = "earnings_call"
    else:
        forecast = _QUERY_FORECAST.search(question)
        attributed = _QUERY_ATTRIBUTED_FORECAST.search(question)
        if (
            _QUERY_RESEARCH.search(question)
            or _QUERY_RATE.search(question)
            or (forecast and _QUERY_BROKER.search(forecast["source"]))
            or (attributed and not _REPORT_TITLES[0][1].search(attributed["source"]))
        ):
            doc_type = "research_report"
    return {
        "companies": _question_companies(question, doc_type),
        "fiscal_year": _fiscal_year(question),
        "doc_type": doc_type,
    }


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    ### YOUR CODE HERE
    documents = tuple(chunk for chunk in chunks if "table_period" not in chunk.metadata)
    tokenized_chunks = [_retrieval_tokens(chunk.page_content) for chunk in documents]
    ranker = BM25Plus(tokenized_chunks) if any(tokenized_chunks) else None
    by_company: dict[str, list[int]] = {}
    for position, chunk in enumerate(documents):
        company = company_key(chunk.metadata.get("company", ""))
        by_company.setdefault(company, []).append(position)
    table_rows: dict[tuple[str, int], list[Document]] = {}
    for chunk in chunks:
        if (period := chunk.metadata.get("table_period")) is not None:
            key = (company_key(chunk.metadata.get("company", "")), period)
            table_rows.setdefault(key, []).append(chunk)
    return documents, ranker, by_company, table_rows


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    ### YOUR CODE HERE
    documents, ranker, by_company, table_rows = index
    if ranker is None or not question.strip():
        return []

    parsed = parse_query(question)
    companies = dict.fromkeys(company_key(name) for name in parsed["companies"])
    if any(company not in by_company for company in companies):
        return []
    pools = [by_company[company] for company in companies if company in by_company]
    if not pools:
        pools = [list(range(len(documents)))]
    terms = _retrieval_query_terms(question, parsed["companies"])
    year = parsed["fiscal_year"]
    doc_type = parsed["doc_type"]
    ignored = _EVIDENCE_FILLER | _EVIDENCE_TYPE_CUES.get(doc_type, frozenset())
    evidence_terms = {_evidence_word(term) for term in terms if term not in ignored}
    if not evidence_terms:
        return []
    numeric = bool(_QUANTITY_QUERY.search(question)) or len(companies) > 1
    if numeric and doc_type == "annual_report" and year is not None and 0 < len(companies) <= MAX_RETRIEVED:
        direct = [
            row for company in companies
            if (row := _direct_table_match(table_rows.get((company, year), []), evidence_terms, year)) is not None
        ]
        if len(direct) == len(companies):
            return direct

    ranked_pools: list[list[int]] = []
    for pool in pools:
        candidates = _retrieval_candidates(documents, pool, doc_type, year)
        if not candidates:
            return []
        positions = _rank_positions(documents, ranker, candidates, terms, year)
        support = next((
            offset for offset, position in enumerate(positions)
            if _supports_retrieval(documents[position], evidence_terms, numeric, year)
        ), None)
        if support is None:
            return []
        if support >= MAX_RETRIEVED // len(pools):
            positions.insert(0, positions.pop(support))
        ranked_pools.append(positions)

    # Interleave company results so one side of a comparison cannot take all slots.
    ranked_positions = (position for group in zip_longest(*ranked_pools) for position in group if position is not None)
    return [documents[position] for position in islice(ranked_positions, MAX_RETRIEVED)]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
