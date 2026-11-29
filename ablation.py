"""Run the Homework 4 ablations with the course runner and fixed generator."""

from __future__ import annotations

import argparse
import csv
from functools import partial
from itertools import islice, zip_longest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi, BM25Plus

import hw4


VARIANTS = {
    "B0": "Naive RAG",
    "V1": "Labelled table text",
    "V2": "Section-aware chunking",
    "V3": "Word tokenization",
    "V4": "BM25+ scorer",
    "V5": "Parsed metadata routing",
    "V6": "Focused query terms",
    "V7": "Per-company result interleaving",
    "V8": "Evidence-based abstention",
    "V9": "Compact fiscal-year rows (final)",
}


def _plain_table(table_html):
    return BeautifulSoup(table_html, "html.parser").get_text("\n", strip=True)


def _flat_chunks(file_name, html, *, labelled_tables):
    soup = BeautifulSoup(html, "html.parser")
    root = soup.body or soup
    metadata, _ = hw4._report_metadata(root, file_name)
    if labelled_tables:
        for table in root.find_all("table"):
            table.replace_with(hw4.table_to_text(str(table)))
    splitter = RecursiveCharacterTextSplitter(chunk_size=hw4.MAX_CHUNK_CHARS, chunk_overlap=100)
    return splitter.create_documents([root.get_text("\n", strip=True)], [metadata])


def _skip_parse(question):
    return {}


def _whitespace_tokens(text):
    return text.lower().split()


def _experimental_index(chunks, *, tokenize, scorer):
    documents = tuple(chunks)
    by_company = {}
    for i, chunk in enumerate(documents):
        company = hw4.company_key(chunk.metadata["company"])
        by_company.setdefault(company, []).append(i)
    return documents, scorer([tokenize(chunk.page_content) for chunk in documents]), by_company


def _experimental_retrieve(index, question, *, tokenize, route, focus, interleave):
    documents, ranker, by_company = index
    parsed = hw4.parse_query(question) if route else {}
    companies = parsed.get("companies", [])
    year = parsed.get("fiscal_year")
    company_keys = dict.fromkeys(hw4.company_key(company) for company in companies)
    pools = [by_company[key] for key in company_keys if key in by_company]
    if not pools:
        pools = [list(range(len(documents)))]
    if route:
        pools = [hw4._retrieval_candidates(documents, pool, parsed["doc_type"], year) or pool for pool in pools]
    terms = hw4._retrieval_query_terms(question, companies) if focus else tokenize(question)

    if interleave:
        ranked_pools = [hw4._rank_positions(documents, ranker, pool, terms, year) for pool in pools]
        ranked = (i for group in zip_longest(*ranked_pools) for i in group if i is not None)
    else:
        original_order = sorted(i for pool in pools for i in pool)
        ranked = iter(hw4._rank_positions(documents, ranker, original_order, terms, year))
    return [documents[i] for i in islice(ranked, hw4.MAX_RETRIEVED)]


def variant_functions(name):
    stage = list(VARIANTS).index(name)
    if stage < 2:
        chunk = partial(_flat_chunks, labelled_tables=stage == 1)
    elif stage < 9:
        chunk = partial(hw4._chunk_report, compact_rows=False)
    else:
        chunk = hw4.chunk_document

    hooks = {
        "table_to_text": hw4.table_to_text if stage else _plain_table,
        "chunk_document": chunk,
        "parse_query": hw4.parse_query if stage >= 5 else _skip_parse,
    }
    if stage < 8:
        tokenize = hw4._retrieval_tokens if stage >= 3 else _whitespace_tokens
        scorer = BM25Plus if stage >= 4 else BM25Okapi
        hooks["build_index"] = partial(_experimental_index, tokenize=tokenize, scorer=scorer)
        hooks["retrieve"] = partial(
            _experimental_retrieve, tokenize=tokenize, route=stage >= 5, focus=stage >= 6, interleave=stage >= 7
        )
    return hooks


def _read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _metrics(name, rows, elapsed, generator):
    answerable = [row for row in rows if row["category"] != "unanswerable"]
    unanswerable = [row for row in rows if row["category"] == "unanswerable"]
    if not answerable or not unanswerable:
        raise ValueError("The ablation requires labeled answerable and unanswerable questions.")
    return {
        "variant": name,
        "change": VARIANTS[name],
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall_hits": sum(row["retrieval_hit"] == "True" for row in answerable),
        "kept_answerable": sum(bool(row["retrieved"]) for row in answerable),
        "rejected_unanswerable": sum(not row["retrieved"] for row in unanswerable),
        "correct_answerable": sum(row["correct"] == "True" for row in answerable),
        "correct_total": sum(row["correct"] == "True" for row in rows),
        "generator_calls": generator["llm_calls"],
        "input_tokens": generator["llm_input_tokens"],
        "output_tokens": generator["llm_output_tokens"],
        "estimated_cost_usd": generator["cost_usd"],
        "wall_seconds": round(elapsed, 2),
    }


def run_variant(name, data_folder, output_dir):
    destination = output_dir / name / "results.csv"
    if destination.exists():
        raise FileExistsError(f"{destination} exists. Select a new output directory or an unfinished variant.")
    expected_ids = set(hw4.load_json(data_folder / "questions.json"))
    with TemporaryDirectory(prefix=f"{name}-", dir=output_dir) as temporary:
        results = Path(temporary) / "results.csv"
        usage = hw4.UsageTracker()
        generator = hw4.UsageTracker()
        hooks = variant_functions(name)
        print(f"\n{name} {VARIANTS[name]}", flush=True)
        start = perf_counter()
        with patch.multiple(hw4, **hooks, USAGE=usage, GENERATOR_USAGE=generator, _generator=None):
            with patch.object(sys, "argv", ["hw4.py", "--data-folder", str(data_folder), "--output", str(results)]):
                hw4.main()
        elapsed = perf_counter() - start
        rows = _read_rows(results)
        if len(rows) != len(expected_ids) or {row["id"] for row in rows} != expected_ids:
            raise RuntimeError(f"{name} produced an incomplete set of result rows.")
        failed = [row["id"] for row in rows if not row["answer"].strip() or row["valid"] != "True"]
        if failed or usage.llm_calls:
            raise RuntimeError(f"{name} encountered failed rows or unexpected solution calls: {failed}")
        metrics = _metrics(name, rows, elapsed, generator.summary())
        if metrics["generator_calls"] != sum(bool(row["retrieved"]) for row in rows):
            raise RuntimeError(f"{name} did not record a generator call for every nonempty retrieval.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        results.replace(destination)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", type=Path, default=Path("public_test"))
    parser.add_argument("--output-dir", type=Path, default=Path("ablation_results"))
    parser.add_argument("--variant", action="append", choices=VARIANTS)
    args = parser.parse_args()
    if not (args.data_folder / "ground_truth.json").is_file():
        parser.error("the data folder must contain ground_truth.json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = args.output_dir / "summary.csv"
    metrics = {row["variant"]: row for row in _read_rows(summary)} if summary.exists() else {}
    for variant in dict.fromkeys(args.variant or VARIANTS):
        metrics[variant] = run_variant(variant, args.data_folder, args.output_dir)
        with summary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metrics[variant]))
            writer.writeheader()
            writer.writerows(metrics[name] for name in VARIANTS if name in metrics)
    print(f"Wrote {summary}")


if __name__ == "__main__":
    main()
