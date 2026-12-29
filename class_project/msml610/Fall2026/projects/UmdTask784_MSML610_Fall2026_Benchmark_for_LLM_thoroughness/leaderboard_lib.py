"""
Build the leaderboard file of the website from the result rows.

The leaderboard has two tracks, 5,000 and 40,000 lines. Each track is the
same 20 documents as the claude-haiku-5-5 rows of E1 (`e1_bare.jsonl`,
`e1_docparams.jsonl`, `e1_docparams_5k.jsonl`): bare `except:` with N = 10
and N = 100, and docstring parameters with N = 10 and N = 100 (N = 30 at
5,000 lines), 5 documents each. Other documents in the result files, such as
the extra Haiku documents of the paper, don't count.

A model is ranked in a track only when it has an answer for all 20
documents. Rows that change the plain list-mode request (another effort
level, rotated or chunked documents, the self-report prompt) don't count
either.

Models are ranked by F1, not by recall: a model that lists every line of the
file has a recall of 1.0. F1 of one document is the harmonic mean of its
precision and recall, 2 * hits / (2 * hits + misses + false positives), and
0 when nothing was found. The F1 of a track is the mean over its 20
documents, so every document weighs the same. An unreadable answer (cut off
at the output limit, or with no list the scorer can read) finds nothing, so
it counts as F1 0 and recall 0.

Example:

> python leaderboard_lib.py --results saved_results/*.jsonl \
    --models leaderboard_models.json --out website/leaderboard.json

Import as:

import leaderboard_lib as leadlib
"""

import argparse
import datetime
import json
import logging
import os
import random
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_LOG = logging.getLogger(__name__)

# A document is (rule, lines, N, seed): the same seed always builds the same
# document from the pinned corpus. At 5,000 lines with N = 30 some seeds hold
# fewer than 30 docstrings, so the E1 grid skipped them.
_SEEDS = (0, 1, 2, 3, 4)
TRACKS: Dict[str, Dict[str, Any]] = {
    "5k": {
        "lines": 5000,
        "cells": [
            ("bare_except", 10, _SEEDS),
            ("bare_except", 100, _SEEDS),
            ("docstring_params", 10, _SEEDS),
            ("docstring_params", 30, (0, 2, 3, 6, 7)),
        ],
    },
    "40k": {
        "lines": 40000,
        "cells": [
            ("bare_except", 10, _SEEDS),
            ("bare_except", 100, _SEEDS),
            ("docstring_params", 10, _SEEDS),
            ("docstring_params", 100, _SEEDS),
        ],
    },
}
# Columns that mark a variant of the plain list-mode request.
_VARIANTS = ("effort", "rotate", "chunk_lines", "self_report")

Doc = Tuple[str, int, int, int]


def track_documents(track: str) -> List[Doc]:
    """
    Return the documents of a track as (rule, lines, N, seed).
    """
    spec = TRACKS[track]
    return [
        (rule, spec["lines"], n, seed)
        for rule, n, seeds in spec["cells"]
        for seed in seeds
    ]


def _is_plain(row: Dict[str, Any]) -> bool:
    """
    Return whether a row is the plain list-mode request (no variant set).
    """
    if row.get("status") != "ok" or row.get("mode") != "list":
        return False
    return not any(row.get(column) for column in _VARIANTS)


def load_rows(paths: Sequence[str]) -> List[Dict[str, Any]]:
    """
    Return the plain answered rows of the result files.

    A request found in several files (same cache key) is kept once. Each row
    gets `_file`, the file it came from.
    """
    rows, seen = [], set()
    for path in sorted(paths):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not _is_plain(row):
                    continue
                key = row.get("key")
                if key is not None and key in seen:
                    continue
                seen.add(key)
                row["_file"] = path
                rows.append(row)
    return rows


def doc_of(row: Dict[str, Any]) -> Doc:
    """
    Return the document of a row as (rule, lines, N, seed).
    """
    rule = row.get("rule") or "bare_except"
    return (rule, int(row["L"]), int(row["n"]), int(row["seed"]))


def is_unreadable(row: Dict[str, Any]) -> bool:
    """
    Return whether the answer could not be scored: cut off at the output
    limit, or with no list the scorer can read.
    """
    return bool(row.get("truncated")) or row.get("answer_ok") is False


def doc_f1(row: Dict[str, Any]) -> float:
    """
    Return the F1 of one answer: 2 * hits / (2 * hits + misses + false
    positives), 0 when nothing was found.
    """
    hits = len(row.get("hit_lines") or [])
    misses = len(row.get("missed_lines") or [])
    fps = len(row.get("fp_lines") or [])
    if hits == 0:
        return 0.0
    return 2 * hits / (2 * hits + misses + fps)


def doc_recall(row: Dict[str, Any]) -> float:
    """
    Return the recall of one answer: hits / (hits + misses).
    """
    hits = len(row.get("hit_lines") or [])
    misses = len(row.get("missed_lines") or [])
    return hits / (hits + misses) if hits + misses else 0.0


def call_price(
    price: Optional[Dict[str, float]], input_tokens: float, output_tokens: float
) -> Optional[float]:
    """
    Return the list price in $ of one call, or None without prices.

    :param price: $ per million tokens, `input` and `output`, plus
        `input_above` and `output_above` for prompts of more than `step`
        input tokens when the model has a higher long-prompt rate
    """
    if not price:
        return None
    rate_in, rate_out = price["input"], price["output"]
    if "step" in price and input_tokens > price["step"]:
        rate_in, rate_out = price["input_above"], price["output_above"]
    return (input_tokens * rate_in + output_tokens * rate_out) / 1e6


def file_date(path: str) -> str:
    """
    Return the date (YYYY-MM-DD) a result file was last committed, or its
    modification date when it is not committed.
    """
    try:
        out = subprocess.run(
            ["git", "log", "-1", "--format=%cs", "--", os.path.basename(path)],
            cwd=os.path.dirname(os.path.abspath(path)),
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        out = ""
    if out:
        return out
    mtime = os.path.getmtime(path)
    return datetime.date.fromtimestamp(mtime).isoformat()


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def bootstrap_ci(
    values: Sequence[float], *, n_boot: int = 10_000, seed: int = 0
) -> Tuple[float, float]:
    """
    Return the 95% bootstrap interval of the mean, resampling documents.
    """
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_boot)
    )
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def score_track(
    rows: Sequence[Dict[str, Any]],
    track: str,
    models: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Return the ranked rows of a track, plus the models still missing
    documents.
    """
    docs = track_documents(track)
    wanted = set(docs)
    by_model: Dict[str, Dict[Doc, Dict[str, Any]]] = {}
    for row in rows:
        doc = doc_of(row)
        if doc not in wanted:
            continue
        found = by_model.setdefault(row["model"], {})
        if doc in found:
            _LOG.warning(
                "%s has two answers for %s, keeping the one in %s",
                row["model"],
                doc,
                found[doc]["_file"],
            )
            continue
        found[doc] = row
    ranked, incomplete = [], []
    for model, found in by_model.items():
        meta = models.get(model, {})
        if len(found) < len(docs):
            incomplete.append(
                {
                    "model": model,
                    "name": meta.get("name", model),
                    "documents": len(found),
                }
            )
            continue
        answers = [found[doc] for doc in docs]
        prices = [
            call_price(meta.get("price"), r["input_tokens"], r["output_tokens"])
            for r in answers
        ]
        f1s = [doc_f1(r) for r in answers]
        low, high = bootstrap_ci(f1s)
        ranked.append(
            {
                "model": model,
                "name": meta.get("name", model),
                "provider": meta.get("provider", ""),
                "open_weights": bool(meta.get("open_weights", False)),
                "f1": round(_mean(f1s), 3),
                "f1_low": round(low, 3),
                "f1_high": round(high, 3),
                "recall": round(_mean([doc_recall(r) for r in answers]), 3),
                "false_positives": round(
                    _mean([len(r.get("fp_lines") or []) for r in answers]), 1
                ),
                "unreadable": sum(is_unreadable(r) for r in answers),
                "price_per_document": (
                    None if None in prices else round(_mean(prices), 4)
                ),
                "date": meta.get("date")
                or max(file_date(r["_file"]) for r in answers),
                "files": sorted({os.path.basename(r["_file"]) for r in answers}),
            }
        )
    ranked.sort(key=lambda r: (-r["f1"], -r["recall"], r["name"]))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    incomplete.sort(key=lambda r: r["name"])
    return {
        "id": track,
        "lines": TRACKS[track]["lines"],
        "documents": len(docs),
        "rows": ranked,
        "incomplete": incomplete,
    }


def build(
    paths: Sequence[str], models: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Return the leaderboard of all tracks from the result files.
    """
    rows = load_rows(paths)
    return {
        "f1": "mean over the documents of the track of the F1 of each "
        "document, 2 * hits / (2 * hits + misses + false positives); "
        "f1_low and f1_high are its 95% bootstrap interval over documents",
        "false_positives": "mean number of lines listed that break no rule, "
        "per document",
        "unreadable": "answers cut off at the output limit or with no list "
        "the scorer can read, counted as F1 0",
        "price_per_document": "mean list price in $ of one answer, from the "
        "token counts; null for self-hosted models",
        "tracks": [score_track(rows, track, models) for track in TRACKS],
    }


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--results", nargs="+", required=True, help="result JSONL files"
    )
    parser.add_argument(
        "--models",
        default="leaderboard_models.json",
        help="names, providers and list prices of the models",
    )
    parser.add_argument("--out", required=True, help="leaderboard JSON file")
    return parser.parse_args()


def _main() -> None:
    args = _parse()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open(args.models, encoding="utf-8") as fh:
        models = json.load(fh)
    board = build(args.results, models)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(board, fh, indent=1)
        fh.write("\n")
    for track in board["tracks"]:
        _LOG.info("%s lines:", f"{track['lines']:,}")
        for row in track["rows"]:
            _LOG.info(
                "  %d. %s  F1 %.3f  recall %.3f  unreadable %d",
                row["rank"],
                row["name"],
                row["f1"],
                row["recall"],
                row["unreadable"],
            )
        for row in track["incomplete"]:
            _LOG.info(
                "  (not ranked: %s, %d of %d documents)",
                row["name"],
                row["documents"],
                track["documents"],
            )
    _LOG.info("Wrote %s", args.out)


if __name__ == "__main__":
    sys.exit(_main())
