import json
import logging
import os
import tempfile

import leaderboard_lib as leadlib

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HAIKU = [
    os.path.join(_HERE, "saved_results", name)
    for name in ("e1_bare.jsonl", "e1_docparams.jsonl", "e1_docparams_5k.jsonl")
]
_PRICE = {"input": 1.0, "output": 2.0}


def _row(doc, hits, missed, fps=0, model="m", **extra):
    """
    Return one fake list-mode result row for a document.
    """
    rule, n_lines, n, seed = doc
    row = {
        "status": "ok",
        "key": f"{model}-{rule}-{n_lines}-{n}-{seed}",
        "mode": "list",
        "fmt": None,
        "model": model,
        "rule": rule,
        "L": n_lines,
        "n": n,
        "seed": seed,
        "hit_lines": list(range(hits)),
        "missed_lines": list(range(100, 100 + missed)),
        "fp_lines": list(range(500, 500 + fps)),
        "truncated": False,
        "input_tokens": 1_000_000,
        "output_tokens": 500_000,
    }
    row.update(extra)
    return row


def _write(tmp, name, rows):
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    return path


def _track(board, track):
    return next(t for t in board["tracks"] if t["id"] == track)


class TestScores(hunitest.TestCase):
    def test_doc_f1(self) -> None:
        """
        F1 is 2 * hits / (2 * hits + misses + false positives).
        """
        doc = ("bare_except", 5000, 10, 0)
        self.assertAlmostEqual(leadlib.doc_f1(_row(doc, 8, 2, fps=2)), 0.8)
        self.assertEqual(leadlib.doc_f1(_row(doc, 0, 10, fps=3)), 0.0)

    def test_unreadable(self) -> None:
        """
        A truncated answer or one the scorer could not read is unreadable.
        """
        doc = ("bare_except", 5000, 10, 0)
        self.assertTrue(leadlib.is_unreadable(_row(doc, 0, 10, truncated=True)))
        self.assertTrue(leadlib.is_unreadable(_row(doc, 0, 10, answer_ok=False)))
        self.assertFalse(leadlib.is_unreadable(_row(doc, 10, 0)))

    def test_call_price(self) -> None:
        """
        The higher rate applies above `step` input tokens.
        """
        price = {
            "input": 1.0,
            "output": 2.0,
            "step": 100,
            "input_above": 3.0,
            "output_above": 4.0,
        }
        self.assertAlmostEqual(leadlib.call_price(price, 100, 10), 120e-6)
        self.assertAlmostEqual(leadlib.call_price(price, 101, 10), 343e-6)
        self.assertIsNone(leadlib.call_price(None, 100, 10))


class TestBuild(hunitest.TestCase):
    def test_rank_by_f1_not_recall(self) -> None:
        """
        A model that lists every line has recall 1.0 but ranks below a
        model that lists only violations.
        """
        docs = leadlib.track_documents("5k")
        listall = [_row(d, d[2], 0, fps=4000, model="listall") for d in docs]
        careful = [_row(d, d[2] - 1, 1, model="careful") for d in docs]
        with tempfile.TemporaryDirectory() as tmp:
            paths = [
                _write(tmp, "a.jsonl", listall),
                _write(tmp, "b.jsonl", careful),
            ]
            board = leadlib.build(paths, {})
        rows = _track(board, "5k")["rows"]
        self.assertEqual([r["model"] for r in rows], ["careful", "listall"])
        self.assertEqual(rows[1]["recall"], 1.0)
        self.assertLess(rows[1]["f1"], rows[0]["f1"])

    def test_only_complete_models_are_ranked(self) -> None:
        """
        A model with 19 of the 20 documents is listed as incomplete.
        """
        docs = leadlib.track_documents("40k")
        rows = [_row(d, d[2], 0, model="partial") for d in docs[:-1]]
        with tempfile.TemporaryDirectory() as tmp:
            board = leadlib.build([_write(tmp, "a.jsonl", rows)], {})
        track = _track(board, "40k")
        self.assertEqual(track["rows"], [])
        self.assertEqual(track["incomplete"][0]["documents"], 19)

    def test_other_documents_and_variants_dont_count(self) -> None:
        """
        Extra seeds, other lengths, other effort levels and self-report rows
        are left out.
        """
        docs = leadlib.track_documents("5k")
        rows = [_row(d, d[2], 0) for d in docs]
        rows += [
            _row(("bare_except", 5000, 10, 9), 0, 10),
            _row(("bare_except", 10000, 10, 0), 0, 10),
            dict(_row(docs[0], 0, 10), key="effort", effort="low"),
            dict(_row(docs[1], 0, 10), key="report", self_report=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            board = leadlib.build([_write(tmp, "a.jsonl", rows)], {})
        (row,) = _track(board, "5k")["rows"]
        self.assertEqual(row["f1"], 1.0)
        self.assertEqual(row["recall"], 1.0)

    def test_unreadable_count_and_price(self) -> None:
        """
        Unreadable answers are counted and score 0, and the price is the
        mean list price of one answer.
        """
        docs = leadlib.track_documents("5k")
        rows = [_row(d, d[2], 0) for d in docs[:-2]]
        rows += [_row(d, 0, d[2], truncated=True) for d in docs[-2:]]
        models = {"m": {"name": "Model", "price": _PRICE}}
        with tempfile.TemporaryDirectory() as tmp:
            board = leadlib.build([_write(tmp, "a.jsonl", rows)], models)
        (row,) = _track(board, "5k")["rows"]
        self.assertEqual(row["unreadable"], 2)
        self.assertEqual(row["f1"], 0.9)
        self.assertEqual(row["name"], "Model")
        self.assertEqual(row["price_per_document"], 2.0)

    def test_changing_a_result_file_changes_the_table(self) -> None:
        """
        Editing one row of a result file changes the leaderboard.
        """
        docs = leadlib.track_documents("5k")
        rows = [_row(d, d[2], 0) for d in docs]
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "a.jsonl", rows)
            before = _track(leadlib.build([path], {}), "5k")["rows"][0]["f1"]
            rows[0] = _row(docs[0], 0, docs[0][2])
            _write(tmp, "a.jsonl", rows)
            after = _track(leadlib.build([path], {}), "5k")["rows"][0]["f1"]
        self.assertEqual(before, 1.0)
        self.assertEqual(after, 0.95)


class TestHaikuRows(hunitest.TestCase):
    def test_haiku_has_both_tracks(self) -> None:
        """
        The E1 Haiku files hold all 20 documents of both tracks, and the
        recall of the 40,000-line track is the mean of the four E1 cells
        (0.880, 0.762, 0.880, 0.942).
        """
        board = leadlib.build(_HAIKU, {})
        for track in ("5k", "40k"):
            (row,) = _track(board, track)["rows"]
            self.assertEqual(row["model"], "claude-haiku-5-5")
            self.assertEqual(row["unreadable"], 0)
        row = _track(board, "40k")["rows"][0]
        self.assertAlmostEqual(row["recall"], 0.866, places=3)
        self.assertGreater(row["f1"], row["recall"])
        self.assertLessEqual(row["f1_low"], row["f1"])
        self.assertLessEqual(row["f1"], row["f1_high"])
