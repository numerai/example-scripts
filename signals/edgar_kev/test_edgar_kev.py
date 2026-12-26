"""Offline checks for the SEC filing window used by the Signals example."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import edgar_kev as kev


class FilingWindowTests(unittest.TestCase):
    def test_pre_start_filing_counts_toward_later_ranks(self):
        signals = pd.DataFrame({
            "numerai_ticker": ["B US", "A US", "A US", "A US", "B US"],
            "date": ["2026-07-11", "2026-07-13", "2026-07-14", "2026-07-20", "2026-07-20"],
        })
        ciks = pd.DataFrame({"numerai_ticker": ["A US", "B US"], "cik": [1, 2]})

        scored = pd.DataFrame([
            {"cik": 1, "filingDate": "2026-04-04", **dict.fromkeys(kev.QUESTIONS, 0.1)},
            {"cik": 1, "filingDate": "2026-07-14", **dict.fromkeys(kev.QUESTIONS, 0.2)},
            {"cik": 2, "filingDate": "2026-07-10", **dict.fromkeys(kev.QUESTIONS, 0.8)},
        ])

        def releases(cik, start):
            return scored[(scored["cik"] == cik) & (scored["filingDate"] >= start)]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation.parquet"
            signals.to_parquet(path, index=False)
            with (
                patch.object(sys, "argv", ["edgar_kev.py", "--start", "2026-07-13", "--data", "validation"]),
                patch.object(kev, "SEC_HEADERS", {"User-Agent": "test@example.com"}),
                patch.object(kev, "DATA", Path(tmp)),
                patch.object(kev, "download", return_value=path),
                patch.object(kev, "ticker_ciks", return_value=ciks),
                patch.object(kev, "earnings_releases", side_effect=releases),
                patch.object(kev, "score_releases", side_effect=lambda rows: rows),
            ):
                kev.main()
            result = pd.read_parquet(Path(tmp) / "edgar_kev_features.parquet")

        # April 4 is exactly 100 days before July 13. On July 14 it expires and the new
        # filing is still too recent. On July 20, B's pre-start filing affects A's rank.
        ranks = result.set_index(["date", "numerai_ticker"])[kev.FEATURES[0]]
        self.assertEqual(ranks.to_dict(), {
            ("2026-07-13", "A US"): 4,
            ("2026-07-20", "A US"): 2,
            ("2026-07-20", "B US"): 4,
        })
