"""Test-only snapshot of the immutable pre-Day-5E accounting journals."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pilot
from reward_analysis import HISTORY


@contextmanager
def historical_ledger():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in HISTORY:
            (root/name).write_bytes((pilot.RESULTS/name).read_bytes())
        with patch.object(pilot, "RESULTS", root):
            yield root
