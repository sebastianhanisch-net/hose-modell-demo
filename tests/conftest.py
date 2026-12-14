"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hos_instanzen import Instanz, ring_instanz  # noqa: E402


@pytest.fixture
def ring5():
    """Ring C5, alle Obergrenzen 1, Kosten 1 je Strecke. Handwerte: Baum (Pfad, Lasten 1, 2, 2, 1) 6, freie Wegwahl 5, 58 Ecken."""
    return ring_instanz(5)


@pytest.fixture
def k4():
    """Vollständiger Graph auf 4 Standorten; Kosten der Strecken 01, 02, 03, 12, 13, 23 = 2, 3, 4, 1, 5, 2 (ungleich, damit die Wege nicht gleichwertig sind)."""
    def bauen(b):
        return Instanz(4, b, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], [2.0, 3.0, 4.0, 1.0, 5.0, 2.0])
    return bauen
