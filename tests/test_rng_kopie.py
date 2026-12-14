"""hos_rng.py ist eine Kopie der Vorlage `tools/templates/rng_splitmix64_exact.py` (Website-Repo). Die CI sieht nur diesen Ordner: darum eingefrorene Werte der Vorlage
(bitgleich auf jeder Plattform) statt eines Vergleichs mit der Quelldatei; liegt die Vorlage neben dem Ordner, wird sie zusätzlich byteweise verglichen."""

import decimal
import math
from pathlib import Path

import pytest

import hos_rng as m


def test_splitmix64_bekannte_folge_zum_zufalls_seed_null():
    r = m.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_random_anker_bitgleich():
    r = m.SplitMix64(42)
    assert [r.random().hex() for _ in range(2)] == ["0x1.7bae644c5fd6dp-1", "0x1.477f199d93378p-3"]


def test_expovariate_anker_bitgleich():
    r = m.SplitMix64(7)
    assert [r.expovariate(2.0) for _ in range(3)] == [0.9880345195166049, 0.033861630634414074, 4.620441956746282]


def test_normal_anker_bitgleich():
    r = m.SplitMix64(42)
    assert [r.normal() for _ in range(3)] == [0.4147197504315306, -0.8918862136277563, 1.7295930879374024]


def test_exact_log_und_exact_cos_an_bekannten_werten():
    assert m.exact_log(1.0) == 0.0
    assert m.exact_log(2.0) == 0.6931471805599453
    assert m.exact_log(10.0) == 2.302585092994046
    assert m.exact_cos(0.0) == 1.0
    assert m.exact_cos(1.0) == 0.5403023058681398
    assert m.exact_cos(math.pi) == -1.0


def test_exakt_gerundet_gegen_hoehere_genauigkeit():
    ctx = decimal.Context(prec=90)
    for x in (1e-12, 0.001, 0.3, 0.5, 1.0, 1.5, 3.7, 12.25, 1e6):
        assert m.exact_log(x) == float(ctx.ln(decimal.Decimal(x))), x


def test_below_und_shuffle_sind_wiederholbar():
    a, b = m.SplitMix64(5), m.SplitMix64(5)
    xs, ys = list(range(10)), list(range(10))
    a.shuffle(xs)
    b.shuffle(ys)
    assert xs == ys and sorted(xs) == list(range(10))
    assert all(0 <= m.SplitMix64(i).below(7) < 7 for i in range(50))


def test_kopie_stimmt_mit_der_vorlage_ueberein_falls_vorhanden():
    vorlage = Path(__file__).resolve().parent.parent.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not vorlage.is_file():
        pytest.skip("Vorlage liegt nicht neben dem Ordner (CI): die eingefrorenen Werte oben gelten")
    assert (Path(m.__file__).read_bytes().replace(b"\r\n", b"\n")) == vorlage.read_bytes().replace(b"\r\n", b"\n")
