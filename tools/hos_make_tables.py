"""Erzeugt die eingefrorenen Messtabellen hos_frozen.json (Zeilen je Instanz, mit den Modulen der Demo und SplitMix64).

Aufruf (aus dem Demo-Ordner, mit dem Test-venv, ein Rechenprozess, OMP_NUM_THREADS=1):
    python tools/hos_make_tables.py --list                  welche Tabellen es gibt und wie viele Instanzen
    python tools/hos_make_tables.py --only leiter exakt     genau diese Tabellen (neu) rechnen; die übrigen in der Datei bleiben
    python tools/hos_make_tables.py --check                 rechnet je Tabelle wenige Zeilen neu und vergleicht mit der Datei (Exit 1 bei Abweichung)
Zeiten (Feld `sek`) sind Messungen dieses Rechners und gehen in keinen Test ein.

Zufalls-Seed-Rollen (hos_constants): Messen ab 100000 (je Tabelle ein eigener Bereich), Oberfläche und Voreinstellungen unter 9000, Abstimmen 9000 bis 99999
(hier nicht benutzt: die Verfahren des Kerns wurden nicht an diesen Tabellen abgestimmt). Zähleinheit: Instanzen.

ENTSCHEIDUNGSKRITERIEN, VOR DEM LAUF FESTGELEGT (Bedeutung des Ergebnisses)
 K1 Mehrweg gegen Baum (Tabelle leiter, 530 Instanzen): „Baum = Mehrweg“ gilt, wenn Mehrweg ≥ Baum · (1 − 1e-6) in allen Instanzen. Ein Fall darunter
    ist ein Gegenbeispiel zur Vermutung oder ein Rechenfehler (dann erst die Prüfer wiederholen); die README sagt in beiden Fällen nur, was gezählt wurde.
 K2 Freie Wegwahl gegen Baum (Tabelle exakt): die Aussage „im Mittel klein“ gilt, wenn das Mittel der Ersparnis (1 − frei ÷ Baum) je n = 5, 6 unter 2,5 % liegt;
    sonst wird die Kernbotschaft geändert. Die Ersparnis mit dem Pool statt dem exakten Wert (Tabelle leiter) ist nur eine Obergrenze.
 K3 Gegenlage (Satz): in jeder Instanz der b-Familie ein_grosser ist Baum = Σ b_i · Abstand(v, i); jede Abweichung wäre ein Fehler im Satz oder im Code.
 K4 Schwelle (Tabelle schwelle, n = 5, b = (b_v, 1, 1, 1, 1)): b_v = 4 und 5 müssen Baum = frei geben (Satz); für b_v = 3 gilt „der Effekt kommt zurück“,
    wenn der Baum in mindestens der Hälfte der 24 Instanzen teurer ist, sonst steht nur die Zählung.
 K5 Preis der Unsicherheit: „hängt an der Verteilung“, wenn sich die Zellenmittel von S1 und S2 in mindestens einer Zelle um mehr als 0,05 unterscheiden.
    „Wächst mit n“ nur, wenn der Preis von n = 5 auf n = 9 in mindestens 5 von 6 Zellen (Graph × b-Familie) um mehr als 0,02 steigt, sonst Negativbefund.
 K6 Regler K (n = 6, gemischt, 25 Instanzen je Graph): (a) Deckung der frischen Ecken bei K = 4 unter 0,7 in beiden Graphen UND monoton in K → „wenige Szenarien
    reichen nicht“; (b) Deckung der frischen Ziehungen bei K = 4 mindestens 0,2 über der der Ecken → die Falle „Prüfen an der eigenen Verteilung schönt“ ist
    gemessen, sonst steht sie als Negativbefund; (c) Kosten ÷ Baum bei K = 4 unter 0,95 → Szenarien-Entwürfe sparen merklich, sonst kein Anreiz.
 K7 Ring C_n (n = 3 bis 8, b = 1, Kosten 1): „bei geradem n gleich, bei ungeradem frei billiger“ steht als Beobachtung an diesen Ringen, wenn es für alle sechs gilt.
 K8 Voreinstellungstest (UI-Zufalls-Seeds 1 bis 100, n = 6, vollständig): (b) Kategorie „freie Wegwahl billiger“ in mindestens 70 von 100 Seeds, sonst wird der
    Text der Voreinstellung geändert; (c) Baum = frei in 100 von 100 (Satz), Toleranz 1e-9."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import hos_constants as C  # noqa: E402
import hos_tables as T  # noqa: E402

TABELLEN = ("leiter", "exakt", "preis_n", "regler_k", "ring", "schwelle", "preset_seeds")


def _r(x):
    return round(float(x), 9) + 0.0 if isinstance(x, float) else x   # + 0.0 macht aus -0.0 eine 0.0


def _clean(d: dict) -> dict:
    return {k: _r(v) for k, v in d.items()}


def rechne(name: str, log=print):
    """Rechnet eine Tabelle komplett und gibt die Zeilen zurück."""
    t0 = time.time()
    rows = []
    if name in ("leiter", "exakt", "preis_n"):
        fn = {"leiter": T.messe_leiter, "exakt": T.messe_exakt, "preis_n": T.messe_preis_n}[name]
        plan = T.zeilen_plan(name)
        for i, (ci, k, n, g, bf, seed) in enumerate(plan):
            rows.append(_clean(fn(n, g, bf, seed)))
            if (i + 1) % 20 == 0 or i + 1 == len(plan):
                log(f"{name}: {i + 1}/{len(plan)} Instanzen, {time.time() - t0:.0f} s")
    elif name == "regler_k":
        for gi, g in enumerate(T.GFAM):
            for k in range(25):
                seed = C.SEED_MESS["regler_k"] + 100 * gi + k
                for r in T.messe_regler_k(g, seed, "S1"):
                    rows.append(_clean(r))
            log(f"regler_k S1 {g} fertig, {time.time() - t0:.0f} s")
        for gi, g in enumerate(T.GFAM):
            for k in range(25):
                seed = C.SEED_MESS["regler_k"] + 5000 + 100 * gi + k
                for r in T.messe_regler_k(g, seed, "S2", ks=(4, 16)):
                    rows.append(_clean(r))
            log(f"regler_k S2 {g} fertig, {time.time() - t0:.0f} s")
    elif name == "ring":
        for n in range(3, 9):
            rows.append(_clean(T.messe_ring(n)))
            log(f"ring n={n} fertig, {time.time() - t0:.0f} s")
    elif name == "schwelle":
        ci = 0
        for bv in (3, 4, 5):
            for g in T.GFAM:
                for k in range(12):
                    seed = C.SEED_MESS["schwelle"] + 1000 * ci + k
                    rows.append(_clean(T.messe_schwelle(g, seed, bv)))
                ci += 1
            log(f"schwelle b_v={bv} fertig, {time.time() - t0:.0f} s")
    elif name == "preset_seeds":
        for bf in ("gemischt", "ein_grosser"):
            for seed in range(1, 101):
                rows.append(_clean(T.messe_preset_seed(seed, bf)))
                if seed % 20 == 0:
                    log(f"preset_seeds {bf} {seed}/100, {time.time() - t0:.0f} s")
    else:
        raise SystemExit(f"unbekannte Tabelle {name}")
    return rows


def lade() -> dict:
    if T.FROZEN_PATH.exists():
        return json.loads(T.FROZEN_PATH.read_text(encoding="utf-8"))
    return {"meta": {"hinweis": "erzeugt von tools/hos_make_tables.py; Zeilen je Instanz; nie von Hand ändern"}}


def speichere(daten: dict):
    tmp = T.FROZEN_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(daten, ensure_ascii=False, indent=0, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, T.FROZEN_PATH)


def pruefe(daten: dict) -> int:
    """Rechnet je Tabelle wenige Zeilen neu (n ≤ 6 beim exakten Entwurf) und vergleicht (relativ 1e-6; Zählungen genau). Rückgabe: Zahl der Fehler."""
    fehler = geprueft = 0

    def vergleiche(name, frozen: dict, neu: dict, felder, tol=1e-6):
        nonlocal fehler, geprueft
        for f in felder:
            geprueft += 1
            a, b = frozen[f], neu[f]
            if isinstance(a, (int, bool)) or isinstance(a, str):
                ok = a == b
            else:
                ok = abs(a - b) <= tol * max(1.0, abs(b))
            if not ok:
                fehler += 1
                print(f"FEHLER {name} {f}: Datei {a} neu {b}")

    for name in ("leiter", "exakt", "preis_n"):
        if name not in daten:
            fehler += 1
            print(f"FEHLER Tabelle {name} fehlt")
            continue
        fn = {"leiter": T.messe_leiter, "exakt": T.messe_exakt, "preis_n": T.messe_preis_n}[name]
        felder = {"leiter": ("T", "M", "CL", "POOL", "P1", "P2", "P3"), "exakt": ("T", "M", "CL", "POOL", "EX", "ecken"), "preis_n": ("T", "P1", "P2")}[name]
        rows = daten[name]
        sample = [r for i, r in enumerate(rows) if r["n"] <= 6 and i % max(1, len(rows) // 8) == 0][:8]
        for r in sample:
            vergleiche(name, r, fn(r["n"], r["graph"], r["bfam"], r["seed"]), felder)
    if "regler_k" in daten:
        for r0 in [r for r in daten["regler_k"] if r["szen"] == "S1" and r["K"] == 4 and r["variante"] == "szenarien"][:2]:
            for r in T.messe_regler_k(r0["graph"], r0["seed"], "S1", ks=(4,)):
                if r["variante"] == "szenarien":
                    vergleiche("regler_k", r0, r, ("kosten", "T", "deck_ecken", "deck_ziehung"))
    if "ring" in daten:
        for r0 in daten["ring"][:3]:
            vergleiche("ring", r0, T.messe_ring(r0["n"]), ("T", "CL", "FREI"))
    if "schwelle" in daten:
        for r0 in daten["schwelle"][:2]:
            vergleiche("schwelle", r0, T.messe_schwelle(r0["graph"], r0["seed"], r0["bv"]), ("T", "EX"))
    if "preset_seeds" in daten:
        for r0 in daten["preset_seeds"][:2]:
            vergleiche("preset_seeds", r0, T.messe_preset_seed(r0["seed"], r0["bfam"]), ("T", "EX"))
    print(f"GESAMT: {geprueft} Prüfungen, {fehler} Fehler")
    return fehler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=TABELLEN)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for t in ("leiter", "exakt", "preis_n"):
            print(t, len(T.zeilen_plan(t)), "Instanzen")
        print("regler_k: 2 Graphen × 25 Instanzen (S1: K = 1, 2, 4, 8, 16; S2: K = 4, 16) × 3 Varianten")
        print("ring: n = 3 bis 8; schwelle: 3 b_v × 2 Graphen × 12; preset_seeds: 2 Familien × 100 Zufalls-Seeds")
        return 0
    if a.check:
        return 1 if pruefe(lade()) else 0
    if not a.only:
        ap.error("--only <Tabellen> oder --check oder --list angeben")
    daten = lade()
    for name in a.only:
        print(f"== {name}", flush=True)
        daten[name] = rechne(name, log=lambda s: print(s, flush=True))
        speichere(daten)
    print("FERTIG", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
