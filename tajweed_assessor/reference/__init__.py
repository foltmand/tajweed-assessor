"""Reciter reference audio from EveryAyah (ayah-by-ayah MP3s).

Only *murattal* Hafs recitations are listed: mujawwad recitation uses much
longer madd and would widen the reference spread.  Folder names follow
https://everyayah.com/data/ ; ``download`` reports any that 404 rather than
guessing.  Before certification use, confirm with the supervising teacher that
every reciter chosen recites by the Shatibiyyah route (e.g. munfasil 4-5).
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

EVERYAYAH = "https://everyayah.com/data/{folder}/{s:03d}{a:03d}.mp3"

DEFAULT_RECITERS = [
    "Husary_128kbps",               # Mahmoud Khalil al-Husary, murattal
    "Minshawy_Murattal_128kbps",    # Muhammad Siddiq al-Minshawi, murattal
    "Alafasy_128kbps",              # Mishary al-Afasy
    "Abdul_Basit_Murattal_192kbps", # Abdul Basit Abdus-Samad, murattal
    "Muhammad_Ayyoub_128kbps",      # Muhammad Ayyub
    "Ayman_Sowaid_64kbps",          # Ayman Suwayd (tajweed teacher)
    "Hudhaify_128kbps",             # Ali al-Hudhayfi
    "Abdullah_Basfar_192kbps",      # Abdullah Basfar
]


def download(ayat: Sequence[Tuple[int, int]], out_dir, reciters: Sequence[str] = DEFAULT_RECITERS,
             pause: float = 0.2) -> Tuple[List[Tuple[str, int, int, Path]], List[str]]:
    """Fetch MP3s to out_dir/<reciter>/SSSAAA.mp3.  Returns (recordings, failures)."""
    out = Path(out_dir)
    recs, failures = [], []
    for r in reciters:
        for s, a in ayat:
            dest = out / r / f"{s:03d}{a:03d}.mp3"
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                url = EVERYAYAH.format(folder=r, s=s, a=a)
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "tajweed-assessor/0.1"})
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        dest.write_bytes(resp.read())
                    time.sleep(pause)
                except Exception as e:  # noqa: BLE001 - report every failure
                    failures.append(f"{url}: {e}")
                    continue
            recs.append((r, s, a, dest))
    return recs, failures


def local_recordings(root, reciters: Iterable[str] = None) -> List[Tuple[str, int, int, Path]]:
    """Scan root/<reciter>/SSSAAA.(mp3|wav)."""
    out = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir() or (reciters and d.name not in reciters):
            continue
        for f in sorted(d.glob("[0-9]" * 6 + ".*")):
            out.append((d.name, int(f.stem[:3]), int(f.stem[3:]), f))
    return out
