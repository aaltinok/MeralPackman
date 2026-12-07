# -*- coding: utf-8 -*-
"""
===========================================================================
 MERAL MAZE CHASE  -  v4.0  (TEK DOSYA, TAM SÜRÜM)
 MERAL ROBOTİK KODLAMA VE YAZILIM KULÜBÜ  |  TÜBİTAK 2204-A Projesi
---------------------------------------------------------------------------
 Çalıştırma :  pip install streamlit numpy pandas
               streamlit run meralpackman_v3.py

 Özellikler :  - 10 adet 2D + 5 adet 3D harita (MERAL, ROBOT, Klasik, Şehir,
                 Sarmal, Elmas, Robot Yüzü, Kalp, Dişli, Kaos; 3D: gökdelen,
                 piramit, buz kalesi, uzay istasyonu, robot fabrikası).
               - Hayalet algoritmaları: A*, BFS, Dijkstra, Greedy Best-First,
                 Açgözlü (Öklid), Rastgele, Q-Learning, Karma (takım).
               - 10 seviyelik, kolaydan zora zorluk eğrisi.
               - 8 karakter (her birinin yeteneği var).
               - Seviye sonunda daimi veya geçici güç seçimi.
               - Klavye, dokunmatik ve oyun kolu (Gamepad API) desteği.
               - Yapay Zekâ Laboratuvarı: yol bulma benchmark'ı, Q-Learning
                 eğitimi, hayalet-oyuncu deneyi, otomatik proje raporu taslağı.

 Mimari     :  - Oyun motoru: tarayıcıda çalışan HTML5 Canvas (JavaScript),
                 gerçek zamanlı, 2D ve sıfırdan yazılmış 3D perspektif.
                 Streamlit "özel bileşen" olarak gömülür (çalışırken yanına
                 meral_component_v3/index.html yazılır).
               - Python tarafı: ayarlar, SQLite skor tablosu, istatistik,
                 algoritma laboratuvarı ve proje raporu sayfası.
===========================================================================
"""
import hashlib
import heapq
import json
import math
import random
import sqlite3
import tempfile
import time
from collections import deque
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
DB_PATH = DATA / "maze_chase_v3.db"
APP_VERSION = "4.0"

# ===========================================================================
# 1) HARİTALAR: 10 adet 2D + 5 adet 3D (otomatik doğrulanır)
# ===========================================================================
# ---------------------------------------------------------------------------
# Harf bitmap'leri (yazı haritaları için, 5x7)
# ---------------------------------------------------------------------------
LETTERS = {
    "M": ["#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "R": ["####.", "#...#", "#...#", "###..", "#.#..", "#..#.", "#...#"],
    "A": [".###.", "#...#", "#...#", "##.##", "#...#", "#...#", "#...#"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _grid(R, C):
    g = [["."] * C for _ in range(R)]
    for c in range(C):
        g[0][c] = "#"
        g[R - 1][c] = "#"
    for r in range(R):
        g[r][0] = "#"
        g[r][C - 1] = "#"
    return g


def _rect(g, r0, c0, r1, c1, ch="#"):
    R, C = len(g), len(g[0])
    for r in range(max(r0, 1), min(r1, R - 2) + 1):
        for c in range(max(c0, 1), min(c1, C - 2) + 1):
            g[r][c] = ch


def _mirror(g):
    R, C = len(g), len(g[0])
    for r in range(R):
        for c in range(C // 2):
            g[r][C - 1 - c] = g[r][c]


def _house(g, top, cx):
    """7x3 hayalet evi; kapı üstte (top satırı). Etrafında 1 hücrelik koridor açar."""
    R, C = len(g), len(g[0])
    for r in range(top - 1, top + 4):
        for c in range(cx - 4, cx + 5):
            if 0 < r < R - 1 and 0 < c < C - 1:
                g[r][c] = "."
    for r in range(top, top + 3):
        for c in range(cx - 3, cx + 4):
            g[r][c] = "#"
    for c in range(cx - 2, cx + 3):
        g[top + 1][c] = "H"
    g[top][cx] = "-"
    return {(r, c) for r in range(top, top + 3) for c in range(cx - 3, cx + 4)}


def _near_floor(g, r0, c0):
    R, C = len(g), len(g[0])
    for rad in range(0, 12):
        for r in range(r0 - rad, r0 + rad + 1):
            for c in range(c0 - rad, c0 + rad + 1):
                if max(abs(r - r0), abs(c - c0)) == rad and 0 < r < R - 1 and 0 < c < C - 1 and g[r][c] == ".":
                    return r, c
    return r0, c0


def _connect(g, protect):
    """Ulaşılamayan zeminleri, duvarlar içinden en kısa yolla açarak ana bölgeye bağlar."""
    R, C = len(g), len(g[0])
    flo = lambda ch: ch in ".o P"
    start = next((r, c) for r in range(R) for c in range(C) if g[r][c] == "P")
    for _ in range(200):
        seen = {start}
        q = deque([start])
        while q:
            r, c = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (r + dr, c + dc)
                if flo(g[n[0]][n[1]]) and n not in seen:
                    seen.add(n)
                    q.append(n)
        un = [(r, c) for r in range(R) for c in range(C) if flo(g[r][c]) and (r, c) not in seen]
        if not un:
            return
        comp = {un[0]}
        q = deque([un[0]])
        while q:
            r, c = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (r + dr, c + dc)
                if flo(g[n[0]][n[1]]) and n not in seen and n not in comp:
                    comp.add(n)
                    q.append(n)
        par = {s: None for s in comp}
        q = deque(comp)
        hit = None
        while q and hit is None:
            r, c = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (r + dr, c + dc)
                if n in par or not (0 < n[0] < R - 1 and 0 < n[1] < C - 1) or n in protect:
                    continue
                par[n] = (r, c)
                if n in seen:
                    hit = n
                    break
                q.append(n)
        if hit is None:
            return
        cur = par[hit]
        while cur is not None and cur not in comp:
            g[cur[0]][cur[1]] = "."
            cur = par[cur]


def _prune(g, protect, passes=3):
    """Uçları tek hücreli çıkmaz sokakları duvara çevirir (P, güç topu ve ev çevresi korunur)."""
    R, C = len(g), len(g[0])
    for _ in range(passes):
        kill = []
        for r in range(1, R - 1):
            for c in range(1, C - 1):
                if g[r][c] == "." and (r, c) not in protect:
                    n = sum(g[r + dr][c + dc] in ".o P" for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                    if n <= 1 and abs(r - (min(rr for rr, _c in protect) + 1)) > 3:
                        kill.append((r, c))
        for (r, c) in kill:
            g[r][c] = "#"


def _finish(g, top, cx, protect, prune=False):
    R, C = len(g), len(g[0])
    pr = next(r for r in range(top + 3, R - 1) if g[r][cx] == ".")
    g[pr][cx] = "P"
    for (r0, c0) in [(1, 1), (1, C - 2), (R - 2, 1), (R - 2, C - 2)]:
        r, c = _near_floor(g, r0, c0)
        g[r][c] = "o"
    _connect(g, protect)
    if prune:
        _prune(g, protect)
    # tek hücrelik içi boş cepleri (dört yanı duvar) temizle
    for r in range(1, R - 1):
        for c in range(1, C - 1):
            if g[r][c] == "." and all(g[r + dr][c + dc] == "#" for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                g[r][c] = "#"
    return ["".join(row) for row in g]


# ---------------------------------------------------------------------------
# 2D HARİTALAR
# ---------------------------------------------------------------------------
def map_text(word="MERAL", **_):
    R, C = 15, 33
    g = _grid(R, C)
    for i, ch in enumerate(word):
        c0 = 2 + i * 6
        for rr, row in enumerate(LETTERS[ch]):
            for cc, v in enumerate(row):
                g[2 + rr][c0 + cc] = "#" if v == "#" else "."
    for (a, b) in [(3, 5), (7, 11), (21, 25), (27, 29)]:
        _rect(g, 10, a, 12, b)
    prot = _house(g, 10, 16)
    return _finish(g, 10, 16, prot)


def _lattice(R, C, seed, pr, pc, bh, wmin, wmax, p, top):
    rng = random.Random(seed)
    g = _grid(R, C)
    cx = C // 2
    for r in range(2, R - 3, pr):
        c = 2
        while c < cx - 1:
            w = rng.randint(wmin, wmax)
            if rng.random() < p:
                _rect(g, r, c, r + bh - 1, min(c + w - 1, cx - 1))
            c += w + 1 + (pc - wmin - 1 if pc > wmin + 1 else 0)
    _mirror(g)
    prot = _house(g, top, cx)
    return g, prot


def map_klasik(**_):
    R, C = 21, 29
    g, prot = _lattice(R, C, 21, 3, 4, 2, 2, 4, 0.92, 9)
    _rect(g, 1, 14, 3, 14)                      # üst orta sütun (klasik görünüm)
    return _finish(g, 9, 14, prot, prune=True)


def map_sehir(**_):
    R, C = 19, 31
    g = _grid(R, C)
    for r in range(2, R - 3, 4):
        for c in range(2, C - 4, 5):
            _rect(g, r, c, r + 1, c + 3)
    prot = _house(g, 8, 15)
    return _finish(g, 8, 15, prot)


def map_sarmal(**_):
    R, C = 21, 31
    g = _grid(R, C)
    for k, ins in enumerate((2, 4, 6)):
        for c in range(ins, C - ins):
            g[ins][c] = "#"
            g[R - 1 - ins][c] = "#"
        for r in range(ins, R - ins):
            g[r][ins] = "#"
            g[r][C - 1 - ins] = "#"
    gaps = [(2, 9), (2, 21), (R - 3, 9), (R - 3, 21), (10, 2), (10, C - 3),
            (4, 12), (4, 18), (R - 5, 12), (R - 5, 18), (10, 4), (10, C - 5),
            (6, 15), (R - 7, 15), (10, 6), (10, C - 7)]
    for (r, c) in gaps:
        g[r][c] = "."
    prot = _house(g, 9, 15)
    return _finish(g, 9, 15, prot)


def map_elmas(**_):
    R, C = 21, 31
    g = _grid(R, C)
    cr, cc = 10, 15
    for r in range(1, R - 1):
        for c in range(1, C - 1):
            t = abs(c - cc) / 14.0 + abs(r - cr) / 9.0
            if t > 1.0:
                g[r][c] = "#"
            elif any(abs(t - k) < 0.075 for k in (0.35, 0.65, 0.95)):
                g[r][c] = "#"
    for r in range(1, R - 1):
        for c in range(1, C - 1):
            if g[r][c] == "#" and (abs(c - cc) <= 1 and abs(r - cr) < 9 or abs(r - cr) <= 1 and abs(c - cc) < 14) and abs(c - cc) + abs(r - cr) > 0:
                if abs(c - cc) / 14.0 + abs(r - cr) / 9.0 <= 1.0:
                    g[r][c] = "."
    prot = _house(g, 9, cc)
    return _finish(g, 9, cc, prot, prune=True)


def map_robot_yuz(**_):
    R, C = 21, 29
    g = _grid(R, C)
    _rect(g, 1, 14, 3, 14)                      # anten
    _rect(g, 3, 11, 3, 17)
    _rect(g, 5, 4, 7, 9)                        # gözler
    _rect(g, 5, 19, 7, 24)
    _rect(g, 9, 2, 12, 3)                       # kulaklar
    _rect(g, 9, 25, 12, 26)
    for (a, b) in [(4, 6), (8, 10), (18, 20), (22, 24)]:
        _rect(g, 16, a, 17, b)                  # ağız dişleri
    _rect(g, 14, 2, 14, 7)
    _rect(g, 14, 21, 14, 26)
    prot = _house(g, 9, 14)
    return _finish(g, 9, 14, prot, prune=True)


def map_kalp(**_):
    R, C = 21, 29
    g = _grid(R, C)
    for r in range(1, R - 1):
        for c in range(1, C - 1):
            x = (c - 14) / 12.6 * 1.25
            y = (9.6 - r) / 9.9 * 1.25 + 0.15
            inside = (x * x + y * y - 1) ** 3 - x * x * y ** 3 <= 0
            g[r][c] = "." if inside else "#"
    for (r, c) in [(4, 7), (4, 21), (6, 10), (6, 18), (13, 11), (13, 17)]:
        _rect(g, r, c, r + 1, c + 1)
    prot = _house(g, 8, 14)
    return _finish(g, 8, 14, prot, prune=True)


def map_disli(**_):
    R, C = 21, 29
    g = _grid(R, C)
    cr, cc = 10.0, 14.0
    for r in range(1, R - 1):
        for c in range(1, C - 1):
            dx, dy = c - cc, r - cr
            rad = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)
            outer = 9.7 if math.sin(12 * ang) > 0.0 else 8.3
            if rad > outer:
                g[r][c] = "#"
            elif 5.4 <= rad <= 6.5:
                gap = any(abs(((ang - k * math.pi / 4 + math.pi) % (2 * math.pi)) - math.pi) < 0.2 for k in range(8))
                g[r][c] = "." if gap else "#"
    prot = _house(g, 9, 14)
    return _finish(g, 9, 14, prot, prune=True)


def map_kaos(seed=None, **_):
    seed = seed if seed is not None else random.randrange(1, 10 ** 6)
    R, C = 21, 31
    rng = random.Random(seed)
    g, prot = _lattice(R, C, seed, 3, 5, 2, 2, 5, 0.8, 9)
    for _i in range(5):                         # rastgele ek kolonlar
        r = rng.randint(2, R - 5)
        c = rng.randint(2, C // 2 - 2)
        _rect(g, r, c, r + rng.randint(1, 3), c)
    _mirror(g)
    prot = _house(g, 9, C // 2)
    return _finish(g, 9, C // 2, prot)


# ---------------------------------------------------------------------------
# GRUPLAR (renk bölgeleri) ve YÜKSEKLİKLER (3D)
# ---------------------------------------------------------------------------
def groups_text(layout):
    R, C = len(layout), len(layout[0])
    out = []
    for r in range(R):
        row = []
        for c in range(C):
            v = -1
            if layout[r][c] == "#":
                if 2 <= r <= 8 and 2 <= c <= 30 and (c - 2) % 6 < 5:
                    v = (c - 2) // 6
                elif 10 <= r <= 12 and 13 <= c <= 19:
                    v = -3
                elif 10 <= r <= 12:
                    v = -2
            row.append(v)
        out.append(row)
    return out


def groups_generic(layout):
    R, C = len(layout), len(layout[0])
    hs = [(r, c) for r in range(R) for c in range(C) if layout[r][c] == "-"]
    hr, hc = hs[0] if hs else (-9, -9)
    out = []
    for r in range(R):
        row = []
        for c in range(C):
            v = -1
            if layout[r][c] == "#":
                if hr <= r <= hr + 2 and hc - 3 <= c <= hc + 3:
                    v = -3
                elif 0 < r < R - 1 and 0 < c < C - 1:
                    v = min(4, int(c * 5 / C))
            row.append(v)
        out.append(row)
    return out


def heights_from(layout, fn):
    R, C = len(layout), len(layout[0])
    return [[round(fn(r, c), 2) if layout[r][c] == "#" else 0 for c in range(C)] for r in range(R)]


# ---------------------------------------------------------------------------
# KAYIT DEFTERİ
# ---------------------------------------------------------------------------
def _h_meral(layout):
    gr = groups_text(layout)
    lv = {0: 2.3, 1: 1.7, 2: 2.0, 3: 1.7, 4: 2.3}
    return heights_from(layout, lambda r, c: lv.get(gr[r][c], 0.9 if gr[r][c] == -2 else (0.6 if gr[r][c] == -3 else 0.7)))


def _h_piramit(layout):
    R, C = len(layout), len(layout[0])
    return heights_from(layout, lambda r, c: 0.55 + 0.42 * (min(r, c, R - 1 - r, C - 1 - c) // 2))


def _h_elmas(layout):
    R, C = len(layout), len(layout[0])
    return heights_from(layout, lambda r, c: max(0.7, 2.3 - 1.7 * (abs(c - 15) / 14.0 + abs(r - 10) / 9.0)))


def _h_disli(layout):
    R, C = len(layout), len(layout[0])
    return heights_from(layout, lambda r, c: 2.2 if 5.3 <= math.hypot(c - 14, r - 10) <= 6.6 else (0.7 if math.hypot(c - 14, r - 10) > 9.0 else 1.3))


def _h_robot(layout):
    R, C = len(layout), len(layout[0])
    return heights_from(layout, lambda r, c: 2.5 if (c == 14 and r < 4) or (3 == r and 11 <= c <= 17) else (2.0 if 5 <= r <= 7 else (1.2 if r >= 14 else 0.9)))


PAL = {
    "sehir": dict(walls=["#ff2d95", "#ff9f1c", "#ffe14d", "#2dff9a", "#2db8ff"], border="#6b7cff", blocks="#4b5bff", house="#c04bff",
                  skyTop="#02020d", skyBottom="#241247", floor="#0a0a1e", floorAlt="#0d0d26", ground="#05050f", windows=True, stars=True),
    "piramit": dict(walls=["#ffd166", "#f4a261", "#e9c46a", "#ffb703", "#fb8500"], border="#d4a24c", blocks="#c9893a", house="#e76f51",
                    skyTop="#2b1b3d", skyBottom="#ff9e5e", floor="#4a3524", floorAlt="#54402c", ground="#2a1d12", windows=False, stars=False),
    "buz": dict(walls=["#9be7ff", "#7fd6ff", "#b9f1ff", "#6ec6ff", "#c8f6ff"], border="#8fd3ff", blocks="#74c0f0", house="#ffffff",
                skyTop="#0b2a4a", skyBottom="#7ec8e3", floor="#14344f", floorAlt="#183c5a", ground="#0a1d30", windows=False, stars=True),
    "uzay": dict(walls=["#c0c8d8", "#9aa6c0", "#7df9ff", "#b0b8cc", "#ff6b6b"], border="#6c7a99", blocks="#56627f", house="#ffd166",
                 skyTop="#000005", skyBottom="#0b0b30", floor="#10131f", floorAlt="#151a2a", ground="#000008", windows=True, stars=True),
    "robot": dict(walls=["#00f5d4", "#00bbf9", "#f15bb5", "#fee440", "#9b5de5"], border="#5b6ee1", blocks="#4a56b8", house="#fee440",
                  skyTop="#0d0221", skyBottom="#3a0ca3", floor="#0e0a26", floorAlt="#130e30", ground="#06031a", windows=True, stars=True),
}

MAPS = {
    # id: (ad, mod, üretici, açıklama, grup fonksiyonu, yükseklik fonksiyonu, palet)
    "meral": ("MERAL", "2D", lambda s=None: map_text("MERAL"), "Kulübün adı duvarlardan oluşur.", groups_text, None, None),
    "robot": ("ROBOT", "2D", lambda s=None: map_text("ROBOT"), "R-O-B-O-T harfli labirent (kapalı harfler otomatik kapılanır).", groups_text, None, None),
    "klasik": ("Klasik Arcade", "2D", lambda s=None: map_klasik(), "Klasik salon oyunu havasında, simetrik blok labirenti.", groups_generic, None, None),
    "sehir": ("Şehir Izgarası", "2D", lambda s=None: map_sehir(), "Düzenli sokaklar ve bloklar: hızlı oyun.", groups_generic, None, None),
    "sarmal": ("Sarmal", "2D", lambda s=None: map_sarmal(), "İç içe halkalar; kaçış yolu halka geçitlerinden.", groups_generic, None, None),
    "elmas": ("Elmas", "2D", lambda s=None: map_elmas(), "Elmas biçimli arena ve eş merkezli geçitler.", groups_generic, None, None),
    "robotyuz": ("Robot Yüzü", "2D", lambda s=None: map_robot_yuz(), "Anten, gözler ve ağız: robotik temalı.", groups_generic, None, None),
    "kalp": ("Kalp", "2D", lambda s=None: map_kalp(), "Kalp biçimli oyun alanı.", groups_generic, None, None),
    "disli": ("Dişli Çark", "2D", lambda s=None: map_disli(), "Dişli biçimli arena ve içte dönen halka.", groups_generic, None, None),
    "kaos": ("Kaos (Rastgele)", "2D", lambda s=None: map_kaos(seed=s), "Her yeni oyunda farklı rastgele simetrik labirent.", groups_generic, None, None),
    "m3_sehir": ("MERAL Şehri 3D", "3D", lambda s=None: map_text("MERAL"), "Gökdelen harfler arasında gece şehri.", groups_text, _h_meral, "sehir"),
    "m3_piramit": ("Piramit 3D", "3D", lambda s=None: map_sarmal(), "Basamaklı piramit: merkeze doğru yükselen duvarlar.", groups_generic, _h_piramit, "piramit"),
    "m3_buz": ("Buz Kalesi 3D", "3D", lambda s=None: map_elmas(), "Merkezi yüksek buz kalesi.", groups_generic, _h_elmas, "buz"),
    "m3_uzay": ("Uzay İstasyonu 3D", "3D", lambda s=None: map_disli(), "Dişli biçimli uzay istasyonu.", groups_generic, _h_disli, "uzay"),
    "m3_robot": ("Robot Fabrikası 3D", "3D", lambda s=None: map_robot_yuz(), "Antenli dev robot kafası.", groups_generic, _h_robot, "robot"),
}


def get_map(mid, seed=None):
    name, mode, fn, desc, gfn, hfn, pal = MAPS[mid]
    layout = fn(seed)
    return dict(id=mid, name=name, mode=mode, desc=desc, layout=layout, groups=gfn(layout),
                heights=hfn(layout) if hfn else None, pal3d=PAL[pal] if pal else None)


def validate(layout):
    R, C = len(layout), len(layout[0])
    flo = lambda ch: ch in ".o P"
    start = next((r, c) for r in range(R) for c in range(C) if layout[r][c] == "P")
    seen, q = {start}, deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < R and 0 <= n[1] < C and flo(layout[n[0]][n[1]]) and n not in seen:
                seen.add(n)
                q.append(n)
    total = sum(1 for r in range(R) for c in range(C) if flo(layout[r][c]))
    dots = sum(1 for r in range(R) for c in range(C) if layout[r][c] in ".o")
    has_door = sum(1 for row in layout for ch in row if ch == "-") == 1
    pellets = sum(1 for row in layout for ch in row if ch == "o")
    door_ok = False
    for r in range(R):
        for c in range(C):
            if layout[r][c] == "-":
                door_ok = flo(layout[r - 1][c]) and layout[r + 1][c] == "H"
    dead = 0
    for r in range(1, R - 1):
        for c in range(1, C - 1):
            if flo(layout[r][c]) and sum(flo(layout[r + dr][c + dc]) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))) == 1:
                dead += 1
    return dict(boyut=f"{C}x{R}", hucre=total, erisilebilir=len(seen), nokta=dots, guc_topu=pellets,
                tamami_erisilebilir=total == len(seen), kapi_ok=has_door and door_ok, cikmaz_sokak=dead)


# ===========================================================================
# 2) YAPAY ZEKÂ ÇEKİRDEĞİ: A*, BFS, Dijkstra, Greedy, DFS, Q-LEARNING (oyundaki JS ile aynı mantık)
# ===========================================================================
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]   # yukarı, sağ, aşağı, sol
OPP = [2, 3, 0, 1]
PRIO = [0, 3, 2, 1]
PATH_ALGOS = ["BFS", "A*", "Dijkstra", "Greedy Best-First", "DFS"]
STRATEGIES = ["Rastgele", "Açgözlü (Öklid)", "Greedy Best-First", "BFS", "A*", "Dijkstra", "Q-Öğrenme"]
ALGOS = ["A*", "BFS", "Dijkstra", "Greedy Best-First", "Açgözlü (Öklid)", "Rastgele", "Q-Öğrenme", "Karma (takım)"]
TURN_COST = 0.35


class MazeGraph:
    """Hayaletlerin gezebildiği hücreler ve tüm hücreler arası en kısa yol matrisi (BFS)."""

    def __init__(self, layout):
        self.R, self.C = len(layout), len(layout[0])
        self.cells = [(x, y) for y in range(self.R) for x in range(self.C) if layout[y][x] in ".o P"]
        self.idx = {c: i for i, c in enumerate(self.cells)}
        n = len(self.cells)
        self.n = n
        self.xl = [c[0] for c in self.cells]
        self.yl = [c[1] for c in self.cells]
        self.nb = [[-1] * 4 for _ in range(n)]
        for i, (x, y) in enumerate(self.cells):
            for d, (dx, dy) in enumerate(DIRS):
                self.nb[i][d] = self.idx.get((x + dx, y + dy), -1)
        self.mask = [sum(1 << d for d in range(4) if self.nb[i][d] >= 0) for i in range(n)]
        self.nbl = [[j for j in row if j >= 0] for row in self.nb]
        dist = np.full((n, n), 999, dtype=np.int16)
        for s in range(n):
            dist[s, s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v in self.nb[u]:
                    if v >= 0 and dist[s, v] == 999:
                        dist[s, v] = dist[s, u] + 1
                        q.append(v)
        self.distl = dist.tolist()

    def qstate(self, g, p, prev):
        px, py, gx, gy = self.xl[p], self.yl[p], self.xl[g], self.yl[g]
        dx = (px > gx) - (px < gx)
        dy = (py > gy) - (py < gy)
        dd = self.distl[g][p]
        db = 0 if dd <= 4 else (1 if dd <= 10 else 2)
        return ((((dy + 1) * 3 + (dx + 1)) * 3 + db) * 16 + self.mask[g]) * 4 + max(prev, 0)

    def valid(self, g, prev):
        out = [d for d in PRIO if self.nb[g][d] >= 0 and not (prev >= 0 and d == OPP[prev])]
        if not out and prev >= 0 and self.nb[g][OPP[prev]] >= 0:
            out = [OPP[prev]]
        return out


def path_search(G, algo, s, t, blk=-1, hops=False):
    """s -> t yol arama. Döner (yol uzunluğu/maliyet, genişletilen düğüm sayısı). blk: yasak hücre (geri dönüşü engeller).
    hops=True: Dijkstra için maliyet yerine adım sayısını döndürür (karşılaştırma için)."""
    if s == t:
        return 0, 0
    nbl, xl, yl = G.nbl, G.xl, G.yl
    tx, ty = xl[t], yl[t]
    exp = 0
    if algo == "BFS":
        seen = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            exp += 1
            if u == t:
                return seen[u], exp
            for v in nbl[u]:
                if v != blk and v not in seen:
                    seen[v] = seen[u] + 1
                    q.append(v)
        return 999, exp
    if algo == "DFS":
        seen = {s: 0}
        st = [s]
        while st:
            u = st.pop()
            exp += 1
            if u == t:
                return seen[u], exp
            for v in nbl[u]:
                if v != blk and v not in seen:
                    seen[v] = seen[u] + 1
                    st.append(v)
        return 999, exp
    if algo in ("A*", "Greedy Best-First"):
        greedy = algo != "A*"
        h = lambda j: abs(xl[j] - tx) + abs(yl[j] - ty)
        g = {s: 0}
        closed = set()
        hp = [(h(s), s)]
        while hp:
            _, u = heapq.heappop(hp)
            if u in closed:
                continue
            closed.add(u)
            exp += 1
            if u == t:
                return g[u], exp
            for v in nbl[u]:
                if v == blk or v in closed:
                    continue
                ng = g[u] + 1
                if greedy:
                    if v in g:
                        continue
                    g[v] = ng
                    heapq.heappush(hp, (h(v), v))
                elif v not in g or ng < g[v]:
                    g[v] = ng
                    heapq.heappush(hp, (ng + h(v) + h(v) * 1e-3, v))
        return 999, exp
    # Dijkstra: dönüş cezalı (durum = hücre + son yön)
    best = {(s, 4): 0.0}
    hop = {(s, 4): 0}
    hp = [(0.0, s, 4)]
    while hp:
        c, u, pd = heapq.heappop(hp)
        if c > best.get((u, pd), 1e9) + 1e-9:
            continue
        exp += 1
        if u == t:
            return (hop[(u, pd)] if hops else c), exp
        for d in range(4):
            v = G.nb[u][d]
            if v < 0 or v == blk:
                continue
            nc = c + 1 + (TURN_COST if (pd != 4 and pd != d) else 0.0)
            if nc < best.get((v, d), 1e9):
                best[(v, d)] = nc
                hop[(v, d)] = hop[(u, pd)] + 1
                heapq.heappush(hp, (nc, v, d))
    return 999, exp


def ghost_pick(G, strat, g, p, prev, rng, q=None, eps=0.0):
    opts = G.valid(g, prev)
    if len(opts) == 1:
        return opts[0]
    if strat == "Rastgele" or (eps > 0 and rng.random() < eps):
        return rng.choice(opts)
    if strat.startswith("Açg"):
        px, py = G.xl[p], G.yl[p]
        return min(opts, key=lambda d: (G.xl[G.nb[g][d]] - px) ** 2 + (G.yl[G.nb[g][d]] - py) ** 2)
    if strat in ("BFS", "A*"):                      # ikisi de en kısa yolu bulur: karar aynı, maliyet (genişletme) farklı
        return min(opts, key=lambda d: G.distl[G.nb[g][d]][p])
    if strat in ("Dijkstra", "Greedy Best-First"):
        def cost(d):
            ni = G.nb[g][d]
            return 1 + (path_search(G, strat, ni, p, g)[0] if ni != p else 0)
        return min(opts, key=cost)
    row = q.get(G.qstate(g, p, prev)) if q is not None else None
    if row is None:
        return min(opts, key=lambda d: G.distl[G.nb[g][d]][p])
    return max(opts, key=lambda d: row[d])


def player_move(G, pi, gi, target, rng):
    """Deney için sabit 'kaçan oyuncu' modeli: hayalet yakınsa kaçar, değilse rastgele hedefe gider."""
    nbrs = G.nbl[pi]
    if rng.random() < 0.10:
        return rng.choice(nbrs)
    if G.distl[pi][gi] <= 4:
        best = max(G.distl[j][gi] for j in nbrs)
        return rng.choice([j for j in nbrs if G.distl[j][gi] == best])
    best = min(G.distl[j][target] for j in nbrs)
    return rng.choice([j for j in nbrs if G.distl[j][target] == best])


def run_episode(G, strat, rng, q=None, max_steps=300, train=None):
    n = G.n
    p = rng.randrange(n)
    while True:
        g = rng.randrange(n)
        if G.distl[g][p] >= 8:
            break
    target, prev, total = rng.randrange(n), -1, 0.0
    for step in range(1, max_steps + 1):
        s = G.qstate(g, p, prev)
        eps = train["eps"] if train else 0.0
        if train is not None and s not in q:
            q[s] = [0.0] * 4
        d = ghost_pick(G, strat, g, p, prev, rng, q, eps)
        old_dist, old_g = G.distl[g][p], g
        g2 = G.nb[g][d]
        p2 = p
        if rng.random() < 0.9:                       # oyuncu hayaletin ~%90 hızında
            if p == target:
                target = rng.randrange(n)
            p2 = player_move(G, p, g2, target, rng)
        caught = (g2 == p2) or (g2 == p and p2 == old_g)
        r = -0.02 + 0.25 * (old_dist - G.distl[g2][p2]) + (12.0 if caught else 0.0)
        total += r
        if train is not None:
            s2 = G.qstate(g2, p2, d)
            if s2 not in q:
                q[s2] = [0.0] * 4
            nxt = 0.0 if caught else max(q[s2][a] for a in G.valid(g2, d))
            q[s][d] += train["alpha"] * (r + train["gamma"] * nxt - q[s][d])
        g, p, prev = g2, p2, d
        if caught:
            return step, True, total
    return max_steps, False, total


def train_q(G, episodes=4000, alpha=0.2, gamma=0.95, seed=7, block=100):
    rng = random.Random(seed)
    q, curve, acc, accr = {}, [], [], []
    for ep in range(episodes):
        eps = max(0.05, 1.0 - 1.15 * ep / episodes)
        steps, _, tot = run_episode(G, "Q-Öğrenme", rng, q, 300, dict(alpha=alpha, gamma=gamma, eps=eps))
        acc.append(steps)
        accr.append(tot)
        if (ep + 1) % block == 0:
            curve.append({"bölüm": ep + 1, "ort_yakalama_adımı": float(np.mean(acc)),
                          "ort_ödül": float(np.mean(accr)), "epsilon": round(eps, 3)})
            acc, accr = [], []
    return q, curve


def evaluate(G, strat, q=None, n=300, seed=123, max_steps=300):
    rng = random.Random(seed)
    res, caught = [], 0
    for _ in range(n):
        s, c, _ = run_episode(G, strat, rng, q, max_steps, None)
        res.append(s)
        caught += c
    std = float(np.std(res))
    return {"strateji": strat, "ort_adım": float(np.mean(res)), "std": std,
            "güven_aralığı_95": 1.96 * std / (len(res) ** 0.5), "yakalama_oranı": caught / n, "n": n}


def benchmark_paths(G, n=300, seed=11):
    """Yol bulma algoritmalarını rastgele başlangıç-hedef çiftlerinde karşılaştırır."""
    rng = random.Random(seed)
    pairs = []
    while len(pairs) < n:
        s, t = rng.randrange(G.n), rng.randrange(G.n)
        if s != t:
            pairs.append((s, t))
    out = []
    for algo in PATH_ALGOS:
        lens, exps, ratios, secs = [], [], [], 0.0
        for (s, t) in pairs:
            opt = G.distl[s][t]
            t0 = time.perf_counter()
            ln, ex = path_search(G, algo, s, t, hops=True)
            secs += time.perf_counter() - t0
            lens.append(ln)
            exps.append(ex)
            ratios.append(ln / opt if opt else 1.0)
        out.append({"algoritma": algo, "ort_yol_uzunluğu": float(np.mean(lens)), "optimal_oran": float(np.mean(ratios)),
                    "ort_düğüm_genişletme": float(np.mean(exps)), "ort_süre_µs": secs / n * 1e6,
                    "optimal_bulma_oranı": float(np.mean([abs(l - G.distl[s][t]) < 1e-9 for l, (s, t) in zip(lens, pairs)])), "n": n})
    return out


def level_table(ramp="Normal"):
    """JS'teki levelParams ile aynı formüller (rehber sekmesi için)."""
    sk = {"Kolay": 0.95, "Zor": 1.06}.get(ramp, 1.0)
    ek = {"Kolay": 1.35, "Zor": 0.5}.get(ramp, 1.0)
    rows = []
    for L in range(1, 11):
        prog = min(1.0, (L - 1) / 9)
        rows.append({"seviye": L, "aktif hayalet": 1 if L <= 1 else (2 if L <= 3 else (3 if L <= 5 else 4)),
                     "hayalet hızı (oyuncuya oran)": round(min(1.12, (0.56 + 0.52 * prog) * sk), 2),
                     "hata olasılığı": round(max(0.0, (0.55 - 0.07 * (L - 1)) * ek), 2),
                     "güç topu süresi (sn)": round(max(3.0, 9 - 0.65 * (L - 1)), 1)})
    return pd.DataFrame(rows).set_index("seviye")




# ===========================================================================
# 3) VERİTABANI (SQLite)
# ===========================================================================
def init_db():
    DATA.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE, player_name TEXT, score INTEGER,
            level INTEGER, difficulty TEXT, duration INTEGER, dots INTEGER, ghosts INTEGER,
            max_combo INTEGER, result TEXT, ts DATETIME DEFAULT CURRENT_TIMESTAMP, map_id TEXT, view TEXT,
            algo TEXT, skin TEXT, avg_nodes REAL)""")
        cols = [r[1] for r in con.execute("PRAGMA table_info(scores)")]
        for c, t in (("map_id", "TEXT"), ("view", "TEXT"), ("algo", "TEXT"), ("skin", "TEXT"), ("avg_nodes", "REAL")):
            if c not in cols:                                 # eski sürümden geçiş
                con.execute(f"ALTER TABLE scores ADD COLUMN {c} {t}")
        con.commit()


def save_result(ev):
    try:
        mid = str(ev.get("map", ""))[:24]
        algo = str(ev.get("algo", ""))[:24]
        skin = str(ev.get("skin", ""))[:16]
        row = (str(ev["id"])[:40], str(ev.get("name", "Oyuncu"))[:24] or "Oyuncu",
               max(0, min(int(ev.get("score", 0)), 10_000_000)), int(ev.get("level", 1)),
               str(ev.get("difficulty", "Normal"))[:20], int(ev.get("duration", 0)), int(ev.get("dots", 0)),
               int(ev.get("ghosts", 0)), int(ev.get("maxCombo", 0)),
               "win" if ev.get("type") == "win" else "gameover", mid if mid in MAPS else "", "3D" if ev.get("view") == "3D" else "2D",
               algo if algo in ALGOS else "", skin if skin in SKINS else "", float(ev.get("avgNodes", 0) or 0))
        with closing(sqlite3.connect(DB_PATH)) as con:
            con.execute("""INSERT OR IGNORE INTO scores
                (event_id, player_name, score, level, difficulty, duration, dots, ghosts, max_combo, result, map_id, view, algo, skin, avg_nodes)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", row)
            con.commit()
        return True
    except Exception as e:                                   # noqa: BLE001
        st.warning(f"Skor kaydedilemedi: {e}")
        return False


def read_scores(limit=None, difficulty=None, map_id=None, algo=None):
    try:
        q = ("SELECT player_name, score, level, difficulty, duration, dots, ghosts, max_combo, result, ts, "
             "COALESCE(map_id,'') AS map_id, COALESCE(view,'2D') AS view, COALESCE(algo,'') AS algo, "
             "COALESCE(skin,'') AS skin, COALESCE(avg_nodes,0) AS avg_nodes FROM scores")
        where, args = [], []
        for col, val in (("difficulty", difficulty), ("map_id", map_id), ("algo", algo)):
            if val and val != "Hepsi":
                where.append(f"{col} = ?")
                args.append(val)
        if where:
            q += " WHERE " + " AND ".join(where)
        q += " ORDER BY score DESC"
        if limit:
            q += " LIMIT ?"
            args.append(int(limit))
        with closing(sqlite3.connect(DB_PATH)) as con:
            return pd.read_sql_query(q, con, params=args)
    except Exception:                                        # noqa: BLE001
        return pd.DataFrame()


def high_score(map_id=None):
    df = read_scores(1, map_id=map_id)
    return int(df["score"].iloc[0]) if not df.empty else 0


# ===========================================================================
# 4) Q-TABLO DOSYALARI (harita başına)
# ===========================================================================
Q_BASE = {"m3_sehir": "meral", "m3_piramit": "sarmal", "m3_buz": "elmas", "m3_uzay": "disli", "m3_robot": "robotyuz"}


def q_id(map_id):
    return Q_BASE.get(map_id, map_id)


def q_file(qid):
    return DATA / f"qtable_{qid}.json"


def load_q(qid):
    try:
        f = q_file(qid)
        if f.exists():
            raw = json.loads(f.read_text(encoding="utf-8"))
            return {int(k): v for k, v in raw["table"].items()}, raw.get("meta", {}), raw.get("curve", [])
    except Exception:                                        # noqa: BLE001
        pass
    return None, {}, []


def save_q(qid, q, meta, curve):
    DATA.mkdir(exist_ok=True)
    table = {str(k): [round(x, 3) for x in v] for k, v in q.items()}
    q_file(qid).write_text(json.dumps({"table": table, "meta": meta, "curve": curve}, ensure_ascii=False), encoding="utf-8")
    st.session_state.setdefault("q_cache", {})[qid] = (q, meta, curve)


def get_q(qid):
    cache = st.session_state.setdefault("q_cache", {})
    if qid not in cache:
        cache[qid] = load_q(qid)
    return cache[qid]


@st.cache_resource(show_spinner=False, max_entries=12)
def get_graph(layout_key):
    return MazeGraph(list(layout_key))


@st.cache_data(show_spinner=False, max_entries=40)
def cached_map(mid, seed):
    return get_map(mid, seed)

# ===========================================================================
# 5) OYUN BİLEŞENİ (HTML5 Canvas) - dosya sistemine yazılır
# ===========================================================================
COMPONENT_HTML = r'''<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Orbitron:wght@600;800&display=swap" rel="stylesheet">
<style>
html,body{margin:0;padding:0;background:transparent;overflow:hidden;font-family:'Orbitron','Segoe UI',sans-serif;-webkit-user-select:none;user-select:none}
#wrap{position:relative;width:100%;perspective:1500px}
#stage{position:relative;transform-origin:50% 100%;transition:transform .6s ease;border-radius:18px;overflow:hidden;box-shadow:0 14px 50px rgba(0,0,0,.55),0 0 0 2px rgba(255,255,255,.07)}
canvas{display:block;width:100%;outline:none;touch-action:none}
#bar{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;padding:10px 0 2px}
#bar button{background:linear-gradient(180deg,#2b2f6b,#1a1c45);color:#fff;border:1px solid rgba(255,255,255,.18);border-radius:10px;padding:7px 14px;font:600 12px 'Orbitron','Segoe UI',sans-serif;cursor:pointer;transition:transform .12s,box-shadow .12s}
#bar button:hover{transform:translateY(-2px);box-shadow:0 6px 16px rgba(120,120,255,.45)}
#bar button.off{opacity:.45}
#dpad{position:absolute;left:0;right:0;bottom:8px;display:none;pointer-events:none}
#dpad button{pointer-events:auto;position:absolute;width:64px;height:64px;border-radius:50%;border:2px solid rgba(255,255,255,.35);background:rgba(20,20,60,.55);color:#fff;font-size:26px;backdrop-filter:blur(3px)}
</style></head><body>
<div id="wrap">
  <div id="stage"><canvas id="c" tabindex="0"></canvas>
    <div id="dpad">
      <button id="bu" style="left:calc(100% - 140px);bottom:76px">▲</button>
      <button id="bl" style="left:calc(100% - 208px);bottom:30px">◀</button>
      <button id="br" style="left:calc(100% - 72px);bottom:30px">▶</button>
      <button id="bd" style="left:calc(100% - 140px);bottom:0px">▼</button>
    </div>
  </div>
  <div id="bar">
    <button id="bPause">⏸ Duraklat (P)</button>
    <button id="bSnd">🔊 Ses</button>
    <button id="bMus">🎵 Müzik (M)</button>
    <button id="bRes">🔄 Yeniden (R)</button>
    <button id="bCam" style="display:none">📷 Kamera (C)</button>
    <button id="bFull">⛶ Tam Ekran (F)</button>
  </div>
</div>
<script>
(function(){
'use strict';
var DIRS=[[0,-1],[1,0],[0,1],[-1,0]], OPP=[2,3,0,1], PRIO=[0,3,2,1];
var TWO_PI=Math.PI*2;
var cv=document.getElementById('c'), ctx=cv.getContext('2d');
var CFG=null, G=null, LOCAL={sound:null,music:null,cam:null};
var R=0,C=0,M=[],GRP=[],distG=null,N=0,DOOR={x:16,y:10},HOUSE_C={x:16,y:11},EXIT={x:16,y:9},HGT=null,PAL3=null,mapKey='',VP={x:0,y:0,w:800,h:400},CAMV=null,camYaw=0;
var W=800,H=450,S=20,OX=0,OY=0,HUDH=0,BOTH=0,DPR=1;
var wallCache=null,wallKey='';
var stars=[],rain=[],fogs=[],flakes=[];
var lastSig='',lastTs=0,acc=0,rafOn=false;
var FONT_PX="'Press Start 2P','Orbitron',monospace";
var EMOJI='"Segoe UI Emoji","Apple Color Emoji","Noto Color Emoji",sans-serif';

/* ============ TEMALAR ============ */
var THEMES={
 'MERAL Neon':{bg1:'#07071a',bg2:'#140a33',fill:'#0b0b26',letters:['#ff2d95','#ff9f1c','#ffe14d','#2dff9a','#2db8ff'],border:'#6b7cff',blocks:'#4b5bff',house:'#c04bff',dot:'#ffe9a8',pellet:'#fff3b0',text:'#ffffff',sub:'#9aa4ff',accent:'#ffd400',star:'#ffffff',scan:false},
 'Retro Arcade':{bg1:'#000000',bg2:'#050510',fill:'#000000',letters:['#2121ff','#2121ff','#2121ff','#2121ff','#2121ff'],border:'#2121ff',blocks:'#2121ff',house:'#ff7be5',dot:'#ffb8ae',pellet:'#ffffff',text:'#ffffff',sub:'#8c8cff',accent:'#ffff00',star:'#4a4aff',scan:true},
 'Siber Mor':{bg1:'#0d0221',bg2:'#26004d',fill:'#12012e',letters:['#00f5d4','#00f5d4','#f15bb5','#f15bb5','#9b5de5'],border:'#9b5de5',blocks:'#7a3ff2',house:'#fee440',dot:'#c9f7ff',pellet:'#fee440',text:'#ffffff',sub:'#c7a6ff',accent:'#fee440',star:'#d7b6ff',scan:false},
 'Gündüz':{bg1:'#fff7e0',bg2:'#ffe3b3',fill:'#fff2cc',letters:['#e63946','#f77f00','#2a9d8f','#264653','#6a4c93'],border:'#264653',blocks:'#3d5a80',house:'#e76f51',dot:'#e07a5f',pellet:'#d62828',text:'#1d2b3a',sub:'#5c6b7a',accent:'#d62828',star:'#ffffff',scan:false}
};
function TH(){return THEMES[CFG.theme]||THEMES['MERAL Neon'];}

/* ============ SES ============ */
var AC=null,master=null,musicTimer=null,musicStep=0;
function audioInit(){
  if(AC){ if(AC.state==='suspended'){try{AC.resume();}catch(e){}} return; }
  try{ AC=new (window.AudioContext||window.webkitAudioContext)(); master=AC.createGain(); master.gain.value=CFG?CFG.volume:0.5; master.connect(AC.destination);}catch(e){AC=null;}
}
function soundOn(){return LOCAL.sound===null?!!CFG.sound:LOCAL.sound;}
function musicOn(){return LOCAL.music===null?!!CFG.music:LOCAL.music;}
function tone(f,d,type,v,slide,delay){
  if(!AC||!soundOn())return;
  var t=AC.currentTime+(delay||0), o=AC.createOscillator(), g=AC.createGain();
  o.type=type||'square'; o.frequency.setValueAtTime(f,t);
  if(slide) o.frequency.exponentialRampToValueAtTime(Math.max(20,slide),t+d);
  g.gain.setValueAtTime(v||0.12,t); g.gain.exponentialRampToValueAtTime(0.0001,t+d);
  o.connect(g); g.connect(master); o.start(t); o.stop(t+d+0.03);
}
var SFX={
 waka:function(){G.wakaAlt=!G.wakaAlt; tone(G.wakaAlt?460:340,0.07,'triangle',0.15,G.wakaAlt?320:250);},
 power:function(){[330,440,550,660,880].forEach(function(f,i){tone(f,0.12,'square',0.1,f*1.4,i*0.05);});},
 ghost:function(){tone(300,0.28,'sawtooth',0.14,1300);},
 death:function(){tone(740,1.0,'sawtooth',0.16,50);},
 level:function(){[523,659,784,1047,1319].forEach(function(f,i){tone(f,0.18,'square',0.12,null,i*0.11);});},
 fruit:function(){tone(900,0.15,'sine',0.2,1500);tone(1500,0.2,'sine',0.14,1900,0.1);},
 item:function(){tone(600,0.1,'square',0.11,900);tone(900,0.15,'square',0.11,1300,0.08);},
 shield:function(){tone(220,0.35,'triangle',0.2,70);},
 start:function(){[392,523,659,784].forEach(function(f,i){tone(f,0.14,'square',0.11,null,i*0.13);});},
 over:function(){[392,330,262,196].forEach(function(f,i){tone(f,0.32,'sawtooth',0.13,null,i*0.24);});},
 win:function(){[523,659,784,1047,784,1047,1319].forEach(function(f,i){tone(f,0.2,'square',0.12,null,i*0.12);});},
 life:function(){[660,880,1320].forEach(function(f,i){tone(f,0.12,'sine',0.18,null,i*0.08);});},
 click:function(){tone(500,0.05,'square',0.08,700);}
};
var NOTES=[220,262,330,262,220,262,330,392,196,247,294,247,196,247,294,370];
function musicLoop(){
  if(!AC||!G)return;
  if(musicOn()&&soundOn()&&(G.state==='play'||G.state==='ready'||G.state==='menu')&&!G.paused){
    var n=NOTES[musicStep%NOTES.length]*(G.frightT>0?1.5:1);
    tone(n,0.13,'triangle',0.045); if(musicStep%4===0) tone(n/2,0.3,'sine',0.07);
    musicStep++;
  }
}
function startMusicTimer(){ if(musicTimer)return; musicTimer=setInterval(musicLoop,G&&G.frightT>0?120:165); }

/* ============ PARCACIK / YAZI ============ */
function burst(x,y,color,n,spd,life,size){
  if(!CFG.particles) n=Math.ceil(n*0.25);
  for(var i=0;i<n;i++){
    if(G.parts.length>450) break;
    var a=Math.random()*TWO_PI, v=(0.3+Math.random())*spd;
    G.parts.push({x:x,y:y,vx:Math.cos(a)*v,vy:Math.sin(a)*v,life:life*(0.6+Math.random()*0.6),max:life,color:color,size:size*(0.6+Math.random()*0.8)});
  }
}
function ring(x,y,color,maxR){ G.rings.push({x:x,y:y,color:color,r:0,max:maxR,life:0.6,t:0}); }
function floatText(x,y,txt,color,size){ G.floats.push({x:x,y:y,txt:txt,color:color,size:size||1,t:0,life:1.1}); }
function banner(txt,color,dur){ G.banner={txt:txt,color:color||TH().accent,t:0,life:dur||1.6}; }

/* ============ HARITA ============ */
function buildMap(){
  var rows=CFG.layout; R=rows.length; C=rows[0].length; N=R*C; M=[];
  for(var y=0;y<R;y++) M.push(rows[y].split(''));
  GRP=CFG.groups; HGT=CFG.heights||null; PAL3=CFG.pal3d||null; mapKey=CFG.mapKey||'';
  for(var yy0=0;yy0<R;yy0++)for(var xx0=0;xx0<C;xx0++) if(M[yy0][xx0]==='-'){ DOOR={x:xx0,y:yy0}; }
  EXIT={x:DOOR.x,y:DOOR.y-1}; HOUSE_C={x:DOOR.x,y:DOOR.y+1};
  distG=new Int16Array(N*N); distG.fill(-1);
  var q=new Int16Array(N);
  for(var s=0;s<N;s++){
    var sy=(s/C)|0, sx=s%C; if(M[sy][sx]==='#') continue;
    var base=s*N, h=0,t=0; q[t++]=s; distG[base+s]=0;
    while(h<t){
      var cur=q[h++], cy=(cur/C)|0, cx=cur%C, cd=distG[base+cur];
      for(var d=0;d<4;d++){
        var nx=cx+DIRS[d][0], ny=cy+DIRS[d][1];
        if(nx<0||ny<0||nx>=C||ny>=R||M[ny][nx]==='#') continue;
        var ni=ny*C+nx; if(distG[base+ni]>=0) continue;
        distG[base+ni]=cd+1; q[t++]=ni;
      }
    }
  }
  wallKey='';
}
function dist(ax,ay,bx,by){ if(ax<0||ay<0||bx<0||by<0||ax>=C||bx>=C||ay>=R||by>=R) return 999; var v=distG[(ay*C+ax)*N+(by*C+bx)]; return v<0?999:v; }
function isWall(x,y){return x<0||y<0||x>=C||y>=R||M[y][x]==='#';}
function canPlayer(x,y){ if(isWall(x,y))return false; var c=M[y][x]; return c!=='-'&&c!=='H'; }
function canGhostActive(x,y){ if(isWall(x,y))return false; var c=M[y][x]; return c!=='-'&&c!=='H'; }
function canGhostAny(x,y){ return !isWall(x,y); }
function nearestFloor(x,y){
  x=Math.max(1,Math.min(C-2,Math.round(x))); y=Math.max(1,Math.min(R-2,Math.round(y)));
  if(canPlayer(x,y)) return [x,y];
  for(var r=1;r<12;r++) for(var dy=-r;dy<=r;dy++) for(var dx=-r;dx<=r;dx++){
    if(Math.max(Math.abs(dx),Math.abs(dy))!==r) continue;
    if(canPlayer(x+dx,y+dy)) return [x+dx,y+dy];
  }
  return [1,1];
}

/* ============ OYUN DURUMU ============ */
function fresh(){
  G={state:'menu',stateT:0,paused:false,level:1,score:0,lives:CFG.lives,t:0,playTime:0,
     totalDots:0,ghostsEaten:0,maxCombo:0,combo:0,comboT:0,wakaAlt:false,startedAt:0,
     parts:[],rings:[],floats:[],banner:null,shake:0,hit:0,sent:false,nextLife:5000,
     frightT:0,ghostCombo:0,effects:{shield:false,speed:0,magnet:0,freeze:0,dbl:0,turbo:0,fire:0},up:{speed:0,magnet:0,shield:0,power:0,score:0,combo:0,slow:0},stock:{fire:0,freeze:0,turbo:0,bomb:0},cards:[],cardRects:[],sel:0,nodes:0,decisions:0,frightMax:7,picked:[],
     item:null,itemT:12,fruit:null,fruitSpawned:0,modeIdx:0,modeT:0,mode:'scatter',
     tipIdx:0,tipT:0,deathT:0,flash:0,mouth:0,hudScore:0};
  initLevel(true);
}
function modeSchedule(){
  var f=Math.max(0.55,1-0.08*(G.level-1)), e=CFG.ramp==='Kolay'?1.5:(CFG.ramp==='Zor'?0.8:1);
  return [[7*e*f,'scatter'],[20/e,'chase'],[7*e*f,'scatter'],[20/e,'chase'],[5*e*f,'scatter'],[25/e,'chase'],[4*f,'scatter'],[9999,'chase']];
}
function initLevel(full){
  G.dots=[]; G.remaining=0; G.eaten=0; G.fruitSpawned=0; G.item=null; G.itemT=9; G.fruit=null;
  for(var y=0;y<R;y++){ G.dots.push([]); for(var x=0;x<C;x++){ var ch=M[y][x], v=(ch==='.')?1:(ch==='o'?2:0); G.dots[y].push(v); if(v) G.remaining++; } }
  G.sched=modeSchedule(); G.modeIdx=0; G.modeT=0; G.mode='scatter';
  resetActors();
  if(G.up.shield>0||PK().startShield) G.effects.shield=true;
}
function playerBaseSpeed(){ var v=baseSpeed()*(PK().speed||1); if(G&&G.up) v*=1+0.06*G.up.speed; return v; }
function ghostMult(){ return levelParams().speed*(1-0.05*G.up.slow); }
function resetActors(){
  var sx=16,sy=13;
  for(var y=0;y<R;y++)for(var x=0;x<C;x++) if(M[y][x]==='P'){sx=x;sy=y;}
  G.p={tx:sx,ty:sy,dir:-1,prog:0,face:1,want:-1,speed:0,anim:0,alive:true,inv:0};
  var rel=function(b){ return b/(1+0.18*(G.level-1)); };
  var k1=nearestFloor(1,1),k2=nearestFloor(C-2,1),k3=nearestFloor(C-2,R-2),k4=nearestFloor(1,R-2);
  var cfgs=[
   {n:'Blinky',c:'#ff2d2d',x:EXIT.x,y:EXIT.y,mode:'active',t:0,sc:k2},
   {n:'Pinky',c:'#ffb8ff',x:HOUSE_C.x,y:HOUSE_C.y,mode:'house',t:rel(1.5),sc:k1},
   {n:'Inky',c:'#27e0ff',x:HOUSE_C.x-1,y:HOUSE_C.y,mode:'house',t:rel(4.5),sc:k3},
   {n:'Clyde',c:'#ffb347',x:HOUSE_C.x+1,y:HOUSE_C.y,mode:'house',t:rel(8),sc:k4}];
  G.ghosts=cfgs.slice(0,levelParams().ghosts).map(function(o,i){
    return {id:i,name:o.n,color:o.c,tx:o.x,ty:o.y,dir:o.mode==='active'?3:-1,prog:0,mode:o.mode,
            release:o.t,fright:false,scatter:{x:o.sc[0],y:o.sc[1]},speed:0,reverse:false,bob:Math.random()*6};
  });
  G.frightT=0; G.ghostCombo=0; G.effects.freeze=0; G.effects.fire=0; G.effects.turbo=0;
}
function startPlaying(){
  G.state='ready'; G.stateT=0; G.startedAt=performance.now(); G.sent=false;
  banner('HAZIR!',TH().accent,2.2); SFX.start();
}
function newRun(){ var keep=CFG; fresh(); startPlaying(); }

/* ============ HAREKET ============ */
function moveEntity(e,dt,decide,onArrive){
  var rem=e.speed*dt, guard=0;
  while(rem>1e-9&&guard++<10){
    if(e.dir<0||e.prog<=1e-9){
      var d=decide(e);
      if(d<0){e.dir=-1;e.prog=0;return;}
      e.dir=d; e.prog=0;
    }
    var need=1-e.prog;
    if(rem>=need){ e.prog=0; e.tx+=DIRS[e.dir][0]; e.ty+=DIRS[e.dir][1]; rem-=need; onArrive(e); }
    else { e.prog+=rem; rem=0; }
  }
}
function posOf(e){ var d=e.dir>=0?DIRS[e.dir]:[0,0]; return [e.tx+d[0]*e.prog, e.ty+d[1]*e.prog]; }
function setWant(d){
  var p=G.p; if(!p||!p.alive) return; p.want=d;
  if(p.dir>=0&&p.prog>0&&d===OPP[p.dir]){ p.tx+=DIRS[p.dir][0]; p.ty+=DIRS[p.dir][1]; p.prog=1-p.prog; p.dir=d; p.face=d; }
}
function playerDecide(p){
  if(p.want>=0&&canPlayer(p.tx+DIRS[p.want][0],p.ty+DIRS[p.want][1])){ p.face=p.want; return p.want; }
  if(p.dir>=0&&canPlayer(p.tx+DIRS[p.dir][0],p.ty+DIRS[p.dir][1])) return p.dir;
  return -1;
}
function comboMult(){ return Math.min(5,1+Math.floor(G.combo/10)); }
function addScore(v){
  G.score+=Math.round(v*(1+0.1*G.up.score));
  if(G.score>=G.nextLife){ G.nextLife+=5000; G.lives++; SFX.life(); banner('❤ EKSTRA CAN!','#ff5b7a',1.4); }
}
function eatDot(x,y){
  var v=G.dots[y][x]; if(!v) return;
  G.dots[y][x]=0; G.remaining--; G.eaten++; G.totalDots++;
  var mult=comboMult()*(G.effects.dbl>0?2:1);
  var _s=sp(x,y), cx=_s[0], cy=_s[1];
  if(v===1){
    G.combo=(G.comboT>0)?G.combo+1:1; G.comboT=1.3+0.4*G.up.combo+(PK().comboWin||0); if(G.combo>G.maxCombo)G.maxCombo=G.combo;
    addScore(10*mult); SFX.waka(); burst(cx,cy,TH().dot,3,S*3,0.35,S*0.08);
    if(G.combo>0&&G.combo%10===0){ floatText(cx,cy-S,'KOMBO x'+comboMult(),'#ffd400',1.1); }
  } else {
    addScore(50*mult); SFX.power(); burst(cx,cy,'#ffffff',26,S*7,0.7,S*0.14); ring(cx,cy,'#ffffff',S*5);
    G.frightMax=Math.max(2.5,levelParams().fright)*(1+0.25*G.up.power)*(PK().powerMul||1); G.frightT=G.frightMax; G.ghostCombo=0; rumble(120,0.4,0.2); G.shake=Math.max(G.shake,2);
    G.ghosts.forEach(function(g){ if(g.mode==='active'||g.mode==='leaving'){ g.fright=true; g.reverse=true; } });
    banner('GÜÇ MODU!','#7df9ff',1.2);
  }
  if(G.eaten===70||G.eaten===170) spawnFruit();
  if(G.remaining<=0) levelClear();
}
function spawnFruit(){
  var f=['🍒','🍓','🍊','🍎','🍇','🍉'],vals=[100,300,500,700,1000,1500], i=Math.min(G.level-1,5);
  G.fruit={x:EXIT.x,y:EXIT.y,emoji:f[i],val:vals[i],t:10};
  banner(f[i]+' MEYVE!','#ff8fa3',1.2);
}
var ITEMS=[{k:'shield',e:'🛡️',n:'KALKAN',c:'#4cc9f0',w:3},{k:'speed',e:'⚡',n:'HIZ',c:'#ffd400',w:3},{k:'magnet',e:'🧲',n:'MIKNATIS',c:'#ff6b6b',w:3},{k:'freeze',e:'❄️',n:'DONDURMA',c:'#9be7ff',w:2},{k:'dbl',e:'💎',n:'ÇİFT PUAN',c:'#c77dff',w:3},{k:'life',e:'❤️',n:'CAN',c:'#ff4d6d',w:1}];
function spawnItem(){
  var tot=0; ITEMS.forEach(function(i){tot+=i.w;}); var r=Math.random()*tot, it=ITEMS[0];
  for(var i=0;i<ITEMS.length;i++){ r-=ITEMS[i].w; if(r<=0){it=ITEMS[i];break;} }
  var tries=0,x,y,p=G.p;
  do{ x=1+((Math.random()*(C-2))|0); y=1+((Math.random()*(R-2))|0); tries++; }
  while((!canPlayer(x,y)||dist(x,y,p.tx,p.ty)<7)&&tries<80);
  if(tries>=80) return;
  G.item={x:x,y:y,def:it,t:12};
}
function pickItem(){
  var d=G.item.def, _s=sp(G.item.x,G.item.y), cx=_s[0], cy=_s[1];
  SFX.item(); burst(cx,cy,d.c,18,S*5,0.6,S*0.12); ring(cx,cy,d.c,S*3.5);
  if(d.k==='shield') G.effects.shield=true;
  else if(d.k==='speed') G.effects.speed=8;
  else if(d.k==='magnet') G.effects.magnet=9*(PK().magnetMul||1);
  else if(d.k==='freeze') G.effects.freeze=4;
  else if(d.k==='dbl') G.effects.dbl=10;
  else if(d.k==='life'){ G.lives=Math.min(6,G.lives+1); SFX.life(); }
  floatText(cx,cy-S*0.8,d.e+' '+d.n,d.c,1.1); addScore(100); G.item=null; G.itemT=14+Math.random()*8;
}
function onPlayerArrive(p){
  eatDot(p.tx,p.ty);
  if(G.item&&G.item.x===p.tx&&G.item.y===p.ty) pickItem();
  if(G.fruit&&G.fruit.x===p.tx&&G.fruit.y===p.ty){
    var _s=sp(p.tx,p.ty), cx=_s[0], cy=_s[1];
    addScore(G.fruit.val*(G.effects.dbl>0?2:1)); SFX.fruit(); burst(cx,cy,'#ff8fa3',20,S*6,0.7,S*0.13);
    floatText(cx,cy-S*0.8,'+'+G.fruit.val,'#ff8fa3',1.2); G.fruit=null;
  }
}

/* ============ HAYALET YZ ============ */
function validDirs(g,noRev,house){
  var out=[], rev=g.dir>=0?OPP[g.dir]:-1;
  for(var i=0;i<4;i++){ var d=PRIO[i], nx=g.tx+DIRS[d][0], ny=g.ty+DIRS[d][1];
    if(!(house?canGhostAny(nx,ny):canGhostActive(nx,ny))) continue;
    if(noRev&&d===rev) continue; out.push(d); }
  if(out.length===0&&rev>=0&&(house?canGhostAny(g.tx+DIRS[rev][0],g.ty+DIRS[rev][1]):canGhostActive(g.tx+DIRS[rev][0],g.ty+DIRS[rev][1]))) out.push(rev);
  return out;
}
function ghostTarget(g){
  if(G.mode==='scatter') return [g.scatter.x,g.scatter.y];
  var p=G.p, pd=p.dir>=0?p.dir:p.face, dx=DIRS[pd][0], dy=DIRS[pd][1];
  if(g.id===0) return [p.tx,p.ty];
  if(g.id===1) return [p.tx+dx*4,p.ty+dy*4];
  if(g.id===2){ var b=G.ghosts[0], ax=p.tx+dx*2, ay=p.ty+dy*2; return [ax*2-b.tx,ay*2-b.ty]; }
  return dist(g.tx,g.ty,p.tx,p.ty)>8?[p.tx,p.ty]:[g.scatter.x,g.scatter.y];
}
function chooseBy(g,opts,metric){
  var best=opts[0],bv=1e9;
  for(var i=0;i<opts.length;i++){ var d=opts[i], v=metric(g.tx+DIRS[d][0],g.ty+DIRS[d][1]); if(v<bv-1e-9){bv=v;best=d;} }
  return best;
}
function qState(g){
  var p=G.p, dx=Math.sign(p.tx-g.tx), dy=Math.sign(p.ty-g.ty), dd=dist(g.tx,g.ty,p.tx,p.ty);
  var db=dd<=4?0:(dd<=10?1:2), mask=0;
  for(var d=0;d<4;d++) if(canGhostActive(g.tx+DIRS[d][0],g.ty+DIRS[d][1])) mask|=(1<<d);
  return ((((dy+1)*3+(dx+1))*3+db)*16+mask)*4+(g.dir>=0?g.dir:0);
}
function ghostDecide(g){
  if(g.mode==='house') return -1;
  if(g.mode==='leaving'||g.mode==='eyes'){
    var tg=g.mode==='eyes'?HOUSE_C:EXIT, o=validDirs(g,false,true);
    if(!o.length) return -1;
    return chooseBy(g,o,function(x,y){return dist(x,y,tg.x,tg.y);});
  }
  if(g.reverse){ g.reverse=false; var rv=g.dir>=0?OPP[g.dir]:-1; if(rv>=0&&canGhostActive(g.tx+DIRS[rv][0],g.ty+DIRS[rv][1])) return rv; }
  var opts=validDirs(g,true,false); if(!opts.length) return -1;
  if(opts.length===1) return opts[0];
  if(g.fright) return opts[(Math.random()*opts.length)|0];
  var t=ghostTarget(g), tx=t[0], ty=t[1], lp=levelParams(), algo=algoFor(g);
  if(G.mode==='chase'&&Math.random()<lp.err) return opts[(Math.random()*opts.length)|0];
  if(algo==='Rastgele') return opts[(Math.random()*opts.length)|0];
  if(algo==='Açgözlü (Öklid)') return chooseBy(g,opts,function(x,y){return (x-tx)*(x-tx)+(y-ty)*(y-ty);});
  if(algo==='Q-Öğrenme'){
    if(CFG.qtable&&G.mode==='chase'){ var q=CFG.qtable[qState(g)];
      if(q){ var best=opts[0],bv=-1e9; for(var i=0;i<opts.length;i++){ if(q[opts[i]]>bv){bv=q[opts[i]];best=opts[i];} } return best; } }
    algo='A*';
  }
  return algoChoose(g,opts,nearestFloor(tx,ty),algo);
}
function onGhostArrive(g){
  if(g.mode==='leaving'&&g.tx===EXIT.x&&g.ty===EXIT.y){ g.mode='active'; g.dir=Math.random()<0.5?1:3; g.prog=0; }
  else if(g.mode==='eyes'&&g.tx===HOUSE_C.x&&g.ty===HOUSE_C.y){ g.mode='leaving'; g.fright=false; }
}
function ghostSpeed(g){
  var b=baseSpeed()*ghostMult();
  if(g.mode==='eyes') return baseSpeed()*1.8;
  if(g.mode==='leaving') return b*0.6;
  if(g.fright) return b*0.55;
  return b;
}

/* ============ GUNCELLEME ============ */
function levelClear(){
  G.state='clear'; G.stateT=0; G.flash=0; SFX.level();
  var bonus=500*G.level+G.lives*100; addScore(bonus);
  banner('SEVİYE '+G.level+' TAMAM! +'+bonus,'#7df9ff',2.4);
  G.fruit=null; G.item=null;
}
function killPlayer(){
  G.state='dying'; G.stateT=0; G.p.alive=false; SFX.death(); G.shake=9; rumble(450,1,0.6);
  var pp=posOf(G.p), _s=sp(pp[0],pp[1]); burst(_s[0],_s[1],'#ffd400',34,S*8,0.9,S*0.16);
}
function finish(type){
  if(G.sent) return; G.sent=true;
  var ev={id:Date.now()+'-'+Math.floor(Math.random()*1e7),type:type,score:G.score,level:G.level,dots:G.totalDots,
          ghosts:G.ghostsEaten,duration:Math.round(G.playTime),maxCombo:G.maxCombo,difficulty:CFG.ramp,algo:CFG.algo,skin:CFG.skin,avgNodes:G.decisions?Math.round(G.nodes/G.decisions*10)/10:0,perks:(G.picked||[]).join(','),name:CFG.playerName,map:CFG.mapId||'',view:CFG.view||'2D'};
  window.__lastEvent=ev;
  post('streamlit:setComponentValue',{value:ev,dataType:'json'});
}
function step(dt){
  G.t+=dt; G.stateT+=dt;
  if(G.banner){ G.banner.t+=dt; if(G.banner.t>G.banner.life) G.banner=null; }
  var st=G.state;
  if(st==='ready'){ if(G.stateT>2.2){ G.state='play'; G.stateT=0; } return; }
  if(st==='dying'){
    if(G.stateT>1.9){
      G.lives--;
      if(G.lives<=0){ G.state='over'; G.stateT=0; SFX.over(); finish('gameover'); }
      else { resetActors(); G.combo=0; G.state='ready'; G.stateT=0; banner('HAZIR!',TH().accent,2); }
    }
    return;
  }
  if(st==='clear'){
    G.flash+=dt;
    if(G.stateT>2.8){
      if(G.level>=CFG.levels){ G.state='win'; G.stateT=0; SFX.win(); addScore(1000); finish('win'); }
      else { G.cards=makeCards(); G.sel=0; if(!G.cards.length) nextLevel(); else { G.state='perk'; G.stateT=0; SFX.item(); } }
    }
    return;
  }
  if(st==='perk') return;
  if(st!=='play') return;
  if(G.hit>0){ G.hit-=dt; return; }
  G.playTime+=dt;
  // zamanlayicilar
  if(G.comboT>0){ G.comboT-=dt; if(G.comboT<=0) G.combo=0; }
  var E=G.effects; if(E.speed>0)E.speed-=dt; if(E.magnet>0)E.magnet-=dt; if(E.freeze>0)E.freeze-=dt; if(E.dbl>0)E.dbl-=dt; if(E.turbo>0)E.turbo-=dt; if(E.fire>0)E.fire-=dt;
  if(G.frightT>0){ G.frightT-=dt; if(G.frightT<=0){ G.ghosts.forEach(function(g){g.fright=false;}); } }
  else { G.modeT+=dt; var cur=G.sched[G.modeIdx]; if(cur&&G.modeT>=cur[0]&&G.modeIdx<G.sched.length-1){ G.modeIdx++; G.modeT=0; G.mode=G.sched[G.modeIdx][1];
         G.ghosts.forEach(function(g){ if(g.mode==='active') g.reverse=true; }); } }
  if(!G.item){ G.itemT-=dt; if(G.itemT<=0) spawnItem(); } else { G.item.t-=dt; if(G.item.t<=0){ G.item=null; G.itemT=12+Math.random()*8; } }
  if(G.fruit){ G.fruit.t-=dt; if(G.fruit.t<=0) G.fruit=null; }
  // oyuncu
  var p=G.p; p.speed=playerBaseSpeed()*(E.speed>0?1.3:1)*(E.turbo>0?1.5:1);
  var before=p.dir>=0;
  moveEntity(p,dt,playerDecide,onPlayerArrive);
  if(G.state!=='play') return;
  if(p.dir>=0) p.anim+=dt*(E.speed>0?20:15);
  // miknatis
  var mr=(E.magnet>0?4:0); if(G.up.magnet>0) mr=Math.max(mr,1+G.up.magnet);
  if(mr>0){
    for(var yy=Math.max(1,p.ty-mr);yy<=Math.min(R-2,p.ty+mr);yy++) for(var xx=Math.max(1,p.tx-mr);xx<=Math.min(C-2,p.tx+mr);xx++){
      if(G.dots[yy][xx]===1&&Math.abs(xx-p.tx)+Math.abs(yy-p.ty)<=mr){ eatDot(xx,yy); if(G.state!=='play') return; }
    }
  }
  // hayaletler
  G.ghosts.forEach(function(g){
    g.bob+=dt*6;
    if(g.mode==='house'){ g.release-=dt; if(g.release<=0){ g.mode='leaving'; g.dir=-1; g.prog=0; if(G.frightT>0) g.fright=true; } return; }
    if(E.freeze>0&&g.mode!=='eyes') return;
    g.speed=ghostSpeed(g); moveEntity(g,dt,ghostDecide,onGhostArrive);
  });
  // carpisma
  var pp=posOf(p);
  for(var i=0;i<G.ghosts.length;i++){
    var g=G.ghosts[i]; if(g.mode==='house'||g.mode==='eyes') continue;
    var gp=posOf(g), dx=gp[0]-pp[0], dy=gp[1]-pp[1];
    if(dx*dx+dy*dy<0.42){
      var _s=sp(gp[0],gp[1]), gx=_s[0], gy=_s[1];
      if(g.fright){
        g.mode='eyes'; g.fright=false; G.ghostCombo++; G.ghostsEaten++;
        var pts=Math.round(200*Math.pow(2,G.ghostCombo-1)*(E.dbl>0?2:1)*(PK().ghostPts||1)); addScore(pts); SFX.ghost(); rumble(150,0.5,0.3); G.hit=0.35; G.shake=3;
        burst(gx,gy,g.color,26,S*7,0.7,S*0.14); ring(gx,gy,g.color,S*4); floatText(gx,gy-S*0.4,'+'+pts,'#7df9ff',1.3);
      } else if(p.inv<=0){
        if(E.shield){ E.shield=false; p.inv=PK().invAfter||1.6; SFX.shield(); ring(gx,gy,'#4cc9f0',S*5); burst(gx,gy,'#4cc9f0',24,S*7,0.7,S*0.14); floatText(gx,gy-S*0.5,'KALKAN KIRILDI','#4cc9f0',1); }
        else { killPlayer(); return; }
      }
    }
  }
  if(p.inv>0) p.inv-=dt;
}

/* ============ CIZIM: ARKA PLAN & DUVAR ============ */
function initFx(){
  stars=[]; for(var i=0;i<70;i++) stars.push({x:Math.random(),y:Math.random(),r:0.4+Math.random()*1.4,s:0.2+Math.random()*0.8,p:Math.random()*6});
  rain=[]; for(var j=0;j<140;j++) rain.push({x:Math.random(),y:Math.random(),l:0.015+Math.random()*0.03,v:0.7+Math.random()*0.8});
  flakes=[]; for(var k=0;k<90;k++) flakes.push({x:Math.random(),y:Math.random(),r:1+Math.random()*2.5,v:0.04+Math.random()*0.08,p:Math.random()*6});
  fogs=[]; for(var m=0;m<7;m++) fogs.push({x:Math.random(),y:Math.random(),r:0.15+Math.random()*0.2,v:0.01+Math.random()*0.02});
}
function resize(){
  var wrap=document.getElementById('wrap'); DPR=Math.min(2,window.devicePixelRatio||1);
  W=Math.max(320,Math.floor(wrap.clientWidth||window.innerWidth||900)); if(!C) return;
  S=Math.max(8,Math.min(44,Math.floor(W/C),Math.floor(700/(R+4.7))));
  HUDH=Math.round(S*3.0); BOTH=Math.round(S*1.7);
  H=HUDH+R*S+BOTH; OX=Math.floor((W-C*S)/2); OY=HUDH;
  VP=(CFG&&CFG.view==='3D')?{x:0,y:OY,w:W,h:R*S}:{x:OX,y:OY,w:C*S,h:R*S};
  cv.width=Math.floor(W*DPR); cv.height=Math.floor(H*DPR); cv.style.height=H+'px';
  ctx.setTransform(DPR,0,0,DPR,0,0); wallKey='';
  var total=H+52; post('streamlit:setFrameHeight',{height:total});
  document.getElementById('dpad').style.display=('ontouchstart' in window)?'block':'none';
  document.getElementById('stage').style.transform='rotateX('+(CFG&&CFG.tilt&&CFG.view!=='3D'?CFG.tilt:0)+'deg)';
  document.getElementById('bCam').style.display=(CFG&&CFG.view==='3D')?'':'none';
}
function rr(c,x,y,w,h,r){ c.beginPath(); c.moveTo(x+r,y); c.arcTo(x+w,y,x+w,y+h,r); c.arcTo(x+w,y+h,x,y+h,r); c.arcTo(x,y+h,x,y,r); c.arcTo(x,y,x+w,y,r); c.closePath(); }
function buildWalls(){
  var key=CFG.theme+'|'+S+'|'+W+'|'+mapKey; if(key===wallKey&&wallCache) return; wallKey=key;
  var th=TH(), off=document.createElement('canvas'); off.width=Math.floor(C*S*DPR); off.height=Math.floor(R*S*DPR);
  var c=off.getContext('2d'); c.setTransform(DPR,0,0,DPR,0,0);
  function wcol(x,y){ var g=GRP[y][x]; return g>=0?th.letters[g]:(g===-3?th.house:(g===-2?th.blocks:th.border)); }
  var ins=S*0.16, lw=Math.max(2,S*0.11);
  // dolgu
  for(var y=0;y<R;y++)for(var x=0;x<C;x++) if(M[y][x]==='#'){ c.fillStyle=th.fill; c.fillRect(x*S-0.5,y*S-0.5,S+1,S+1); }
  c.lineCap='round'; c.lineJoin='round';
  for(var pass=0;pass<2;pass++){
    for(var y2=0;y2<R;y2++)for(var x2=0;x2<C;x2++){
      if(M[y2][x2]!=='#') continue;
      var col=wcol(x2,y2), X=x2*S, Y=y2*S;
      var up=isWall(x2,y2-1), dn=isWall(x2,y2+1), lf=isWall(x2-1,y2), rt=isWall(x2+1,y2);
      c.strokeStyle=col; c.lineWidth=pass===0?lw*2.4:lw; c.globalAlpha=pass===0?0.28:1;
      c.shadowColor=col; c.shadowBlur=pass===0?S*0.55:S*0.18;
      c.beginPath();
      if(!up){ c.moveTo(X+(lf?0:ins),Y+ins); c.lineTo(X+S-(rt?0:ins),Y+ins); }
      if(!dn){ c.moveTo(X+(lf?0:ins),Y+S-ins); c.lineTo(X+S-(rt?0:ins),Y+S-ins); }
      if(!lf){ c.moveTo(X+ins,Y+(up?0:ins)); c.lineTo(X+ins,Y+S-(dn?0:ins)); }
      if(!rt){ c.moveTo(X+S-ins,Y+(up?0:ins)); c.lineTo(X+S-ins,Y+S-(dn?0:ins)); }
      // ic koseler (cukur birlesme)
      if(up&&lf&&!isWall(x2-1,y2-1)){ c.moveTo(X+ins,Y); c.quadraticCurveTo(X+ins,Y+ins,X,Y+ins); }
      if(up&&rt&&!isWall(x2+1,y2-1)){ c.moveTo(X+S-ins,Y); c.quadraticCurveTo(X+S-ins,Y+ins,X+S,Y+ins); }
      if(dn&&lf&&!isWall(x2-1,y2+1)){ c.moveTo(X+ins,Y+S); c.quadraticCurveTo(X+ins,Y+S-ins,X,Y+S-ins); }
      if(dn&&rt&&!isWall(x2+1,y2+1)){ c.moveTo(X+S-ins,Y+S); c.quadraticCurveTo(X+S-ins,Y+S-ins,X+S,Y+S-ins); }
      c.stroke();
    }
  }
  c.globalAlpha=1; c.shadowBlur=0;
  // hayalet evi kapisi
  for(var yy=0;yy<R;yy++)for(var xx=0;xx<C;xx++) if(M[yy][xx]==='-'){
    c.fillStyle=th.house; c.shadowColor=th.house; c.shadowBlur=S*0.4; c.fillRect(xx*S+S*0.08,yy*S+S*0.4,S*0.84,S*0.2); c.shadowBlur=0; }
  wallCache=off;
}
function drawBackground(t){
  var th=TH(), g=ctx.createLinearGradient(0,0,0,H); g.addColorStop(0,th.bg1); g.addColorStop(1,th.bg2);
  ctx.fillStyle=g; ctx.fillRect(0,0,W,H);
  if(!CFG.reduceMotion){
    ctx.fillStyle=th.star;
    for(var i=0;i<stars.length;i++){ var s=stars[i]; ctx.globalAlpha=0.25+0.45*Math.abs(Math.sin(t*s.s+s.p));
      ctx.beginPath(); ctx.arc(s.x*W,((s.y+t*0.004*s.s)%1)*H,s.r,0,TWO_PI); ctx.fill(); }
    ctx.globalAlpha=1;
  }
}
function drawDots(t){
  var th=TH(), pulse=0.75+0.25*Math.sin(t*7);
  for(var y=0;y<R;y++)for(var x=0;x<C;x++){
    var v=G.dots[y][x]; if(!v) continue;
    var cx=OX+(x+0.5)*S, cy=OY+(y+0.5)*S;
    if(v===1){ ctx.fillStyle=th.dot; ctx.shadowColor=th.dot; ctx.shadowBlur=S*0.25; ctx.beginPath(); ctx.arc(cx,cy,S*0.1,0,TWO_PI); ctx.fill(); ctx.shadowBlur=0; }
    else { var r=S*0.27*pulse+S*0.05, gg=ctx.createRadialGradient(cx-r*0.3,cy-r*0.3,r*0.1,cx,cy,r);
      gg.addColorStop(0,'#ffffff'); gg.addColorStop(1,th.pellet); ctx.fillStyle=gg; ctx.shadowColor=th.pellet; ctx.shadowBlur=S*0.9;
      ctx.beginPath(); ctx.arc(cx,cy,r,0,TWO_PI); ctx.fill(); ctx.shadowBlur=0; }
  }
}
function emoji(ch,cx,cy,size){ ctx.font=Math.round(size)+'px '+EMOJI; ctx.textAlign='center'; ctx.textBaseline='middle'; ctx.fillText(ch,cx,cy); }
function drawItems(t){
  if(G.item){ var it=G.item, cx=OX+(it.x+0.5)*S, cy=OY+(it.y+0.5)*S+Math.sin(t*4)*S*0.08;
    if(it.t>3||Math.floor(t*8)%2===0){
      var gg=ctx.createRadialGradient(cx,cy,S*0.1,cx,cy,S*0.9); gg.addColorStop(0,it.def.c+'cc'); gg.addColorStop(1,it.def.c+'00');
      ctx.fillStyle=gg; ctx.beginPath(); ctx.arc(cx,cy,S*0.9,0,TWO_PI); ctx.fill();
      ctx.fillStyle='#fff'; emoji(it.def.e,cx,cy,S*0.85); } }
  if(G.fruit){ var f=G.fruit, fx=OX+(f.x+0.5)*S, fy=OY+(f.y+0.5)*S+Math.sin(t*5)*S*0.1;
    if(f.t>3||Math.floor(t*8)%2===0){ ctx.save(); ctx.shadowColor='#ff8fa3'; ctx.shadowBlur=S*0.8; ctx.fillStyle='#fff'; emoji(f.emoji,fx,fy,S*0.95); ctx.restore(); } }
}

/* ============ CIZIM: KARAKTERLER ============ */
function drawPlayer(t){ var pos=posOf(G.p); drawPlayerAt(OX+(pos[0]+0.5)*S,OY+(pos[1]+0.5)*S,S,t); }
function drawPlayerAt(cx,cy,S,t,rotv,dirv){
  var p=G.p, r=S*0.44, rot=(rotv!==undefined?rotv:[-Math.PI/2,0,Math.PI/2,Math.PI][p.face]), dv=dirv||DIRS[p.face];
  var skin=CFG.skin, E=G.effects;
  if(p.inv>0&&Math.floor(t*14)%2===0) ctx.globalAlpha=0.45;
  if(E.shield){ ctx.strokeStyle='#4cc9f0'; ctx.lineWidth=S*0.09; ctx.shadowColor='#4cc9f0'; ctx.shadowBlur=S*0.6; ctx.globalAlpha=0.6+0.3*Math.sin(t*8);
    ctx.beginPath(); ctx.arc(cx,cy,r*1.4,0,TWO_PI); ctx.stroke(); ctx.shadowBlur=0; ctx.globalAlpha=1; }
  if(E.speed>0&&p.dir>=0){ var bx=-dv[0],by=-dv[1];
    for(var i=1;i<=3;i++){ ctx.globalAlpha=0.22/i; ctx.fillStyle='#ffd400'; ctx.beginPath(); ctx.arc(cx+bx*S*0.42*i,cy+by*S*0.42*i,r*(1-0.17*i),0,TWO_PI); ctx.fill(); } ctx.globalAlpha=1; }
  var mouth=p.alive?(0.04+0.26*Math.abs(Math.sin(p.anim))):0.04;
  if(!p.alive){ var k=Math.min(1,G.stateT/1.5); mouth=0.04+0.96*k; }
  if(E.fire>0&&p.alive) flameAura(cx,cy,S,r,t);
  if(SK2[skin]){ SK2[skin](cx,cy,S,r,rot,dv,mouth,t,p); ctx.globalAlpha=1; return; }
  if(skin==='Robot'){
    ctx.save(); ctx.translate(cx,cy);
    var hg=ctx.createLinearGradient(-r,-r,r,r); hg.addColorStop(0,'#e8f1ff'); hg.addColorStop(1,'#7aa2d8');
    ctx.shadowColor='#7df9ff'; ctx.shadowBlur=S*0.5; ctx.fillStyle=hg; rr(ctx,-r,-r*0.85,r*2,r*1.75,r*0.38); ctx.fill(); ctx.shadowBlur=0;
    ctx.fillStyle='#0d1b3a'; rr(ctx,-r*0.78,-r*0.5,r*1.56,r*0.72,r*0.25); ctx.fill();
    var ex=dv[0]*r*0.14, ey=dv[1]*r*0.1, led=(Math.floor(t*3)%7===0)?0.2:1;
    ctx.fillStyle='#7df9ff'; ctx.globalAlpha=led; ctx.beginPath(); ctx.arc(-r*0.34+ex,-r*0.14+ey,r*0.16,0,TWO_PI); ctx.arc(r*0.34+ex,-r*0.14+ey,r*0.16,0,TWO_PI); ctx.fill(); ctx.globalAlpha=1;
    ctx.fillStyle='#0d1b3a'; var mo=p.alive?(0.15+0.5*mouth):0.8; ctx.fillRect(-r*0.4,r*0.38,r*0.8,r*0.12+r*mo*0.3);
    ctx.strokeStyle='#ffd400'; ctx.lineWidth=S*0.07; ctx.beginPath(); ctx.moveTo(0,-r*0.85); ctx.lineTo(0,-r*1.25); ctx.stroke();
    ctx.fillStyle=(Math.floor(t*4)%2)?'#ff4d6d':'#ffd400'; ctx.beginPath(); ctx.arc(0,-r*1.3,r*0.14,0,TWO_PI); ctx.fill(); ctx.restore();
  } else if(skin==='Fare'){
    ctx.save(); ctx.translate(cx,cy); ctx.shadowColor='#ffd7e6'; ctx.shadowBlur=S*0.3;
    ctx.fillStyle='#b9bcc6'; ctx.beginPath(); ctx.arc(-r*0.72,-r*0.72,r*0.46,0,TWO_PI); ctx.arc(r*0.72,-r*0.72,r*0.46,0,TWO_PI); ctx.fill();
    ctx.fillStyle='#ffb3c9'; ctx.beginPath(); ctx.arc(-r*0.72,-r*0.72,r*0.28,0,TWO_PI); ctx.arc(r*0.72,-r*0.72,r*0.28,0,TWO_PI); ctx.fill();
    var mg=ctx.createRadialGradient(-r*0.3,-r*0.3,r*0.1,0,0,r); mg.addColorStop(0,'#f1f2f7'); mg.addColorStop(1,'#8e93a3'); ctx.fillStyle=mg;
    ctx.beginPath(); ctx.arc(0,0,r,0,TWO_PI); ctx.fill(); ctx.shadowBlur=0;
    var fx=dv[0]*r*0.25, fy=dv[1]*r*0.2;
    ctx.fillStyle='#222'; ctx.beginPath(); ctx.arc(-r*0.35+fx,-r*0.2+fy,r*0.12,0,TWO_PI); ctx.arc(r*0.35+fx,-r*0.2+fy,r*0.12,0,TWO_PI); ctx.fill();
    ctx.fillStyle='#ff6f91'; ctx.beginPath(); ctx.arc(fx*2.2,r*0.15+fy*2,r*0.14,0,TWO_PI); ctx.fill();
    ctx.strokeStyle='#e0e0e8'; ctx.lineWidth=S*0.03; ctx.beginPath(); for(var w=-1;w<=1;w+=2){ ctx.moveTo(w*r*0.2+fx*2,r*0.2+fy*2); ctx.lineTo(w*r*0.9+fx,r*0.12+fy+(w*0)); ctx.moveTo(w*r*0.2+fx*2,r*0.28+fy*2); ctx.lineTo(w*r*0.9+fx,r*0.38+fy);} ctx.stroke(); ctx.restore();
  } else {
    var gr=ctx.createRadialGradient(cx-r*0.3,cy-r*0.3,r*0.1,cx,cy,r); gr.addColorStop(0,'#fff6a8'); gr.addColorStop(1,'#ffcc00');
    ctx.shadowColor='#ffd400'; ctx.shadowBlur=S*0.7; ctx.fillStyle=gr; ctx.beginPath();
    var m=mouth*Math.PI; if(mouth>=0.99){ m=Math.PI; }
    ctx.arc(cx,cy,r,rot+m,rot+TWO_PI-m); ctx.lineTo(cx,cy); ctx.closePath(); ctx.fill(); ctx.shadowBlur=0;
    if(p.alive){ ctx.fillStyle='#111'; var ea=rot-Math.PI/2.4; ctx.beginPath(); ctx.arc(cx+Math.cos(ea)*r*0.45,cy+Math.sin(ea)*r*0.45,r*0.1,0,TWO_PI); ctx.fill(); }
  }
  ctx.globalAlpha=1;
}
function drawGhost(g,t){ var pos=posOf(g); drawGhostAt(g,OX+(pos[0]+0.5)*S,OY+(pos[1]+0.5)*S,S,t); }
function drawGhostAt(g,cx,cy,S,t,dirv){
  var r=S*0.46;
  if(g.mode==='house') cy+=Math.sin(g.bob)*S*0.12;
  var fr=g.fright, flash=fr&&G.frightT<2&&Math.floor(t*6)%2===0, body=g.color;
  if(G.effects.freeze>0&&g.mode!=='eyes') body='#9be7ff';
  if(fr) body=flash?'#ffffff':'#2a3bff';
  if(g.mode!=='eyes'){
    ctx.save(); ctx.translate(cx,cy+Math.sin(t*5+g.id)*S*0.03); ctx.shadowColor=body; ctx.shadowBlur=S*0.6;
    var gg=ctx.createLinearGradient(0,-r,0,r); gg.addColorStop(0,body); gg.addColorStop(1,shade(body,-0.35)); ctx.fillStyle=gg;
    ctx.beginPath(); ctx.arc(0,-r*0.1,r,Math.PI,0);
    var wv=Math.sin(t*10)*0.1, bottom=r*0.95;
    ctx.lineTo(r,bottom); var n=4, wdt=2*r/n;
    for(var i=0;i<n;i++){ var xx=r-wdt*i; ctx.quadraticCurveTo(xx-wdt*0.25,bottom-r*(0.28+(i%2?wv:-wv)),xx-wdt*0.5,bottom); ctx.quadraticCurveTo(xx-wdt*0.75,bottom+r*(0.2+(i%2?-wv:wv)),xx-wdt,bottom); }
    ctx.closePath(); ctx.fill(); ctx.shadowBlur=0; ctx.restore();
  }
  var d=g.dir>=0?g.dir:3, dv=dirv||DIRS[d], ex=dv[0]*r*0.16, ey=dv[1]*r*0.12;
  if(fr&&g.mode!=='eyes'){
    ctx.fillStyle=flash?'#e63946':'#ffe1d6'; ctx.beginPath(); ctx.arc(cx-r*0.32,cy-r*0.22,r*0.13,0,TWO_PI); ctx.arc(cx+r*0.32,cy-r*0.22,r*0.13,0,TWO_PI); ctx.fill();
    ctx.strokeStyle=flash?'#e63946':'#ffe1d6'; ctx.lineWidth=S*0.06; ctx.beginPath(); ctx.moveTo(cx-r*0.6,cy+r*0.28);
    for(var z=0;z<6;z++) ctx.lineTo(cx-r*0.6+z*r*0.24+r*0.12,cy+r*(z%2?0.28:0.1)); ctx.stroke();
  } else {
    ctx.fillStyle='#fff'; ctx.beginPath(); ctx.ellipse(cx-r*0.36,cy-r*0.2,r*0.26,r*0.32,0,0,TWO_PI); ctx.ellipse(cx+r*0.36,cy-r*0.2,r*0.26,r*0.32,0,0,TWO_PI); ctx.fill();
    ctx.fillStyle='#14206b'; ctx.beginPath(); ctx.arc(cx-r*0.36+ex,cy-r*0.2+ey,r*0.14,0,TWO_PI); ctx.arc(cx+r*0.36+ex,cy-r*0.2+ey,r*0.14,0,TWO_PI); ctx.fill();
  }
}
function shade(hex,amt){
  var m=/^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex); if(!m) return hex;
  var f=function(v){ v=parseInt(v,16); v=amt<0?v*(1+amt):v+(255-v)*amt; return Math.max(0,Math.min(255,Math.round(v))); };
  return 'rgb('+f(m[1])+','+f(m[2])+','+f(m[3])+')';
}

/* ============ CIZIM: EFEKT / HAVA ============ */
function drawWeather(t){
  var wx=CFG.weather; if(wx==='Açık') return;
  ctx.save(); ctx.beginPath(); ctx.rect(VP.x,VP.y,VP.w,VP.h); ctx.clip();
  var mw=VP.w, mh=VP.h, X0=VP.x, Y0=VP.y;
  if(wx==='Yağmur'){
    ctx.strokeStyle='rgba(170,200,255,0.35)'; ctx.lineWidth=1;
    ctx.beginPath(); for(var i=0;i<rain.length;i++){ var r=rain[i], y=((r.y+t*r.v*0.9)%1), x=(r.x+y*0.12)%1;
      ctx.moveTo(X0+x*mw,Y0+y*mh); ctx.lineTo(X0+x*mw-mw*0.004,Y0+y*mh+mh*r.l); } ctx.stroke();
  } else if(wx==='Kar'){
    ctx.fillStyle='rgba(255,255,255,0.8)';
    for(var j=0;j<flakes.length;j++){ var f=flakes[j], yy=(f.y+t*f.v)%1, xx=(f.x+Math.sin(t*0.8+f.p)*0.02)%1;
      ctx.beginPath(); ctx.arc(X0+xx*mw,Y0+yy*mh,f.r,0,TWO_PI); ctx.fill(); }
  } else if(wx==='Sis'){
    for(var k=0;k<fogs.length;k++){ var fg=fogs[k], fx=((fg.x+t*fg.v)%1.3-0.15)*mw, fy=fg.y*mh, rad=fg.r*mw;
      var gg=ctx.createRadialGradient(X0+fx,Y0+fy,0,X0+fx,Y0+fy,rad); gg.addColorStop(0,'rgba(220,230,255,0.16)'); gg.addColorStop(1,'rgba(220,230,255,0)');
      ctx.fillStyle=gg; ctx.fillRect(X0,Y0,mw,mh); }
  } else if(wx==='Gece'){
    var pp=posOf(G.p), q=sp(pp[0],pp[1]), px=q[0], py=q[1], gn=ctx.createRadialGradient(px,py,S*2.5,px,py,S*10);
    gn.addColorStop(0,'rgba(0,0,12,0)'); gn.addColorStop(1,'rgba(0,0,12,0.9)'); ctx.fillStyle=gn; ctx.fillRect(X0,Y0,mw,mh);
  }
  ctx.restore();
}
function drawFx(dt,t){
  var i,p;
  for(i=G.rings.length-1;i>=0;i--){ p=G.rings[i]; p.t+=dt; if(p.t>p.life){G.rings.splice(i,1);continue;}
    var k=p.t/p.life; ctx.globalAlpha=1-k; ctx.strokeStyle=p.color; ctx.lineWidth=S*0.14*(1-k)+1; ctx.beginPath(); ctx.arc(p.x,p.y,p.max*k,0,TWO_PI); ctx.stroke(); }
  for(i=G.parts.length-1;i>=0;i--){ p=G.parts[i]; p.life-=dt; if(p.life<=0){G.parts.splice(i,1);continue;}
    p.x+=p.vx*dt; p.y+=p.vy*dt; p.vx*=0.97; p.vy*=0.97; ctx.globalAlpha=Math.max(0,p.life/p.max); ctx.fillStyle=p.color;
    ctx.fillRect(p.x-p.size/2,p.y-p.size/2,p.size,p.size); }
  ctx.globalAlpha=1;
  for(i=G.floats.length-1;i>=0;i--){ p=G.floats[i]; p.t+=dt; if(p.t>p.life){G.floats.splice(i,1);continue;}
    var q=p.t/p.life; ctx.globalAlpha=1-q*q; ctx.fillStyle=p.color; ctx.font=Math.round(S*0.5*p.size)+'px '+FONT_PX; ctx.textAlign='center'; ctx.textBaseline='middle';
    ctx.shadowColor=p.color; ctx.shadowBlur=S*0.4; ctx.fillText(p.txt,p.x,p.y-q*S*1.6); ctx.shadowBlur=0; }
  ctx.globalAlpha=1;
}

/* ============ CIZIM: HUD & EKRANLAR ============ */
function txt(s,x,y,size,color,align,glow){
  ctx.font=Math.round(size)+'px '+FONT_PX; ctx.textAlign=align||'left'; ctx.textBaseline='middle'; ctx.fillStyle=color;
  if(glow){ ctx.shadowColor=glow; ctx.shadowBlur=size*0.7; } ctx.fillText(s,x,y); ctx.shadowBlur=0;
}
function miniPac(cx,cy,r){ ctx.fillStyle='#ffd400'; ctx.beginPath(); ctx.arc(cx,cy,r,0.25*Math.PI,1.75*Math.PI); ctx.lineTo(cx,cy); ctx.closePath(); ctx.fill(); }
var TIPS=['🛡️ Kalkan hayaletin çarpmasını bir kez engeller','⚡ Büyük noktayı yiyince hayaletler korkar ve yenilebilir','🔗 Kesintisiz nokta toplayarak KOMBO çarpanını yükselt','🧲 Mıknatıs yakındaki noktaları otomatik toplar','🧠 Her hayaletin farklı bir kişiliği var: Blinky doğrudan kovalar','🍒 Meyveler kısa süre görünür, hemen topla','❄️ Dondurma hayaletleri kısa süre durdurur','⌨️ Yön tuşları / WASD · P duraklat · M müzik · F tam ekran','🎮 Oyun kolu: D-pad/analog hareket · A onay · Start duraklat','⭐ Her seviye sonunda bir güç seçersin: DAİMİ veya GEÇİCİ','🔥 1-4 tuşları geçici güçleri kullanır (Ateş, Dondur, Turbo, Bomba)'];
function drawHUD(t){
  var th=TH();
  ctx.fillStyle='rgba(0,0,0,0.28)'; ctx.fillRect(0,0,W,HUDH);
  var g=ctx.createLinearGradient(0,HUDH-2,W,HUDH-2); g.addColorStop(0,th.letters[0]); g.addColorStop(0.25,th.letters[1]); g.addColorStop(0.5,th.letters[2]); g.addColorStop(0.75,th.letters[3]); g.addColorStop(1,th.letters[4]);
  ctx.fillStyle=g; ctx.fillRect(0,HUDH-3,W,3);
  var fs=S*0.5, lx=OX+S*0.4;
  txt('SKOR',lx,S*0.75,fs*0.7,th.sub); G.hudScore+=(G.score-G.hudScore)*0.2; if(Math.abs(G.score-G.hudScore)<1)G.hudScore=G.score;
  txt(String(Math.round(G.hudScore)).padStart(7,'0'),lx,S*1.7,fs*1.15,th.text,'left',th.accent);
  var hs=Math.max(CFG.highScore||0,G.score); txt('REKOR',OX+C*S-S*0.4,S*0.75,fs*0.7,th.sub,'right');
  txt(String(hs).padStart(7,'0'),OX+C*S-S*0.4,S*1.7,fs*1.15,th.text,'right',th.accent);
  var tt='MERAL MAZE CHASE'; txt(tt,W/2,S*0.9,fs*1.05,th.accent,'center',th.accent);
  txt(CFG.playerName+'  ·  '+(CFG.algo||'')+'  ·  '+CFG.skin,W/2,S*1.75,fs*0.62,th.sub,'center');
  if(GP.connected){ ctx.fillStyle='#fff'; emoji('🎮',W/2+S*9.5,S*0.9,S*0.8); }
  // canlar
  for(var i=0;i<Math.max(0,G.lives-(G.state==='dying'?1:0)); i++) miniPac(lx+S*0.45+i*S*1.05,S*2.45,S*0.34);
  // seviye
  txt('SEVİYE '+G.level+'/'+CFG.levels,W/2,S*2.5,fs*0.7,th.text,'center');
  // kombo cubugu
  var mult=comboMult(), bx=OX+C*S-S*8.2, by=S*2.3;
  txt('x'+mult+(G.combo>0?'  '+G.combo:''),OX+C*S-S*0.4,S*2.5,fs*0.8,G.combo>0?'#ffd400':th.sub,'right',G.combo>0?'#ffd400':null);
  if(G.comboT>0){ ctx.fillStyle='rgba(255,212,0,0.85)'; ctx.fillRect(bx,by+S*0.45,S*5.2*Math.min(1,G.comboT/1.3),S*0.14); }
  // guc cubugu
  if(G.frightT>0){ var pw=G.frightT/(G.frightMax||7); ctx.fillStyle='rgba(125,249,255,0.25)'; ctx.fillRect(OX,HUDH-S*0.3,C*S,S*0.16);
    ctx.fillStyle='#7df9ff'; ctx.shadowColor='#7df9ff'; ctx.shadowBlur=S*0.4; ctx.fillRect(OX,HUDH-S*0.3,C*S*Math.min(1,pw),S*0.16); ctx.shadowBlur=0; }
}
function drawBottom(t){
  var th=TH(), y0=HUDH+R*S; ctx.fillStyle='rgba(0,0,0,0.28)'; ctx.fillRect(0,y0,W,BOTH);
  var E=G.effects, items=[], cy=y0+BOTH/2;
  if(E.shield) items.push(['🛡️','AKTİF']); if(E.speed>0) items.push(['⚡',E.speed.toFixed(0)+'s']);
  if(E.magnet>0) items.push(['🧲',E.magnet.toFixed(0)+'s']); if(E.freeze>0) items.push(['❄️',E.freeze.toFixed(0)+'s']); if(E.dbl>0) items.push(['💎',E.dbl.toFixed(0)+'s']);
  var x=OX+S*0.4; for(var i=0;i<items.length;i++){ ctx.fillStyle='#fff'; emoji(items[i][0],x+S*0.45,cy,S*0.9); txt(items[i][1],x+S*1.05,cy,S*0.38,th.text); x+=S*3.1; }
  if(!items.length){ G.tipT+=1/60; if(G.tipT>6){G.tipT=0;G.tipIdx=(G.tipIdx+1)%TIPS.length;} ctx.fillStyle=th.sub; ctx.font=Math.round(S*0.42)+'px '+EMOJI+','+FONT_PX; ctx.textAlign='left'; ctx.textBaseline='middle'; ctx.fillText((is3D()&&camMode()==='Takip'&&G.tipIdx%2===0)?'📷 Takip kamerası: ↑ ileri · ←/→ dön · ↓ geri · C kamera değiştir':TIPS[G.tipIdx],OX+S*0.4,cy); }
  var sk=[['fire','🔥','1'],['freeze','⏳','2'],['turbo','🚀','3'],['bomb','💣','4']], sx0=OX+C*S-S*6.2;
  for(var si=0;si<4;si++){ var n=G.stock[sk[si][0]]; if(n>0){ ctx.fillStyle='#fff'; emoji(sk[si][1],sx0-si*S*2.4,cy,S*0.85); txt('×'+n,sx0-si*S*2.4+S*0.55,cy-S*0.1,S*0.36,th.text,'left'); txt('['+sk[si][2]+']',sx0-si*S*2.4+S*0.55,cy+S*0.4,S*0.26,th.sub,'left'); } }
  var gx=OX+C*S-S*0.4; G.ghosts.forEach(function(g,i){ var gxx=gx-(3-i)*S*1.0-S*0.5; ctx.fillStyle=g.color; ctx.globalAlpha=(g.mode==='house')?0.35:1; ctx.beginPath(); ctx.arc(gxx,cy,S*0.28,Math.PI,0); ctx.lineTo(gxx+S*0.28,cy+S*0.3); ctx.lineTo(gxx-S*0.28,cy+S*0.3); ctx.closePath(); ctx.fill(); }); ctx.globalAlpha=1;
}
function panel(title,sub,lines,color){
  var th=TH(); ctx.fillStyle='rgba(4,4,22,0.72)'; ctx.fillRect(0,0,W,H);
  var pw=Math.min(W*0.82,S*26), ph=S*(5.2+lines.length*1.25), px=(W-pw)/2, py=HUDH+(R*S-ph)/2;
  var g=ctx.createLinearGradient(px,py,px+pw,py+ph); g.addColorStop(0,'rgba(40,30,110,0.95)'); g.addColorStop(1,'rgba(14,10,50,0.95)');
  ctx.shadowColor=color||th.accent; ctx.shadowBlur=S*1.2; ctx.fillStyle=g; rr(ctx,px,py,pw,ph,S*0.8); ctx.fill(); ctx.shadowBlur=0;
  ctx.strokeStyle=color||th.accent; ctx.lineWidth=3; rr(ctx,px,py,pw,ph,S*0.8); ctx.stroke();
  txt(title,W/2,py+S*1.5,S*1.05,color||th.accent,'center',color||th.accent);
  txt(sub,W/2,py+S*2.7,S*0.46,'#c9cdfc','center');
  for(var i=0;i<lines.length;i++) txt(lines[i],W/2,py+S*3.9+i*S*1.2,S*0.46,'#fff','center');
}
function drawOverlays(t){
  var th=TH(), s=G.state;
  if(G.banner&&s!=='menu'){ var b=G.banner, k=b.t/b.life, sc=k<0.12?(0.5+k/0.12*0.6):(k>0.8?(1-(k-0.8)/0.2*0.4):1.1);
    ctx.save(); ctx.globalAlpha=k>0.8?Math.max(0,1-(k-0.8)/0.2):1; ctx.translate(W/2,OY+R*S*0.58); ctx.scale(sc,sc);
    txt(b.txt,0,0,S*1.25,b.color,'center',b.color); ctx.restore(); ctx.globalAlpha=1; }
  if(s==='menu'){
    panel('MERAL MAZE CHASE','ROBOTİK KODLAMA VE YAZILIM KULÜBÜ',['⌨ Yön tuşları / WASD  ·  🎮 Oyun kolu','Hayalet algoritması: '+(CFG.algo||'A*')+'  ·  Seviye 1/'+CFG.levels,'Her seviye sonunda bir güç seçersin','▶  BAŞLA: Tıkla / ENTER / A tuşu'],th.accent);
  } else if(s==='perk'){ drawPerk(t);
  } else if(s==='paused'||G.paused){
    panel('DURAKLATILDI','Devam etmek için tıkla veya P tuşuna bas',['SKOR '+G.score,'SEVİYE '+G.level],'#7df9ff');
  } else if(s==='over'){
    panel('OYUN BİTTİ','Skorun kaydedildi',['SKOR  '+G.score,'Seviye '+G.level+'  ·  Nokta '+G.totalDots,'Yenilen hayalet '+G.ghostsEaten+'  ·  Maks kombo '+G.maxCombo,'','↻ Tekrar oynamak için tıkla / ENTER'],'#ff4d6d');
  } else if(s==='win'){
    panel('🏆 TEBRİKLER! 🏆','Tüm MERAL labirentlerini tamamladın!',['SKOR  '+G.score,'Süre '+Math.round(G.playTime)+' sn  ·  Maks kombo '+G.maxCombo,'','↻ Tekrar oynamak için tıkla / ENTER'],'#2dff9a');
    if(Math.random()<0.3) burst(OX+Math.random()*C*S,OY+Math.random()*R*S*0.5,['#ff2d95','#ffe14d','#2dff9a','#2db8ff'][(Math.random()*4)|0],6,S*4,1.2,S*0.14);
  }
  if(th.scan||CFG.scanlines){ ctx.fillStyle='rgba(0,0,0,0.13)'; for(var y=0;y<H;y+=3) ctx.fillRect(0,y,W,1); }
  var v=ctx.createRadialGradient(W/2,H/2,Math.min(W,H)*0.45,W/2,H/2,Math.max(W,H)*0.78); v.addColorStop(0,'rgba(0,0,0,0)'); v.addColorStop(1,'rgba(0,0,0,0.42)'); ctx.fillStyle=v; ctx.fillRect(0,0,W,H);
}
function render(dt){
  var t=(G.state==='menu')?performance.now()/1000:G.t;
  ctx.save();
  if(G.shake>0&&!CFG.reduceMotion){ ctx.translate((Math.random()-0.5)*G.shake*1.6,(Math.random()-0.5)*G.shake*1.6); G.shake=Math.max(0,G.shake-dt*14); }
  if(is3D()){ render3D(dt,t); }
  else {
    buildWalls();
    drawBackground(t);
    ctx.drawImage(wallCache,0,0,wallCache.width,wallCache.height,OX,OY,C*S,R*S);
    if(G.state==='clear'&&Math.floor(G.flash*6)%2===0){ ctx.globalAlpha=0.55; ctx.fillStyle='#fff'; ctx.fillRect(OX,OY,C*S,R*S); ctx.globalAlpha=1; ctx.drawImage(wallCache,0,0,wallCache.width,wallCache.height,OX,OY,C*S,R*S); }
    drawDots(t); drawItems(t);
    G.ghosts.forEach(function(g){ drawGhost(g,t); }); drawPlayer(t);
  }
  drawFx(dt,t); drawWeather(t); drawHUD(t); drawBottom(t); drawOverlays(t);
  ctx.restore();
}

/* ============ 3D ============ */
function is3D(){ return !!(CFG&&CFG.view==='3D'); }
function camMode(){ return LOCAL.cam||CFG.cam||'Eğik'; }
function toggleCam(){ if(!is3D()) return; LOCAL.cam=(camMode()==='Takip')?'Eğik':'Takip'; SFX.click(); }
function maxH(){ var m=1; if(HGT) for(var y=0;y<R;y++) for(var x=0;x<C;x++) if(HGT[y][x]>m) m=HGT[y][x]; return m; }
function hOf(x,y){ if(!isWall(x,y)) return 0; return HGT?(HGT[y][x]||1):1; }
function nbH(x,y){ if(x<0||y<0||x>=C||y>=R) return 99; return hOf(x,y); }
function wallColor(x,y){
  var g=GRP[y][x], P=PAL3, T=TH();
  if(P) return g>=0?P.walls[g%P.walls.length]:(g===-3?P.house:(g===-2?P.blocks:P.border));
  return g>=0?T.letters[g]:(g===-3?T.house:(g===-2?T.blocks:T.border));
}
var _sc={}; function sh(c,a){ var k=c+a; return _sc[k]||(_sc[k]=shade(c,a)); }
function sp(x,y){
  if(is3D()&&CAMV){ var q=proj(x+0.5,y+0.5,0.5); if(q) return [q[0],q[1]]; }
  return [OX+(x+0.5)*S,OY+(y+0.5)*S];
}
function proj(x,y,z){
  var c=CAMV; if(!c) return null;
  var vx=x-c.px, vy=y-c.py, vz=z-c.pz, dp=vx*c.fx+vy*c.fy+vz*c.fz; if(dp<0.15) return null;
  var k=c.F/dp; return [c.cx+(vx*c.rx+vy*c.ry+vz*c.rz)*k, c.cy-(vx*c.ux+vy*c.uy+vz*c.uz)*k, dp, k];
}
function quad(a,b,c,d,fill,stroke,lw){
  if(!a||!b||!c||!d) return;
  ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.lineTo(c[0],c[1]); ctx.lineTo(d[0],d[1]); ctx.closePath();
  if(fill){ ctx.fillStyle=fill; ctx.fill(); } if(stroke){ ctx.strokeStyle=stroke; ctx.lineWidth=lw||1; ctx.stroke(); }
}
function mkCam(px,py,pz,tx,ty,tz,F,offx,offy){
  var fx=tx-px, fy=ty-py, fz=tz-pz, fl=Math.sqrt(fx*fx+fy*fy+fz*fz); fx/=fl; fy/=fl; fz/=fl;
  var rx=-fy, ry=fx, rl=Math.sqrt(rx*rx+ry*ry); rx/=rl; ry/=rl;
  var ux=-fz*ry, uy=fz*rx, uz=fx*ry-fy*rx;
  CAMV={px:px,py:py,pz:pz,fx:fx,fy:fy,fz:fz,rx:rx,ry:ry,rz:0,ux:ux,uy:uy,uz:uz,F:F,cx:VP.x+VP.w/2+(offx||0),cy:VP.y+VP.h/2+(offy||0)};
}
function camExtents(hmax){
  var pts=[[0,0,0],[C,0,0],[0,R,0],[C,R,0],[0,0,hmax],[C,0,hmax],[0,R,hmax],[C,R,hmax]], e=[1e9,-1e9,1e9,-1e9];
  for(var i=0;i<pts.length;i++){ var q=proj(pts[i][0],pts[i][1],pts[i][2]); if(!q) return null; e[0]=Math.min(e[0],q[0]); e[1]=Math.max(e[1],q[0]); e[2]=Math.min(e[2],q[1]); e[3]=Math.max(e[3],q[1]); }
  return e;
}
function setupCamera(dt,t){
  var vw=VP.w, vh=VP.h, follow=(camMode()==='Takip'&&G.state!=='menu');
  var fovY=(follow?60:44)*Math.PI/180, F=(vh/2)/Math.tan(fovY/2);
  if(follow){
    var p=G.p, pos=posOf(p), dv=DIRS[p.dir>=0?p.dir:p.face];
    var want=Math.atan2(dv[0],-dv[1]), df=want-camYaw; while(df>Math.PI) df-=TWO_PI; while(df<-Math.PI) df+=TWO_PI;
    camYaw+=df*Math.min(1,dt*3.2);
    var hx=Math.sin(camYaw), hy=-Math.cos(camYaw), cxp=pos[0]+0.5, cyp=pos[1]+0.5;
    mkCam(cxp-hx*4.8,cyp-hy*4.8,4.3,cxp+hx*2.4,cyp+hy*2.4,0.1,F,0,0);
    return;
  }
  var phi=57*Math.PI/180, yaw=(G.state==='menu')?t*0.2:0, hmax=maxH(), d=Math.max(C*1.1*F/vw,(R*Math.sin(phi)+hmax*Math.cos(phi)+1.2)*F/(vh*0.93));
  if(G.state==='menu') d*=1.3;
  camYaw=yaw; var e=null;
  for(var it=0;it<7;it++){
    mkCam(C/2-Math.sin(yaw)*d*Math.cos(phi),R/2+Math.cos(yaw)*d*Math.cos(phi),d*Math.sin(phi),C/2,R/2,0,F,0,0);
    e=camExtents(hmax); if(!e) { d*=1.15; continue; }
    var f=Math.max((e[1]-e[0])/(vw*0.95),(e[3]-e[2])/(vh*0.93)); if(Math.abs(f-1)<0.015) break; d*=f;
  }
  if(e){ mkCam(C/2-Math.sin(yaw)*d*Math.cos(phi),R/2+Math.cos(yaw)*d*Math.cos(phi),d*Math.sin(phi),C/2,R/2,0,F,0,0); e=camExtents(hmax);
    if(e) mkCam(C/2-Math.sin(yaw)*d*Math.cos(phi),R/2+Math.cos(yaw)*d*Math.cos(phi),d*Math.sin(phi),C/2,R/2,0,F,(VP.x+vw/2)-(e[0]+e[1])/2,(VP.y+vh/2)-(e[2]+e[3])/2); }
}
function wface(xa,ya,xb,yb,z0,z1,seed){
  var cols=3, rows=Math.max(1,Math.floor((z1-z0)*2.4)), i,j;
  for(i=0;i<cols;i++) for(j=0;j<rows;j++){
    var u0=(i+0.22)/cols, u1=(i+0.78)/cols, v0=z0+(z1-z0)*(j+0.25)/rows, v1=z0+(z1-z0)*(j+0.72)/rows;
    var hs=(((seed+i*7+j*13)*2654435761)>>>0)%100, lit=hs>46;
    quad(proj(xa+(xb-xa)*u0,ya+(yb-ya)*u0,v0),proj(xa+(xb-xa)*u1,ya+(yb-ya)*u1,v0),proj(xa+(xb-xa)*u1,ya+(yb-ya)*u1,v1),proj(xa+(xb-xa)*u0,ya+(yb-ya)*u0,v1),
         lit?'rgba(255,226,140,0.85)':'rgba(255,255,255,0.05)');
  }
}
function drawBox(x,y,ppj){
  var h=hOf(x,y), col=wallColor(x,y), c=CAMV, x1=x+1, y1=y+1, pal=PAL3||{}, alpha=1, nh;
  if(ppj&&camMode()==='Takip'&&h>0.9){ var q=proj(x+0.5,y+0.5,h*0.5);
    if(q&&q[2]<ppj[2]-0.4&&Math.abs(q[0]-ppj[0])<ppj[3]*1.5&&q[1]>ppj[1]-ppj[3]*3.2&&q[1]<ppj[1]+ppj[3]*2) alpha=0.25; }
  ctx.globalAlpha=alpha; var edge=sh(col,0.15), lw=1.2;
  if(c.py>y1&&(nh=nbH(x,y1))<h-0.01){ quad(proj(x,y1,nh),proj(x1,y1,nh),proj(x1,y1,h),proj(x,y1,h),sh(col,-0.5),edge,lw); if(pal.windows&&h-nh>0.9) wface(x,y1,x1,y1,nh,h,x*31+y*17+1); }
  if(c.py<y&&(nh=nbH(x,y-1))<h-0.01){ quad(proj(x,y,nh),proj(x1,y,nh),proj(x1,y,h),proj(x,y,h),sh(col,-0.68),edge,lw); if(pal.windows&&h-nh>0.9) wface(x,y,x1,y,nh,h,x*31+y*17+2); }
  if(c.px>x1&&(nh=nbH(x1,y))<h-0.01){ quad(proj(x1,y,nh),proj(x1,y1,nh),proj(x1,y1,h),proj(x1,y,h),sh(col,-0.6),edge,lw); if(pal.windows&&h-nh>0.9) wface(x1,y,x1,y1,nh,h,x*31+y*17+3); }
  if(c.px<x&&(nh=nbH(x-1,y))<h-0.01){ quad(proj(x,y,nh),proj(x,y1,nh),proj(x,y1,h),proj(x,y,h),sh(col,-0.42),edge,lw); if(pal.windows&&h-nh>0.9) wface(x,y,x,y1,nh,h,x*31+y*17+4); }
  quad(proj(x,y,h),proj(x1,y,h),proj(x1,y1,h),proj(x,y1,h),sh(col,-0.12),col,1.8);
  ctx.globalAlpha=1;
}
function sprDir(wx,wy,dv,a){
  var b=proj(wx+dv[0]*0.5,wy+dv[1]*0.5,0.5); if(!b||!a) return [1,0,0];
  var vx=b[0]-a[0], vy=b[1]-a[1], l=Math.sqrt(vx*vx+vy*vy)||1; return [vx/l,vy/l,Math.atan2(vy,vx)];
}
function shadow3(wx,wy,sz){
  var b=proj(wx,wy,0); if(!b) return; ctx.fillStyle='rgba(0,0,0,0.35)'; ctx.beginPath();
  ctx.ellipse(b[0],b[1],0.4*b[3]*sz,0.4*b[3]*sz*Math.max(0.28,Math.abs(CAMV.fz)),0,0,TWO_PI); ctx.fill();
}
function render3D(dt,t){
  var pal=PAL3||{}, T=TH(); setupCamera(dt,t);
  var follow=(camMode()==='Takip'&&G.state!=='menu');
  var sg=ctx.createLinearGradient(0,VP.y,0,VP.y+VP.h); sg.addColorStop(0,pal.skyTop||T.bg2); sg.addColorStop(1,pal.skyBottom||T.bg1);
  ctx.fillStyle=sg; ctx.fillRect(0,0,W,H);
  if(pal.stars!==false&&!CFG.reduceMotion){ ctx.fillStyle='#fff'; for(var si=0;si<stars.length;si++){ var s0=stars[si]; ctx.globalAlpha=0.2+0.4*Math.abs(Math.sin(t*s0.s+s0.p)); ctx.fillRect(s0.x*W,VP.y+s0.y*VP.h*0.5,s0.r,s0.r); } ctx.globalAlpha=1; }
  ctx.save(); ctx.beginPath(); ctx.rect(VP.x,VP.y,VP.w,VP.h); ctx.clip();
  if(follow){ ctx.fillStyle=pal.ground||T.bg1; ctx.fillRect(VP.x,VP.y,VP.w,VP.h); }
  else quad(proj(-5,-5,0),proj(C+5,-5,0),proj(C+5,R+5,0),proj(-5,R+5,0),pal.ground||'#05050f');
  var fl=pal.floor||'#0b0b26', fa=pal.floorAlt||'#0d0d2a', x,y;
  for(y=0;y<R;y++) for(x=0;x<C;x++){ if(M[y][x]==='#') continue; quad(proj(x,y,0),proj(x+1,y,0),proj(x+1,y+1,0),proj(x,y+1,0),(M[y][x]==='H')?'#160f3a':(((x+y)&1)?fl:fa)); }
  var cp=CAMV, list=[];
  for(y=0;y<R;y++) for(x=0;x<C;x++){ var dx=x+0.5-cp.px, dy=y+0.5-cp.py; list.push([dx*dx+dy*dy,x,y]); }
  list.sort(function(a,b){ return b[0]-a[0]; });
  var bk={}; function put(ix,iy,o){ var k=iy*C+ix; (bk[k]||(bk[k]=[])).push(o); }
  var pp=posOf(G.p); put(Math.round(pp[0]),Math.round(pp[1]),{k:'p'});
  G.ghosts.forEach(function(g){ var q=posOf(g); put(Math.round(q[0]),Math.round(q[1]),{k:'g',g:g}); });
  if(G.item) put(G.item.x,G.item.y,{k:'i'}); if(G.fruit) put(G.fruit.x,G.fruit.y,{k:'f'});
  var ppj=proj(pp[0]+0.5,pp[1]+0.5,0.5), pulse=0.75+0.25*Math.sin(t*7);
  for(var li=0;li<list.length;li++){
    x=list[li][1]; y=list[li][2];
    if(M[y][x]==='#'){ drawBox(x,y,ppj); }
    else {
      var v=G.dots[y][x];
      if(v){ var a=proj(x+0.5,y+0.5,v===1?0.14:0.3);
        if(a){ if(v===1){ var rr1=0.085*a[3]; ctx.fillStyle=T.dot; ctx.globalAlpha=0.28; ctx.beginPath(); ctx.arc(a[0],a[1],rr1*2.2,0,TWO_PI); ctx.fill(); ctx.globalAlpha=1; ctx.beginPath(); ctx.arc(a[0],a[1],rr1,0,TWO_PI); ctx.fill(); }
          else { var rp=0.26*a[3]*pulse+1, gg=ctx.createRadialGradient(a[0]-rp*0.3,a[1]-rp*0.3,rp*0.1,a[0],a[1],rp); gg.addColorStop(0,'#fff'); gg.addColorStop(1,T.pellet);
            ctx.globalAlpha=0.3; ctx.fillStyle=T.pellet; ctx.beginPath(); ctx.arc(a[0],a[1],rp*2,0,TWO_PI); ctx.fill(); ctx.globalAlpha=1; ctx.fillStyle=gg; ctx.beginPath(); ctx.arc(a[0],a[1],rp,0,TWO_PI); ctx.fill(); } } }
    }
    var arr=bk[y*C+x]; if(!arr) continue;
    for(var bi=0;bi<arr.length;bi++){
      var o=arr[bi];
      if(o.k==='p'){ var wx=pp[0]+0.5, wy=pp[1]+0.5, a2=proj(wx,wy,0.5); if(!a2) continue; shadow3(wx,wy,0.9);
        var d2=sprDir(wx,wy,DIRS[G.p.face],a2); drawPlayerAt(a2[0],a2[1],a2[3],t,d2[2],[d2[0],d2[1]]); }
      else if(o.k==='g'){ var g=o.g, q2=posOf(g), gx=q2[0]+0.5, gy=q2[1]+0.5, a3=proj(gx,gy,0.5+0.05*Math.sin(t*5+g.id)); if(!a3) continue;
        if(g.mode!=='eyes') shadow3(gx,gy,0.9); var d3=sprDir(gx,gy,DIRS[g.dir>=0?g.dir:3],a3); drawGhostAt(g,a3[0],a3[1],a3[3],t,[d3[0],d3[1]]); }
      else if(o.k==='i'){ var it=G.item, a4=proj(it.x+0.5,it.y+0.5,0.55+0.08*Math.sin(t*4)); if(a4&&(it.t>3||Math.floor(t*8)%2===0)){
          var g4=ctx.createRadialGradient(a4[0],a4[1],a4[3]*0.1,a4[0],a4[1],a4[3]*0.9); g4.addColorStop(0,it.def.c+'cc'); g4.addColorStop(1,it.def.c+'00'); ctx.fillStyle=g4; ctx.beginPath(); ctx.arc(a4[0],a4[1],a4[3]*0.9,0,TWO_PI); ctx.fill();
          ctx.fillStyle='#fff'; emoji(it.def.e,a4[0],a4[1],a4[3]*0.85); } }
      else if(o.k==='f'){ var fr=G.fruit, a5=proj(fr.x+0.5,fr.y+0.5,0.55+0.1*Math.sin(t*5)); if(a5&&(fr.t>3||Math.floor(t*8)%2===0)){ ctx.fillStyle='#fff'; emoji(fr.emoji,a5[0],a5[1],a5[3]*0.95); } }
    }
  }
  if(G.state==='clear'&&Math.floor(G.flash*6)%2===0){ ctx.globalAlpha=0.3; ctx.fillStyle='#fff'; ctx.fillRect(VP.x,VP.y,VP.w,VP.h); ctx.globalAlpha=1; }
  ctx.restore();
}

/* ============ V4: ALGORITMALAR, KARAKTERLER, GUCLER, OYUN KOLU ============ */
function Heap(){ this.a=[]; }
Heap.prototype.size=function(){ return this.a.length; };
Heap.prototype.push=function(k,v){ var a=this.a; a.push([k,v]); var i=a.length-1; while(i>0){ var p=(i-1)>>1; if(a[p][0]<=a[i][0]) break; var t=a[p]; a[p]=a[i]; a[i]=t; i=p; } };
Heap.prototype.pop=function(){ var a=this.a, top=a[0], last=a.pop(); if(a.length){ a[0]=last; var i=0,n=a.length; for(;;){ var l=2*i+1,r=l+1,m=i; if(l<n&&a[l][0]<a[m][0]) m=l; if(r<n&&a[r][0]<a[m][0]) m=r; if(m===i) break; var t=a[m]; a[m]=a[i]; a[i]=t; i=m; } } return top; };
var T4=[0,0,0,0];
function nbrs(i){ var x=i%C, y=(i/C)|0, n=0; for(var d=0;d<4;d++){ var nx=x+DIRS[d][0], ny=y+DIRS[d][1]; if(canGhostActive(nx,ny)) T4[n++]=ny*C+nx; } return n; }
/* Yol bulma: s -> t, blk = geri donmeyi engelleyen hucre. Dondurur {len, exp} (exp = genisletilen dugum sayisi) */
function searchPath(algo,s,t,blk){
  if(s===t) return {len:0,exp:0};
  var i,u,v,k,exp=0;
  if(algo==='BFS'){
    var seen=new Int16Array(N).fill(-1), q=[s], h=0; seen[s]=0;
    while(h<q.length){ u=q[h++]; exp++; if(u===t) return {len:seen[u],exp:exp};
      k=nbrs(u); for(i=0;i<k;i++){ v=T4[i]; if(v===blk||seen[v]>=0) continue; seen[v]=seen[u]+1; q.push(v); } }
    return {len:999,exp:exp};
  }
  if(algo==='A*'||algo==='Greedy Best-First'){
    var g=new Int16Array(N).fill(-1), closed=new Uint8Array(N), hp=new Heap(), greedy=(algo!=='A*'), tx=t%C, ty=(t/C)|0;
    var hh=function(j){ return Math.abs(j%C-tx)+Math.abs(((j/C)|0)-ty); };
    g[s]=0; hp.push(hh(s),s);
    while(hp.size()){ u=hp.pop()[1]; if(closed[u]) continue; closed[u]=1; exp++; if(u===t) return {len:g[u],exp:exp};
      k=nbrs(u); for(i=0;i<k;i++){ v=T4[i]; if(v===blk||closed[v]) continue; var ng=g[u]+1;
        if(greedy){ if(g[v]>=0) continue; g[v]=ng; hp.push(hh(v),v); }
        else if(g[v]<0||ng<g[v]){ g[v]=ng; hp.push(ng+hh(v)+hh(v)*1e-3,v); } } }
    return {len:999,exp:exp};
  }
  /* Dijkstra: donus cezali (dogrusal yollari tercih eder) */
  var dist2=new Float32Array(N*5).fill(1e9), hp2=new Heap(); dist2[s*5+4]=0; hp2.push(0,s*5+4);
  while(hp2.size()){ var tp=hp2.pop(), st=tp[1], c=tp[0]; if(c>dist2[st]+1e-6) continue; u=(st/5)|0; var pd=st%5; exp++;
    if(u===t) return {len:c,exp:exp};
    var ux=u%C, uy=(u/C)|0;
    for(var d=0;d<4;d++){ var nx=ux+DIRS[d][0], ny=uy+DIRS[d][1]; if(!canGhostActive(nx,ny)) continue; v=ny*C+nx; if(v===blk) continue;
      var nc=c+1+((pd!==4&&pd!==d)?0.35:0), ns=v*5+d; if(nc<dist2[ns]){ dist2[ns]=nc; hp2.push(nc,ns); } } }
  return {len:999,exp:exp};
}
function algoFor(g){ var a=CFG.algo||'A*'; if(a==='Karma (takım)') return ['A*','BFS','Dijkstra','Greedy Best-First'][g.id]; return a; }
function algoChoose(g,opts,nf,algo){
  var s=g.ty*C+g.tx, t=nf[1]*C+nf[0], best=opts[0], bv=1e9;
  for(var i=0;i<opts.length;i++){ var d=opts[i], ni=(g.ty+DIRS[d][1])*C+(g.tx+DIRS[d][0]), r=(ni===t)?{len:0,exp:1}:searchPath(algo,ni,t,s);
    G.nodes+=r.exp; var v=r.len+1; if(v<bv-1e-9){ bv=v; best=d; } }
  G.decisions++;
  if(bv>=900) return chooseBy(g,opts,function(x,y){ return dist(x,y,nf[0],nf[1]); });
  return best;
}
function levelParams(){
  var L=G.level, r=CFG.ramp||'Normal', prog=Math.min(1,(L-1)/9);
  var sk=(r==='Kolay')?0.95:(r==='Zor'?1.06:1), ek=(r==='Kolay')?1.35:(r==='Zor'?0.5:1);
  return {ghosts:L<=1?1:(L<=3?2:(L<=5?3:4)), speed:Math.min(1.12,(0.56+0.52*prog)*sk), err:Math.max(0,(0.55-0.07*(L-1))*ek), fright:Math.max(3,9-0.65*(L-1))};
}
function baseSpeed(){ return 7.4*CFG.gameSpeed; }

/* ---- KARAKTERLER (8) ve yetenekleri ---- */
var SKINS={'Klasik':{},'Robot':{magnetMul:1.5},'Fare':{speed:1.08},'Kedi':{startShield:true},'Uzaylı':{powerMul:1.3},'Astronot':{invAfter:3.2},'Panda':{comboWin:0.6},'Ateş Topu':{ghostPts:1.5}};
function PK(){ return SKINS[CFG.skin]||SKINS['Klasik']; }
function flameAura(cx,cy,S,r,t){
  var gg=ctx.createRadialGradient(cx,cy,r*0.5,cx,cy,r*1.9); gg.addColorStop(0,'rgba(255,170,40,0.55)'); gg.addColorStop(1,'rgba(255,80,0,0)');
  ctx.fillStyle=gg; ctx.beginPath(); ctx.arc(cx,cy,r*1.9,0,TWO_PI); ctx.fill();
  ctx.fillStyle='rgba(255,140,30,0.8)';
  for(var i=0;i<7;i++){ var a=t*4+i*TWO_PI/7, l=r*(0.35+0.25*Math.sin(t*14+i*2)), bx=cx+Math.cos(a)*r*1.05, by=cy+Math.sin(a)*r*1.05;
    ctx.beginPath(); ctx.moveTo(bx+Math.cos(a+1.57)*r*0.18,by+Math.sin(a+1.57)*r*0.18); ctx.lineTo(bx+Math.cos(a)*(l+r*0.4),by+Math.sin(a)*(l+r*0.4)); ctx.lineTo(bx+Math.cos(a-1.57)*r*0.18,by+Math.sin(a-1.57)*r*0.18); ctx.closePath(); ctx.fill(); }
}
function eyesAt(r,dv,sep,y,rad,iris,pupil){
  var ex=dv[0]*r*0.16, ey=dv[1]*r*0.1;
  ctx.fillStyle='#fff'; ctx.beginPath(); ctx.ellipse(-sep*r+ex*0.4,y*r+ey*0.4,rad*r,rad*r*1.15,0,0,TWO_PI); ctx.ellipse(sep*r+ex*0.4,y*r+ey*0.4,rad*r,rad*r*1.15,0,0,TWO_PI); ctx.fill();
  ctx.fillStyle=iris; ctx.beginPath(); ctx.arc(-sep*r+ex,y*r+ey,rad*r*0.65,0,TWO_PI); ctx.arc(sep*r+ex,y*r+ey,rad*r*0.65,0,TWO_PI); ctx.fill();
  ctx.fillStyle=pupil; ctx.beginPath(); ctx.arc(-sep*r+ex*1.2,y*r+ey*1.2,rad*r*0.32,0,TWO_PI); ctx.arc(sep*r+ex*1.2,y*r+ey*1.2,rad*r*0.32,0,TWO_PI); ctx.fill();
}
function mouthAt(r,dv,mouth,y){ var o=Math.min(1,mouth*3); ctx.fillStyle='#3a1a1a'; ctx.beginPath(); ctx.ellipse(dv[0]*r*0.3,y*r+dv[1]*r*0.2,r*0.2,r*(0.04+0.22*o),0,0,TWO_PI); ctx.fill(); }
var SK2={
 'Kedi':function(cx,cy,S,r,rot,dv,mouth,t,p){
   ctx.save(); ctx.translate(cx,cy); ctx.shadowColor='#ffb35c'; ctx.shadowBlur=S*0.4;
   var gr=ctx.createRadialGradient(-r*0.3,-r*0.3,r*0.1,0,0,r); gr.addColorStop(0,'#ffd9a0'); gr.addColorStop(1,'#f08c2c'); ctx.fillStyle=gr;
   ctx.beginPath(); ctx.moveTo(-r*0.98,-r*0.15); ctx.lineTo(-r*0.72,-r*1.3); ctx.lineTo(-r*0.05,-r*0.85); ctx.closePath(); ctx.fill();
   ctx.beginPath(); ctx.moveTo(r*0.98,-r*0.15); ctx.lineTo(r*0.72,-r*1.3); ctx.lineTo(r*0.05,-r*0.85); ctx.closePath(); ctx.fill();
   ctx.beginPath(); ctx.arc(0,0,r,0,TWO_PI); ctx.fill(); ctx.shadowBlur=0;
   ctx.fillStyle='#ff9bb0'; ctx.beginPath(); ctx.moveTo(-r*0.8,-r*0.4); ctx.lineTo(-r*0.68,-r*1.0); ctx.lineTo(-r*0.3,-r*0.75); ctx.closePath(); ctx.fill();
   ctx.beginPath(); ctx.moveTo(r*0.8,-r*0.4); ctx.lineTo(r*0.68,-r*1.0); ctx.lineTo(r*0.3,-r*0.75); ctx.closePath(); ctx.fill();
   ctx.strokeStyle='rgba(120,50,0,0.6)'; ctx.lineWidth=S*0.06; ctx.beginPath(); ctx.moveTo(0,-r*0.95); ctx.lineTo(0,-r*0.55); ctx.moveTo(-r*0.3,-r*0.9); ctx.lineTo(-r*0.22,-r*0.58); ctx.moveTo(r*0.3,-r*0.9); ctx.lineTo(r*0.22,-r*0.58); ctx.stroke();
   eyesAt(r,dv,0.38,-0.12,0.2,'#5be37a','#111');
   var nx=dv[0]*r*0.3, ny=r*0.18+dv[1]*r*0.2; ctx.fillStyle='#ff6f91'; ctx.beginPath(); ctx.moveTo(nx-r*0.1,ny); ctx.lineTo(nx+r*0.1,ny); ctx.lineTo(nx,ny+r*0.12); ctx.closePath(); ctx.fill();
   ctx.strokeStyle='rgba(255,255,255,0.8)'; ctx.lineWidth=S*0.025; ctx.beginPath(); for(var w=-1;w<=1;w+=2){ ctx.moveTo(nx+w*r*0.15,ny); ctx.lineTo(nx+w*r*0.9,ny-r*0.1); ctx.moveTo(nx+w*r*0.15,ny+r*0.05); ctx.lineTo(nx+w*r*0.9,ny+r*0.18); } ctx.stroke();
   mouthAt(r,dv,mouth,0.5); ctx.restore(); },
 'Uzaylı':function(cx,cy,S,r,rot,dv,mouth,t,p){
   ctx.save(); ctx.translate(cx,cy); ctx.shadowColor='#7dff7d'; ctx.shadowBlur=S*0.5;
   ctx.strokeStyle='#4fbf4f'; ctx.lineWidth=S*0.06; ctx.beginPath(); ctx.moveTo(-r*0.4,-r*0.8); ctx.lineTo(-r*0.7,-r*1.35); ctx.moveTo(r*0.4,-r*0.8); ctx.lineTo(r*0.7,-r*1.35); ctx.stroke();
   ctx.fillStyle=(Math.floor(t*4)%2)?'#ff4d6d':'#ffe14d'; ctx.beginPath(); ctx.arc(-r*0.7,-r*1.38,r*0.14,0,TWO_PI); ctx.arc(r*0.7,-r*1.38,r*0.14,0,TWO_PI); ctx.fill();
   var gr=ctx.createRadialGradient(-r*0.3,-r*0.4,r*0.1,0,0,r*1.1); gr.addColorStop(0,'#c8ffb0'); gr.addColorStop(1,'#3fbf5a'); ctx.fillStyle=gr;
   ctx.beginPath(); ctx.ellipse(0,0,r*0.95,r*1.02,0,0,TWO_PI); ctx.fill(); ctx.shadowBlur=0;
   var ex=dv[0]*r*0.14, ey=dv[1]*r*0.1; ctx.fillStyle='#08210f';
   ctx.save(); ctx.translate(-r*0.4+ex,-r*0.1+ey); ctx.rotate(-0.35); ctx.beginPath(); ctx.ellipse(0,0,r*0.3,r*0.42,0,0,TWO_PI); ctx.fill(); ctx.restore();
   ctx.save(); ctx.translate(r*0.4+ex,-r*0.1+ey); ctx.rotate(0.35); ctx.beginPath(); ctx.ellipse(0,0,r*0.3,r*0.42,0,0,TWO_PI); ctx.fill(); ctx.restore();
   ctx.fillStyle='rgba(255,255,255,0.85)'; ctx.beginPath(); ctx.arc(-r*0.5+ex,-r*0.25+ey,r*0.08,0,TWO_PI); ctx.arc(r*0.3+ex,-r*0.25+ey,r*0.08,0,TWO_PI); ctx.fill();
   mouthAt(r,dv,mouth,0.55); ctx.restore(); },
 'Astronot':function(cx,cy,S,r,rot,dv,mouth,t,p){
   ctx.save(); ctx.translate(cx,cy); ctx.shadowColor='#bfe3ff'; ctx.shadowBlur=S*0.45;
   var gr=ctx.createRadialGradient(-r*0.3,-r*0.3,r*0.1,0,0,r); gr.addColorStop(0,'#ffffff'); gr.addColorStop(1,'#b9c6dd'); ctx.fillStyle=gr; ctx.beginPath(); ctx.arc(0,0,r,0,TWO_PI); ctx.fill(); ctx.shadowBlur=0;
   ctx.strokeStyle='#ff8a2b'; ctx.lineWidth=S*0.07; ctx.beginPath(); ctx.arc(0,0,r*0.97,Math.PI*0.15,Math.PI*0.85); ctx.stroke();
   var ox=dv[0]*r*0.14, oy=dv[1]*r*0.1, vg=ctx.createLinearGradient(0,-r*0.6,0,r*0.5); vg.addColorStop(0,'#1d3a6b'); vg.addColorStop(1,'#0b1530');
   ctx.fillStyle=vg; ctx.beginPath(); ctx.ellipse(ox,oy-r*0.05,r*0.72,r*0.55,0,0,TWO_PI); ctx.fill();
   ctx.fillStyle='rgba(255,255,255,0.55)'; ctx.beginPath(); ctx.ellipse(ox-r*0.28,oy-r*0.3,r*0.2,r*0.1,-0.5,0,TWO_PI); ctx.fill();
   ctx.fillStyle=(Math.floor(t*3)%2)?'#ff4d6d':'#7df9ff'; ctx.beginPath(); ctx.arc(r*0.62,-r*0.62,r*0.1,0,TWO_PI); ctx.fill(); ctx.restore(); },
 'Panda':function(cx,cy,S,r,rot,dv,mouth,t,p){
   ctx.save(); ctx.translate(cx,cy); ctx.fillStyle='#1b1b1f'; ctx.beginPath(); ctx.arc(-r*0.78,-r*0.78,r*0.38,0,TWO_PI); ctx.arc(r*0.78,-r*0.78,r*0.38,0,TWO_PI); ctx.fill();
   var gr=ctx.createRadialGradient(-r*0.3,-r*0.3,r*0.1,0,0,r); gr.addColorStop(0,'#ffffff'); gr.addColorStop(1,'#d9dce3'); ctx.fillStyle=gr; ctx.beginPath(); ctx.arc(0,0,r,0,TWO_PI); ctx.fill();
   var ex=dv[0]*r*0.16, ey=dv[1]*r*0.1; ctx.fillStyle='#1b1b1f';
   ctx.save(); ctx.translate(-r*0.4+ex*0.5,-r*0.1+ey*0.5); ctx.rotate(0.45); ctx.beginPath(); ctx.ellipse(0,0,r*0.24,r*0.34,0,0,TWO_PI); ctx.fill(); ctx.restore();
   ctx.save(); ctx.translate(r*0.4+ex*0.5,-r*0.1+ey*0.5); ctx.rotate(-0.45); ctx.beginPath(); ctx.ellipse(0,0,r*0.24,r*0.34,0,0,TWO_PI); ctx.fill(); ctx.restore();
   ctx.fillStyle='#fff'; ctx.beginPath(); ctx.arc(-r*0.4+ex,-r*0.12+ey,r*0.09,0,TWO_PI); ctx.arc(r*0.4+ex,-r*0.12+ey,r*0.09,0,TWO_PI); ctx.fill();
   ctx.fillStyle='#1b1b1f'; ctx.beginPath(); ctx.ellipse(ex*1.6,r*0.22+ey*1.6,r*0.15,r*0.1,0,0,TWO_PI); ctx.fill();
   mouthAt(r,dv,mouth,0.5); ctx.restore(); },
 'Ateş Topu':function(cx,cy,S,r,rot,dv,mouth,t,p){
   ctx.save(); ctx.translate(cx,cy); var bx=-dv[0], by=-dv[1], ang=Math.atan2(by,bx);
   for(var i=0;i<6;i++){ var a=ang+(i-2.5)*0.28, l=r*(1.2+0.5*Math.sin(t*16+i*1.7)); ctx.fillStyle=i%2?'rgba(255,90,0,0.8)':'rgba(255,190,40,0.85)';
     ctx.beginPath(); ctx.moveTo(Math.cos(a+1.57)*r*0.5,Math.sin(a+1.57)*r*0.5); ctx.lineTo(Math.cos(a)*(r+l),Math.sin(a)*(r+l)); ctx.lineTo(Math.cos(a-1.57)*r*0.5,Math.sin(a-1.57)*r*0.5); ctx.closePath(); ctx.fill(); }
   ctx.shadowColor='#ff6a00'; ctx.shadowBlur=S*0.8; var gr=ctx.createRadialGradient(-r*0.2,-r*0.2,r*0.1,0,0,r); gr.addColorStop(0,'#fff6a8'); gr.addColorStop(0.5,'#ffb020'); gr.addColorStop(1,'#e8400c'); ctx.fillStyle=gr;
   ctx.beginPath(); ctx.arc(0,0,r,0,TWO_PI); ctx.fill(); ctx.shadowBlur=0;
   eyesAt(r,dv,0.36,-0.1,0.2,'#7a1d00','#000'); mouthAt(r,dv,mouth,0.5); ctx.restore(); }
};

/* ---- GUCLER (seviye sonu secimi) ---- */
var PERKS=[
 {id:'life',perm:true,e:'❤️',n:'EKSTRA CAN',d:'+1 can ekler.'},
 {id:'speed',perm:true,e:'🏃',n:'ÇEVİKLİK',d:'Hareket hızın +%6.',key:'speed',max:3},
 {id:'magnet',perm:true,e:'🧲',n:'MIKNATIS+',d:'Yakındaki noktaları kendiliğinden çeker.',key:'magnet',max:2},
 {id:'shield',perm:true,e:'🛡️',n:'SEVİYE KALKANI',d:'Her seviyeye kalkanla başla.',key:'shield',max:1},
 {id:'power',perm:true,e:'⚡',n:'UZUN GÜÇ',d:'Güç topu süresi +%25.',key:'power',max:3},
 {id:'score',perm:true,e:'💎',n:'ALTIN PUAN',d:'Tüm puanlar +%10.',key:'score',max:5},
 {id:'combo',perm:true,e:'🔗',n:'KOMBO USTASI',d:'Kombo süresi +0.4 sn.',key:'combo',max:2},
 {id:'slow',perm:true,e:'🐌',n:'YAVAŞ HAYALET',d:'Hayaletler %5 daha yavaş.',key:'slow',max:3},
 {id:'fire',perm:false,e:'🔥',n:'ATEŞ MODU',d:'12 sn hayaletleri yersin. 2 kullanım.',stock:'fire'},
 {id:'freeze',perm:false,e:'⏳',n:'ZAMAN DONDUR',d:'6 sn hayaletler donar. 2 kullanım.',stock:'freeze'},
 {id:'turbo',perm:false,e:'🚀',n:'TURBO',d:'10 sn %50 daha hızlı. 2 kullanım.',stock:'turbo'},
 {id:'bomb',perm:false,e:'💣',n:'HAYALET BOMBASI',d:'Tüm hayaletleri eve yollar. 2 kullanım.',stock:'bomb'}
];
function shuffle(a){ for(var i=a.length-1;i>0;i--){ var j=(Math.random()*(i+1))|0, t=a[i]; a[i]=a[j]; a[j]=t; } return a; }
function makeCards(){
  var mode=CFG.perkMode||'Karışık';
  var pool=PERKS.filter(function(p){
    if(mode==='Daimi'&&!p.perm) return false; if(mode==='Geçici'&&p.perm) return false;
    if(p.perm&&p.key&&G.up[p.key]>=p.max) return false; if(p.id==='life'&&G.lives>=9) return false;
    if(!p.perm&&G.stock[p.stock]>=5) return false; return true; });
  shuffle(pool); var picks=[];
  if(mode==='Karışık'){ var pp=pool.filter(function(p){return p.perm;}), tt=pool.filter(function(p){return !p.perm;});
    if(pp.length) picks.push(pp[0]); if(tt.length) picks.push(tt[0]); }
  for(var i=0;i<pool.length&&picks.length<3;i++) if(picks.indexOf(pool[i])<0) picks.push(pool[i]);
  return shuffle(picks).map(function(p){
    var info=p.perm?(p.key?('Seviye '+G.up[p.key]+' → '+(G.up[p.key]+1)+' / '+p.max):'Anında'):('Envanter: '+G.stock[p.stock]+' → '+Math.min(5,G.stock[p.stock]+2));
    return {p:p,perm:p.perm,e:p.e,n:p.n,d:p.d,info:info}; });
}
function nextLevel(){ G.level++; initLevel(false); G.state='ready'; G.stateT=0; banner('SEVİYE '+G.level,TH().accent,2.2); SFX.start(); }
function pickCard(i){
  if(G.state!=='perk'||!G.cards[i]) return; var p=G.cards[i].p;
  if(p.perm){ if(p.key) G.up[p.key]++; if(p.id==='life') G.lives=Math.min(9,G.lives+1); SFX.life(); }
  else { G.stock[p.stock]=Math.min(5,G.stock[p.stock]+2); SFX.item(); }
  G.picked=(G.picked||[]); G.picked.push(p.id); nextLevel();
  banner(p.e+' '+p.n+(p.perm?' (DAİMİ)':' (GEÇİCİ)'),p.perm?'#2dff9a':'#ff9f1c',2.2);
}
function useStock(k){
  if(!G||G.state!=='play'||G.hit>0||!(G.stock[k]>0)) return;
  var E=G.effects; G.stock[k]--;
  if(k==='fire'){ E.fire=12; G.frightMax=12*(PK().powerMul||1); G.frightT=G.frightMax; G.ghostCombo=0; G.ghosts.forEach(function(g){ if(g.mode==='active'||g.mode==='leaving'){ g.fright=true; g.reverse=true; } }); banner('🔥 ATEŞ MODU!','#ff9f1c',1.4); }
  else if(k==='freeze'){ E.freeze=6; banner('⏳ ZAMAN DURDU!','#9be7ff',1.4); }
  else if(k==='turbo'){ E.turbo=10; banner('🚀 TURBO!','#ffd400',1.4); }
  else if(k==='bomb'){ var n=0; G.ghosts.forEach(function(g){ if(g.mode==='active'||g.mode==='leaving'){ var q=posOf(g), s=sp(q[0],q[1]); g.mode='eyes'; g.fright=false; n++; G.ghostsEaten++; addScore(200); burst(s[0],s[1],g.color,22,S*7,0.7,S*0.14); ring(s[0],s[1],g.color,S*4); } }); G.shake=5; banner('💣 BOMBA! '+n+' hayalet eve gitti','#ff6b6b',1.6); }
  SFX.power(); rumble(180,0.5,0.3);
}
function useAnyStock(){ var o=['fire','freeze','turbo','bomb']; for(var i=0;i<o.length;i++) if(G.stock[o[i]]>0){ useStock(o[i]); return; } }
function wrapText(s,n){ var w=s.split(' '), out=[], cur=''; w.forEach(function(x){ if((cur+' '+x).trim().length>n){ out.push(cur.trim()); cur=x; } else cur=(cur+' '+x).trim(); }); if(cur) out.push(cur); return out; }
function drawPerk(t){
  var th=TH(); ctx.fillStyle='rgba(4,4,22,0.8)'; ctx.fillRect(0,0,W,H);
  txt('SEVİYE '+G.level+' TAMAMLANDI!',W/2,HUDH+S*1.1,S*0.95,'#7df9ff','center','#7df9ff');
  txt('BİR GÜÇ SEÇ  ·  DAİMİ = kalıcı  ·  GEÇİCİ = süreli kullanım hakkı',W/2,HUDH+S*2.3,S*0.4,'#c9cdfc','center');
  var n=G.cards.length, gap=S*0.8, cw=Math.min(S*8.6,(W-S*2-gap*(n-1))/n), ch=S*8.6, x0=(W-(n*cw+(n-1)*gap))/2, y0=HUDH+S*3.4;
  G.cardRects=[];
  for(var i=0;i<n;i++){
    var c=G.cards[i], sel=(i===G.sel), x=x0+i*(cw+gap), y=y0+(sel?-S*0.3+Math.sin(t*6)*S*0.08:0), col=c.perm?'#2dff9a':'#ff9f1c';
    G.cardRects.push({x:x,y:y0-S*0.4,w:cw,h:ch+S*0.6});
    var g=ctx.createLinearGradient(x,y,x,y+ch); g.addColorStop(0,sel?'rgba(70,50,160,0.98)':'rgba(40,30,110,0.95)'); g.addColorStop(1,'rgba(14,10,50,0.97)');
    ctx.shadowColor=col; ctx.shadowBlur=sel?S*1.4:S*0.3; ctx.fillStyle=g; rr(ctx,x,y,cw,ch,S*0.6); ctx.fill(); ctx.shadowBlur=0;
    ctx.strokeStyle=col; ctx.lineWidth=sel?4:2; rr(ctx,x,y,cw,ch,S*0.6); ctx.stroke();
    ctx.fillStyle=col; rr(ctx,x+cw*0.25,y-S*0.3,cw*0.5,S*0.7,S*0.3); ctx.fill(); txt(c.perm?'DAİMİ':'GEÇİCİ',x+cw/2,y+S*0.05,S*0.36,'#06051a','center');
    ctx.fillStyle='#fff'; emoji(c.e,x+cw/2,y+S*2.3,S*2.4);
    txt(c.n,x+cw/2,y+S*4.2,S*0.5,'#fff','center');
    wrapText(c.d,Math.max(10,Math.floor(cw/(S*0.36)))).forEach(function(l,j){ txt(l,x+cw/2,y+S*5.3+j*S*0.62,S*0.34,'#c9cdfc','center'); });
    txt(c.info,x+cw/2,y+ch-S*1.5,S*0.34,col,'center');
    txt(String(i+1),x+cw/2,y+ch-S*0.55,S*0.5,'rgba(255,255,255,0.55)','center');
  }
  txt('← → seç  ·  ENTER / A onayla  ·  1-2-3 doğrudan  ·  tıkla',W/2,y0+ch+S*1.3,S*0.4,'#c9cdfc','center');
}
function perkKey(e){
  if(e.code==='ArrowLeft'||e.code==='KeyA'){ e.preventDefault(); G.sel=(G.sel+G.cards.length-1)%G.cards.length; SFX.click(); }
  else if(e.code==='ArrowRight'||e.code==='KeyD'){ e.preventDefault(); G.sel=(G.sel+1)%G.cards.length; SFX.click(); }
  else if(e.code==='Enter'||e.code==='Space'){ e.preventDefault(); pickCard(G.sel); }
  else if(e.code==='Digit1') pickCard(0); else if(e.code==='Digit2') pickCard(1); else if(e.code==='Digit3') pickCard(2);
}
function canvasPos(cx,cy){ var r=cv.getBoundingClientRect(); return [(cx-r.left)*W/(r.width||W),(cy-r.top)*H/(r.height||H)]; }
function clickCard(pos){ if(!G||G.state!=='perk') return false; for(var i=0;i<G.cardRects.length;i++){ var r=G.cardRects[i]; if(pos[0]>=r.x&&pos[0]<=r.x+r.w&&pos[1]>=r.y&&pos[1]<=r.y+r.h){ if(G.sel===i) pickCard(i); else { G.sel=i; SFX.click(); pickCard(i); } return true; } } return false; }

/* ---- OYUN KOLU (Gamepad API) ---- */
var GP={connected:false,name:'',prev:[],lastDir:-1,pad:null,test:null};
function getPad(){
  if(GP.test) return GP.test;
  if(typeof navigator==='undefined'||!navigator.getGamepads) return null;
  var pads=navigator.getGamepads(); if(!pads) return null;
  for(var i=0;i<pads.length;i++) if(pads[i]&&pads[i].connected) return pads[i];
  return null;
}
function rumble(ms,strong,weak){
  try{ var p=GP.pad; if(p&&p.vibrationActuator&&p.vibrationActuator.playEffect) p.vibrationActuator.playEffect('dual-rumble',{startDelay:0,duration:ms,strongMagnitude:strong,weakMagnitude:weak}); }catch(e){}
}
function pollGamepad(){
  var gp=getPad(); GP.pad=gp;
  if(!gp){ GP.connected=false; GP.prev=[]; return; }
  GP.connected=true; GP.name=gp.id||'';
  var b=[],i; for(i=0;i<gp.buttons.length;i++) b.push(!!(gp.buttons[i]&&(gp.buttons[i].pressed||gp.buttons[i]===true)));
  var press=function(k){ return b[k]&&!GP.prev[k]; };
  var dir=-1; if(b[12]) dir=0; else if(b[15]) dir=1; else if(b[13]) dir=2; else if(b[14]) dir=3;
  else { var ax=gp.axes[0]||0, ay=gp.axes[1]||0; if(Math.max(Math.abs(ax),Math.abs(ay))>0.5) dir=(Math.abs(ax)>Math.abs(ay))?(ax>0?1:3):(ay>0?2:0); }
  var edge=(dir>=0&&dir!==GP.lastDir);
  if(G){
    if(G.state==='perk'){
      if(edge&&dir===3||press(4)){ G.sel=(G.sel+G.cards.length-1)%G.cards.length; SFX.click(); }
      else if(edge&&dir===1||press(5)){ G.sel=(G.sel+1)%G.cards.length; SFX.click(); }
      if(press(0)) pickCard(G.sel); if(press(2)) pickCard(0); if(press(3)) pickCard(1); if(press(1)) pickCard(2);
    } else {
      if(dir>=0&&(G.state==='play'||G.state==='ready'||G.state==='dying')) setWantKey(dir);
      else if(dir>=0&&(G.state==='menu'||G.state==='over'||G.state==='win')&&edge){ actionStart(); setWantKey(dir); }
      if(press(0)){ audioInit(); actionStart(); }
      if(press(9)) togglePause();
      if(press(2)) useStock('fire'); if(press(3)) useStock('freeze'); if(press(4)) useStock('turbo'); if(press(5)) useStock('bomb');
      if(press(8)) toggleCam();
    }
  }
  GP.lastDir=dir; GP.prev=b;
}

/* ============ DONGU & GIRDI ============ */
var STEP=1/90;
function frame(ts){
  rafOn=true; if(!G){ requestAnimationFrame(frame); return; }
  pollGamepad();
  var dt=Math.min(0.1,(ts-lastTs)/1000||0.016); lastTs=ts;
  if(!G.paused&&G.state!=='menu'&&G.state!=='over'&&G.state!=='win'){ acc+=dt; var n=0; while(acc>=STEP&&n++<12){ step(STEP); acc-=STEP; } }
  else if(G.state==='over'||G.state==='win'){ G.stateT+=dt; }
  render(dt);
  requestAnimationFrame(frame);
}
function setWantKey(k){ if(is3D()&&camMode()==='Takip'&&G&&G.p&&G.state==='play'){ var base=G.p.dir>=0?G.p.dir:G.p.face; k=(base+k)%4; } setWant(k); }
function togglePause(){
  if(!G) return;
  if(G.state==='menu'||G.state==='over'||G.state==='win'){ actionStart(); return; }
  G.paused=!G.paused; document.getElementById('bPause').textContent=G.paused?'▶ Devam (P)':'⏸ Duraklat (P)'; SFX.click();
}
function actionStart(){
  audioInit(); startMusicTimer();
  if(G.state==='menu'){ if(CFG.qtable===undefined){} G.state='ready'; startPlaying(); }
  else if(G.state==='over'||G.state==='win'){ newRun(); }
  else if(G.paused){ G.paused=false; document.getElementById('bPause').textContent='⏸ Duraklat (P)'; }
}
function restart(){ audioInit(); startMusicTimer(); fresh(); startPlaying(); document.getElementById('bPause').textContent='⏸ Duraklat (P)'; }
var KEYS={ArrowUp:0,KeyW:0,ArrowRight:1,KeyD:1,ArrowDown:2,KeyS:2,ArrowLeft:3,KeyA:3};
window.addEventListener('keydown',function(e){
  if(!G) return;
  if(G.state==='perk'){ perkKey(e); return; }
  if(e.code==='Digit1'){ useStock('fire'); return; } if(e.code==='Digit2'){ useStock('freeze'); return; } if(e.code==='Digit3'){ useStock('turbo'); return; } if(e.code==='Digit4'){ useStock('bomb'); return; } if(e.code==='KeyE'){ useAnyStock(); return; }
  if(KEYS.hasOwnProperty(e.code)){ e.preventDefault(); audioInit(); if(G.state==='menu'||G.state==='over'||G.state==='win'){ actionStart(); } if(G.paused) { G.paused=false; } setWantKey(KEYS[e.code]); return; }
  if(e.code==='Space'||e.code==='Enter'){ e.preventDefault(); if(e.code==='Space'&&G.state==='play') togglePause(); else actionStart(); }
  else if(e.code==='KeyP'){ togglePause(); }
  else if(e.code==='KeyM'){ LOCAL.music=!musicOn(); updateButtons(); }
  else if(e.code==='KeyR'){ restart(); }
  else if(e.code==='KeyC'){ toggleCam(); }
  else if(e.code==='KeyF'){ fullscreen(); }
});
cv.addEventListener('mousedown',function(ev){ cv.focus(); audioInit(); if(G&&G.state==='perk'){ clickCard(canvasPos(ev.clientX,ev.clientY)); return; } if(G&&(G.state==='menu'||G.state==='over'||G.state==='win'||G.paused)) actionStart(); });
var tx0=0,ty0=0;
cv.addEventListener('touchstart',function(e){ var t=e.changedTouches[0]; tx0=t.clientX; ty0=t.clientY; audioInit(); if(G&&G.state==='perk'){ clickCard(canvasPos(t.clientX,t.clientY)); return; } if(G&&(G.state==='menu'||G.state==='over'||G.state==='win'||G.paused)) actionStart(); },{passive:true});
cv.addEventListener('touchend',function(e){ var t=e.changedTouches[0], dx=t.clientX-tx0, dy=t.clientY-ty0; if(Math.max(Math.abs(dx),Math.abs(dy))<18) return;
  if(Math.abs(dx)>Math.abs(dy)) setWantKey(dx>0?1:3); else setWantKey(dy>0?2:0); },{passive:true});
['bu','br','bd','bl'].forEach(function(id,i){ var el=document.getElementById(id); var h=function(e){ e.preventDefault(); audioInit(); if(G&&(G.state==='menu'||G.state==='over'||G.state==='win')) actionStart(); setWantKey(i); }; el.addEventListener('touchstart',h,{passive:false}); el.addEventListener('mousedown',h); });
window.addEventListener('blur',function(){ if(G&&G.state==='play'&&!G.paused){ G.paused=true; document.getElementById('bPause').textContent='▶ Devam (P)'; } });
function fullscreen(){ var el=document.getElementById('wrap'); try{ if(document.fullscreenElement) document.exitFullscreen(); else if(el.requestFullscreen) el.requestFullscreen(); }catch(e){} }
function updateButtons(){
  document.getElementById('bSnd').className=soundOn()?'':'off'; document.getElementById('bMus').className=musicOn()?'':'off';
}
document.getElementById('bPause').addEventListener('click',function(){ togglePause(); cv.focus(); });
document.getElementById('bSnd').addEventListener('click',function(){ audioInit(); LOCAL.sound=!soundOn(); updateButtons(); cv.focus(); });
document.getElementById('bMus').addEventListener('click',function(){ audioInit(); startMusicTimer(); LOCAL.music=!musicOn(); updateButtons(); cv.focus(); });
document.getElementById('bRes').addEventListener('click',function(){ restart(); cv.focus(); });
document.getElementById('bFull').addEventListener('click',function(){ fullscreen(); });
document.getElementById('bCam').addEventListener('click',function(){ toggleCam(); cv.focus(); });
window.addEventListener('resize',function(){ resize(); });

/* ============ STREAMLIT PROTOKOLU ============ */
function post(type,data){ try{ window.parent.postMessage(Object.assign({isStreamlitMessage:true,type:type},data||{}),'*'); }catch(e){} }
function onConfig(cfg){
  var prevTheme=CFG?CFG.theme:null, prevView=CFG?CFG.view:null, hadLayout=!!(CFG&&CFG.layout), prevKey=mapKey;
  CFG=cfg;
  var sig=JSON.stringify([cfg.algo,cfg.ramp,cfg.perkMode,cfg.skin,cfg.lives,cfg.levels,cfg.nonce,!!cfg.qtable,cfg.gameSpeed,cfg.mapKey]);
  if(!hadLayout||!C||cfg.mapKey!==prevKey){ buildMap(); initFx(); camYaw=0; }
  if(sig!==lastSig){ lastSig=sig; fresh(); resize(); }
  else { if(prevTheme!==cfg.theme) wallKey=''; if(master) master.gain.value=cfg.volume; if(prevView!==cfg.view) resize(); }
  var st=document.getElementById('stage'); st.style.transform='rotateX('+(cfg.view==='3D'?0:(cfg.tilt||0))+'deg)';
  updateButtons();
  if(!rafOn){ lastTs=performance.now(); requestAnimationFrame(frame); }
}
window.addEventListener('message',function(e){ var d=e.data; if(!d||d.type!=='streamlit:render') return; if(d.args&&d.args.config) onConfig(d.args.config); });
window.__meral={onConfig:onConfig,step:function(dt){step(dt);},render:function(dt){render(dt||0.016);},G:function(){return G;},setWant:setWant,start:actionStart,
  restart:restart,levelParams:levelParams,search:function(a,s,t,b){return searchPath(a,s,t,b);},useStock:useStock,pickCard:pickCard,makeCards:makeCards,GP:GP,pollGamepad:pollGamepad,dist:dist,CFG:function(){return CFG;},resize:resize,togglePause:togglePause,proj:function(x,y,z){return proj(x,y,z);},dims:function(){return {R:R,C:C,S:S,W:W,H:H};}};
post('streamlit:componentReady',{apiVersion:1});
post('streamlit:setFrameHeight',{height:640});
})();
</script></body></html>
'''


@st.cache_resource(show_spinner=False)
def get_game_component():
    digest = hashlib.sha1(COMPONENT_HTML.encode("utf-8")).hexdigest()[:10]
    for base in (BASE, Path(tempfile.gettempdir())):
        try:
            d = base / "meral_component_v3"
            d.mkdir(exist_ok=True)
            f = d / "index.html"
            if not f.exists() or hashlib.sha1(f.read_bytes()).hexdigest()[:10] != hashlib.sha1(
                    COMPONENT_HTML.encode("utf-8")).hexdigest()[:10]:
                f.write_text(COMPONENT_HTML, encoding="utf-8")
            return components.declare_component(f"meral_maze_v3_{digest}", path=str(d))
        except Exception:                                    # noqa: BLE001
            continue
    raise RuntimeError("Oyun bileşeni yazılamadı (dosya izni).")



# ===========================================================================
# 6) ARAYÜZ
# ===========================================================================
CSS = """
<style>
.stApp{background:radial-gradient(1200px 600px at 10% -10%,#1b1450 0%,#0a0820 55%,#06051a 100%);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#120d3a,#0a0724);border-right:1px solid rgba(255,255,255,.08)}
h1,h2,h3,h4{letter-spacing:.3px}
.meral-hero{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;padding:14px 22px;margin:0 0 10px 0;
 border-radius:18px;background:linear-gradient(135deg,rgba(255,255,255,.07),rgba(255,255,255,.02));border:1px solid rgba(255,255,255,.1);
 box-shadow:0 10px 40px rgba(0,0,0,.35)}
.meral-logo{font-family:'Press Start 2P','Orbitron',monospace;font-size:34px;letter-spacing:6px;text-shadow:0 0 14px currentColor}
.meral-logo span:nth-child(1){color:#ff2d95}.meral-logo span:nth-child(2){color:#ff9f1c}.meral-logo span:nth-child(3){color:#ffe14d}
.meral-logo span:nth-child(4){color:#2dff9a}.meral-logo span:nth-child(5){color:#2db8ff}
.meral-sub{color:#aab0ff;font-size:13px;letter-spacing:2px;text-transform:uppercase}
.badge{display:inline-block;padding:4px 12px;border-radius:999px;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.15);color:#dfe3ff;font-size:12px;margin-left:6px}
[data-testid="stMetric"]{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);padding:12px 16px;border-radius:14px}
.stTabs [data-baseweb="tab-list"]{gap:6px}
.stTabs [data-baseweb="tab"]{background:rgba(255,255,255,.05);border-radius:10px 10px 0 0;padding:8px 16px}
.card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:14px;padding:14px 18px;margin:8px 0}
.ghost-card{border-left:6px solid var(--c);}
.mp{display:grid;gap:1px;margin:6px 0 2px 0;width:max-content}
.mp i{display:block;width:7px;height:7px;border-radius:1.5px}
.mp .f{background:#0a0a1e}.mp .fh{background:#1a1040}.mp .fd{background:#ff7be5}.mp .fo{background:#fff;border-radius:50%}.mp .fp{background:#ffd400;border-radius:50%}
.mp .gk{background:#6b7cff}.mp .gb{background:#4b5bff}.mp .gh{background:#c04bff}
.mp .g0{background:#ff2d95}.mp .g1{background:#ff9f1c}.mp .g2{background:#ffe14d}.mp .g3{background:#2dff9a}.mp .g4{background:#2db8ff}
</style>
"""

SKINS = {
    "Klasik": "Dengeli klasik karakter (yetenek yok).",
    "Robot": "Mıknatıs gücü %50 daha uzun sürer.",
    "Fare": "Hareket hızı %8 daha yüksek.",
    "Kedi": "Her seviyeye kalkanla başlar.",
    "Uzaylı": "Güç topu süresi %30 daha uzun.",
    "Astronot": "Kalkan kırılınca 3.2 sn dokunulmazlık (normalde 1.6).",
    "Panda": "Kombo süresi +0.6 sn.",
    "Ateş Topu": "Hayalet yeme puanı %50 fazla.",
}

MEDALS = ["🥇", "🥈", "🥉"]


def render_header():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        f"""<div class="meral-hero"><div>
        <div class="meral-logo"><span>M</span><span>E</span><span>R</span><span>A</span><span>L</span></div>
        <div class="meral-sub">Robotik · Kodlama · Yazılım Kulübü &nbsp;|&nbsp; Maze Chase</div></div>
        <div><span class="badge">TÜBİTAK 2204-A</span><span class="badge">v{APP_VERSION}</span>
        <span class="badge">{sum(1 for v in MAPS.values() if v[1] == '2D')} adet 2D · {sum(1 for v in MAPS.values() if v[1] == '3D')} adet 3D harita</span></div></div>""",
        unsafe_allow_html=True)


def map_preview_html(m, cell=7):
    L, G = m["layout"], m["groups"]
    R, C = len(L), len(L[0])
    cells = []
    for r in range(R):
        for c in range(C):
            ch = L[r][c]
            if ch == "#":
                g = G[r][c]
                cls = f"g{g}" if g >= 0 else {-3: "gh", -2: "gb"}.get(g, "gk")
            else:
                cls = {"H": "fh", "-": "fd", "o": "fo", "P": "fp"}.get(ch, "f")
            cells.append(f'<i class="{cls}"></i>')
    return f'<div class="mp" style="grid-template-columns:repeat({C},{cell}px)">{"".join(cells)}</div>'


def leaderboard_frame(df):
    if df.empty:
        return df
    out = df.copy()
    out.insert(0, "#", [MEDALS[i] if i < 3 else str(i + 1) for i in range(len(out))])
    out["sonuç"] = out["result"].map({"win": "🏆 Kazandı", "gameover": "💀 Bitti"})
    out["süre"] = out["duration"].map(lambda s: f"{int(s) // 60}:{int(s) % 60:02d}")
    out["harita"] = out["map_id"].map(lambda k: MAPS[k][0] if k in MAPS else "-")
    out = out.rename(columns={"player_name": "oyuncu", "score": "skor", "level": "seviye", "difficulty": "zorluk eğrisi",
                              "dots": "nokta", "ghosts": "hayalet", "max_combo": "maks kombo", "ts": "tarih", "view": "mod",
                              "algo": "algoritma", "skin": "karakter"})
    return out[["#", "oyuncu", "skor", "seviye", "harita", "mod", "algoritma", "karakter", "zorluk eğrisi", "sonuç", "süre", "nokta", "hayalet", "maks kombo", "tarih"]]


def tab_leaderboard():
    c1, c2, c3 = st.columns(3)
    diff = c1.selectbox("Zorluk eğrisi", ["Hepsi", "Kolay", "Normal", "Zor"], key="lb_diff")
    mp = c2.selectbox("Harita", ["Hepsi"] + list(MAPS), format_func=lambda k: "Hepsi" if k == "Hepsi" else f"{MAPS[k][0]} ({MAPS[k][1]})", key="lb_map")
    al = c3.selectbox("Hayalet algoritması", ["Hepsi"] + ALGOS, key="lb_algo")
    df = read_scores(15, diff, mp, al)
    if df.empty:
        st.info("Bu filtre için kayıtlı oyun yok. İlk rekoru sen kır! 🏆")
    else:
        st.dataframe(leaderboard_frame(df), use_container_width=True, hide_index=True)
    st.caption("Not: Skorlar tarayıcıda hesaplanır; bu tablo kulüp içi eğlence/analiz amaçlıdır.")


def tab_stats():
    df = read_scores()
    if df.empty:
        st.info("İstatistik için en az bir oyun oynanmalı.")
        return
    c = st.columns(4)
    c[0].metric("Toplam oyun", len(df))
    c[1].metric("Kazanma oranı", f"%{100 * (df['result'] == 'win').mean():.0f}")
    c[2].metric("Ortalama skor", int(df["score"].mean()))
    c[3].metric("Ort. ulaşılan seviye", f"{df['level'].mean():.1f}")
    df["harita"] = df["map_id"].map(lambda k: MAPS[k][0] if k in MAPS else "Bilinmiyor")
    df["algoritma"] = df["algo"].replace("", "Bilinmiyor")
    df["karakter"] = df["skin"].replace("", "Bilinmiyor")
    a, b = st.columns(2)
    with a:
        st.write("Hayalet algoritmasına göre ortalama ulaşılan seviye (düşük = algoritma daha zorlayıcı)")
        st.bar_chart(df.groupby("algoritma")["level"].mean())
    with b:
        st.write("Algoritmaya göre ortalama düğüm genişletme / karar (oyun içi ölçüm)")
        st.bar_chart(df[df["avg_nodes"] > 0].groupby("algoritma")["avg_nodes"].mean())
    a, b = st.columns(2)
    with a:
        st.write("Haritaya göre ortalama skor")
        st.bar_chart(df.groupby("harita")["score"].mean())
    with b:
        st.write("Karaktere göre ortalama skor")
        st.bar_chart(df.groupby("karakter")["score"].mean())
    g = df.groupby("difficulty").agg(oyun=("score", "size"), ort_skor=("score", "mean"), ort_seviye=("level", "mean"),
                                     kazanma=("result", lambda s: (s == "win").mean()))
    st.write("#### Zorluk eğrisine göre başarı")
    st.dataframe(g.round(2), use_container_width=True)
    st.write("2D ve 3D karşılaştırması (ortalama skor)")
    st.bar_chart(df.groupby("view")["score"].mean())
    st.write("Skorların zaman içindeki değişimi")
    st.line_chart(df.sort_values("ts")[["ts", "score"]].set_index("ts"))


def tab_ai_lab(map_id, m):
    st.markdown(f"""
### 🧠 Yapay Zekâ Laboratuvarı
Hayaletler **A\\***, BFS, Dijkstra, Greedy Best-First, Açgözlü (Öklid), Rastgele, Q-Learning veya hepsinin karışımı (Karma) ile çalışabilir.
Burada algoritmaları **bilimsel olarak karşılaştır**. Seçili harita: **{m['name']}** (tüm deneyler bu haritada yapılır).
""")
    with st.expander("📚 Algoritmalar kısaca"):
        st.markdown("""
| Algoritma | Tür | Optimal yol? | Sezgisel (heuristic)? | Not |
|---|---|---|---|---|
| **BFS** | Bilgisiz arama | Evet (eşit maliyet) | Hayır | Her yöne eşit yayılır, çok düğüm genişletir |
| **DFS** | Bilgisiz arama | Hayır | Hayır | Derine dalar, çok uzun yol bulabilir (sadece karşılaştırma) |
| **Dijkstra** | Maliyet tabanlı | Evet (maliyete göre) | Hayır | Bu projede dönüş cezalı: düz yolları tercih eder |
| **Greedy Best-First** | Bilgili arama | Hayır | Evet (Manhattan) | Çok hızlı ama yanılabilir |
| **A\\*** | Bilgili arama | Evet | Evet (Manhattan, kabul edilebilir) | BFS kadar kısa yol, çok daha az düğüm |
| **Açgözlü (Öklid)** | Yerel karar | Hayır | Kuş uçuşu | Duvarları bilmez, duvara takılabilir |
| **Rastgele** | Kontrol grubu | Hayır | Hayır | Karşılaştırma tabanı (baseline) |
| **Q-Learning** | Pekiştirmeli öğrenme | Öğrenir | Hayır | Deneme-yanılma ile politika öğrenir |
""")
    qid = q_id(map_id)
    G = get_graph(tuple(m["layout"]))

    st.divider()
    st.markdown("#### 1) Yol bulma benchmark'ı (BFS · A* · Dijkstra · Greedy · DFS)")
    n0 = st.slider("Rastgele başlangıç-hedef çifti sayısı", 100, 1000, 300, 100, key="bench_n")
    if st.button("⚙️ Benchmark'ı çalıştır"):
        with st.spinner("Algoritmalar çalışıyor..."):
            st.session_state["bench"] = {"map": m["name"], "res": benchmark_paths(G, n0)}
    bench = st.session_state.get("bench")
    if bench:
        bdf = pd.DataFrame(bench["res"])
        st.caption(f"Harita: {bench['map']} · çift sayısı: {bench['res'][0]['n']}")
        st.dataframe(bdf.rename(columns={"algoritma": "Algoritma", "ort_yol_uzunluğu": "Ort. yol (adım)", "optimal_oran": "Yol / optimal",
                                         "ort_düğüm_genişletme": "Ort. genişletilen düğüm", "ort_süre_µs": "Ort. süre (µs)",
                                         "optimal_bulma_oranı": "Optimal bulma oranı"}).round(3), use_container_width=True, hide_index=True)
        l, r = st.columns(2)
        with l:
            st.write("Genişletilen düğüm sayısı (düşük = verimli)")
            st.bar_chart(bdf.set_index("algoritma")["ort_düğüm_genişletme"])
        with r:
            st.write("Bulunan yol / optimal yol (1.0 = optimal)")
            st.bar_chart(bdf.set_index("algoritma")["optimal_oran"])
        a = bdf.set_index("algoritma")
        ok1 = abs(a.loc["A*", "optimal_oran"] - 1) < 1e-9 and a.loc["A*", "ort_düğüm_genişletme"] < a.loc["BFS", "ort_düğüm_genişletme"]
        st.markdown(f"**Sonuç özeti:** A* ve BFS aynı optimal uzunlukta yol bulurken A*, BFS'e göre "
                    f"%{100 * (1 - a.loc['A*', 'ort_düğüm_genişletme'] / a.loc['BFS', 'ort_düğüm_genişletme']):.0f} daha az düğüm genişletti "
                    f"({'beklenen sonuç ✅' if ok1 else 'beklenmeyen sonuç ❌'}).")

    st.divider()
    st.markdown("#### 2) Q-Learning ile hayalet eğit")
    a, b, c3 = st.columns(3)
    episodes = a.slider("Eğitim bölümü (episode)", 500, 20000, 4000, 500, key="q_ep")
    alpha = b.slider("Öğrenme oranı (α)", 0.05, 0.6, 0.2, 0.05, key="q_alpha")
    gamma = c3.slider("İndirim faktörü (γ)", 0.5, 0.99, 0.95, 0.01, key="q_gamma")
    if st.button("🚀 Eğitimi başlat", type="primary"):
        with st.spinner("Hayalet öğreniyor..."):
            t0 = time.time()
            q, curve = train_q(G, episodes, alpha, gamma)
            meta = {"episodes": episodes, "alpha": alpha, "gamma": gamma, "states": len(q), "map": m["name"],
                    "seconds": round(time.time() - t0, 1), "trained_at": time.strftime("%Y-%m-%d %H:%M")}
            save_q(qid, q, meta, curve)
        st.success(f"Eğitim bitti: {len(q)} durum öğrenildi ({meta['seconds']} sn). Kenar çubuğunda algoritmayı **Q-Öğrenme** seçerek oyunda dene.")
        st.session_state.pop("exp_results", None)
    q, meta, curve = get_q(qid)
    if q:
        mm = st.columns(4)
        mm[0].metric("Öğrenilen durum", meta.get("states", len(q)))
        mm[1].metric("Bölüm sayısı", meta.get("episodes", "-"))
        mm[2].metric("α / γ", f"{meta.get('alpha', '-')} / {meta.get('gamma', '-')}")
        mm[3].metric("Eğitim tarihi", meta.get("trained_at", "-"))
        if curve:
            cdf = pd.DataFrame(curve).set_index("bölüm")
            l, r = st.columns(2)
            with l:
                st.write("**Öğrenme eğrisi:** hayaletin oyuncuyu yakalama süresi (adım) azalıyor")
                st.line_chart(cdf[["ort_yakalama_adımı"]])
            with r:
                st.write("**Ortalama ödül** artıyor")
                st.line_chart(cdf[["ort_ödül"]])
    else:
        st.info("Bu harita için eğitilmiş bir Q-tablosu yok. Yukarıdan eğitimi başlat.")

    st.divider()
    st.markdown("#### 3) Deney: Hayalet stratejileri oyuncuyu ne kadar çabuk yakalıyor?")
    n = st.slider("Her strateji için simülasyon sayısı", 100, 1000, 300, 100, key="exp_n")
    if st.button("🔬 Deneyi çalıştır"):
        with st.spinner("Simülasyonlar çalışıyor..."):
            res = [evaluate(G, s, q if s == "Q-Öğrenme" else None, n) for s in STRATEGIES if s != "Q-Öğrenme" or q]
        st.session_state["exp_results"] = {"map": m["name"], "res": res}
    pack = st.session_state.get("exp_results")
    if pack:
        df = pd.DataFrame(pack["res"])
        st.caption(f"Deney haritası: {pack['map']}")
        show = df.rename(columns={"strateji": "Strateji", "ort_adım": "Ort. yakalama süresi (adım)", "std": "Std. sapma",
                                  "güven_aralığı_95": "±%95 GA", "yakalama_oranı": "Yakalama oranı", "n": "n"}).round(3)
        st.dataframe(show, use_container_width=True, hide_index=True)
        l, r = st.columns(2)
        with l:
            st.write("Ortalama yakalama süresi (düşük = daha zeki hayalet)")
            st.bar_chart(df.set_index("strateji")["ort_adım"])
        with r:
            st.write("300 adım içinde yakalama oranı")
            st.bar_chart(df.set_index("strateji")["yakalama_oranı"])
        st.caption("Simülasyon ortamı: seçili harita; oyuncu hayalet yakınken kaçan, aksi halde rastgele hedefe giden sabit bir modeldir "
                   "ve hayaletin ~%90 hızında hareket eder. Aynı rastgelelik tohumu tüm stratejilerde kullanılır. "
                   "BFS ve A* aynı kararı verir (ikisi de en kısa yolu bulur); farkları genişlettikleri düğüm sayısındadır (Benchmark bölümü).")


def tab_maps(seed):
    st.markdown("### 🗺️ Harita Galerisi")
    st.caption("Kenar çubuğundan 2D veya 3D modu ve haritayı seç. Tüm haritalar başlangıçta otomatik doğrulanır: her nokta erişilebilir, hayalet evinin kapısı var.")
    ids = list(MAPS)
    for row in range(0, len(ids), 3):
        cols = st.columns(3)
        for col, mid in zip(cols, ids[row:row + 3]):
            m = cached_map(mid, seed if mid == "kaos" else None)
            v = validate(m["layout"])
            with col:
                st.markdown(f"**{m['name']}** &nbsp; `{m['mode']}` &nbsp; {v['boyut']}")
                st.markdown(map_preview_html(m), unsafe_allow_html=True)
                st.caption(f"{m['desc']}  \n{v['nokta']} nokta · {v['cikmaz_sokak']} çıkmaz sokak · "
                           f"{'✅ tamamı erişilebilir' if v['tamami_erisilebilir'] else '❌ bağlantı sorunu'}")


def tab_report(map_id, m):
    st.markdown("### 🔬 Proje Raporu Taslağı (TÜBİTAK 2204-A)")
    st.caption("Bu sayfa deneylerinden otomatik veri çeker. Kendi sonuçlarını ve yorumlarını ekleyerek raporunu tamamlayabilirsin.")
    pack = st.session_state.get("exp_results")
    bench = st.session_state.get("bench")
    q, meta, _ = get_q(q_id(map_id))
    v = validate(m["layout"])
    n2d = sum(1 for x in MAPS.values() if x[1] == "2D")
    n3d = sum(1 for x in MAPS.values() if x[1] == "3D")
    st.markdown(f"""
**Proje Adı (öneri):** MERAL Maze Chase: Yol Bulma Algoritmalarının (A*, BFS, Dijkstra, Greedy) ve Pekiştirmeli Öğrenmenin Çok Haritalı 2D/3D Labirent Oyununda Karşılaştırmalı Analizi

**1. Problem / Motivasyon:** Klasik labirent kovalamaca oyunlarında düşman davranışları sabit kurallarla yazılır; oyuncu ezberleyince oyun kolaylaşır.
Farklı yol bulma algoritmaları ve öğrenen ajanlar, düşman zekâsını ölçülebilir ve ayarlanabilir kılar.

**2. Amaç:** (i) Yol bulma algoritmalarını doğruluk (optimal yol) ve verimlilik (genişletilen düğüm, süre) açısından karşılaştırmak,
(ii) bu algoritmaların oyunda düşman zekâsı olarak oyuncu başarısını nasıl etkilediğini ölçmek, (iii) Q-Learning ajanının sabit kurallı stratejilere ne kadar yaklaştığını göstermek.

**3. Hipotezler:**
- H1: A* ve BFS aynı (optimal) uzunlukta yol bulur; A* belirgin biçimde daha az düğüm genişletir.
- H2: Greedy Best-First daha az düğüm genişletir ancak her zaman optimal yolu bulamaz; DFS en kötü yolu bulur.
- H3: Rastgele strateji tüm stratejilerden anlamlı derecede yavaş yakalar; BFS/A* en hızlı gruptadır.
- H4: Q-Learning ajanı eğitim bölümü arttıkça yakalama süresini azaltır (öğrenme eğrisi).
- H5: Labirent topolojisi (açık alan, halka, dar sokak) stratejilerin göreli başarısını değiştirir.
- H6: Daha güçlü hayalet algoritması, oyuncuların ulaştığı ortalama seviyeyi düşürür (oyun verisi).

**4. Yöntem:**
- Haritalar: {n2d} adet 2D ve {n3d} adet 3D harita; her biri otomatik doğrulanır (tüm hücreler erişilebilir, hayalet evi kapısı mevcut).
  Seçili harita: **{m['name']}** ({v['boyut']}), {v['hucre']} yürünebilir hücre, {v['nokta']} nokta; tamamı erişilebilir = **{'Evet ✅' if v['tamami_erisilebilir'] else 'Hayır ❌'}**.
- Yol bulma benchmark'ı: rastgele başlangıç-hedef çiftlerinde ortalama yol uzunluğu, optimal oran, genişletilen düğüm sayısı ve çalışma süresi.
- Oyun içi uygulama: hayaletler seçilen algoritmayı kavşaklarda çalıştırır (geri dönüş engelli); oyun, her karar için genişletilen düğüm sayısını ölçüp veritabanına kaydeder.
- Zorluk eğrisi: 10 seviye; seviye arttıkça aktif hayalet sayısı, hız artar, hata olasılığı azalır (Rehber sekmesindeki tablo).
- Q-Learning: durum = (oyuncunun yönü [3x3], mesafe sınıfı [3], açık yönler [16], önceki yön [4]); eylem = 4 yön;
  ödül = −0.02 adım cezası + yaklaşma ödülü + yakalama ödülü (+12); ε-greedy keşif (1.0 → 0.05).
- Hayalet-oyuncu deneyi: aynı rastgelelik tohumuyla n bağımsız bölüm; ölçüt = ortalama yakalama adımı ve 300 adım içinde yakalama oranı.
- 3D görüntüleme: sıfırdan yazılmış perspektif projeksiyon; aynı oyun mantığı 2D ve 3D'de çalışır. Oyun kolu (Gamepad API) desteklenir.
""")
    st.markdown("**5. Bulgular**")
    if bench:
        bdf = pd.DataFrame(bench["res"])
        st.markdown(f"*5.1 Yol bulma benchmark'ı (harita: {bench['map']})*")
        st.dataframe(bdf.round(3), use_container_width=True, hide_index=True)
        a = bdf.set_index("algoritma")
        h1 = abs(a.loc["A*", "optimal_oran"] - 1) < 1e-9 and a.loc["A*", "ort_düğüm_genişletme"] < a.loc["BFS", "ort_düğüm_genişletme"]
        h2 = a.loc["Greedy Best-First", "optimal_oran"] >= 1 and a.loc["DFS", "optimal_oran"] == a["optimal_oran"].max()
        st.markdown(f"- H1: {'desteklendi ✅' if h1 else 'desteklenmedi ❌'}\n- H2: {'desteklendi ✅' if h2 else 'desteklenmedi ❌'}")
    else:
        st.info("5.1 için 'Yapay Zekâ' sekmesinde yol bulma benchmark'ını çalıştır.")
    if pack:
        df = pd.DataFrame(pack["res"])
        best = df.loc[df["ort_adım"].idxmin()]
        worst = df.loc[df["ort_adım"].idxmax()]
        st.markdown(f"*5.2 Hayalet-oyuncu deneyi (harita: {pack['map']})*")
        st.dataframe(df.round(3), use_container_width=True, hide_index=True)
        st.markdown(f"En hızlı: **{best['strateji']}** ({best['ort_adım']:.1f} adım) · En yavaş: **{worst['strateji']}** ({worst['ort_adım']:.1f} adım). "
                    f"H3: {'desteklendi ✅' if worst['strateji'] == 'Rastgele' else 'desteklenmedi ❌'}")
    else:
        st.info("5.2 için hayalet-oyuncu deneyini çalıştır.")
    if q:
        st.markdown(f"*5.3 Q-Learning:* tablo {meta.get('episodes', '?')} bölümle eğitildi, {meta.get('states', len(q))} durum öğrendi. "
                    "Öğrenme eğrisi grafiğini rapora ekle (H4).")
    st.markdown("*5.4 Oyun verisi (H6):* İstatistik sekmesindeki 'algoritmaya göre ortalama ulaşılan seviye' grafiğini kullan; en az 10-15 oyun/algoritma topla.")
    st.markdown("""
**6. Sonuç ve Tartışma:** (Bulgularına göre yaz: hangi hipotezler desteklendi? A* neden daha az düğüm genişletti? Q-Learning neden BFS'e tam ulaşamadı? Hangi haritada hangi algoritma daha iyi? Oyuncular hangi algoritmayı daha zor buldu?)

**7. Sınırlılıklar ve Gelecek Çalışmalar:** Basit durum temsili; sabit oyuncu modeli; Derin Q-Ağı (DQN); gerçek oyuncu verisiyle eğitim; hayaletlerin koordineli pusu kurması; D* Lite/JPS gibi ileri algoritmalar; prosedürel labirent üretim algoritmalarının (DFS, Prim, Kruskal) karşılaştırılması.

**8. Kaynakça önerileri:** Russell & Norvig, *Artificial Intelligence: A Modern Approach* (arama algoritmaları); Hart, Nilsson & Raphael (1968) A*; Dijkstra (1959); Sutton & Barto, *Reinforcement Learning*; Watkins & Dayan (1992) Q-learning; Streamlit ve HTML5 Canvas/Gamepad API dokümantasyonları.
""")


def tab_rehber():
    st.markdown("""
### 🎯 TÜBİTAK 2204-A: Hangi tematik alan?
**Önerim: birincil alan "Robotik ve Kodlama", ikincil vurgu "Oyun Tasarımı".**

**Neden Robotik ve Kodlama?**
- 2204-A jürisi bilimsel yöntemi arar: *soru → hipotez → ölçülebilir deney → sonuç*. Bu projede bunların hepsi **ölçülebilir** (genişletilen düğüm sayısı, yol uzunluğu, yakalama süresi, öğrenme eğrisi).
  "Oyun eğlenceli oldu" öznel bir iddiadır; "A*, BFS ile aynı yolu %75 daha az düğümle buldu" nesnel bir bulgudur.
- Yol bulma algoritmaları (A*, BFS, Dijkstra, Greedy), prosedürel labirent üretimi ve pekiştirmeli öğrenme doğrudan **kodlama/algoritma/yapay zekâ** konusudur.
- Aynı deneyleri jüriye canlı gösterebilirsin (Yapay Zekâ Laboratuvarı sekmesi): tekrarlanabilir ve görsel.

**"Oyunlaştırma (Gamification)" için dikkat:** Terim genellikle *oyun öğelerini oyun olmayan bir bağlamda* (eğitim, motivasyon) kullanmayı anlatır.
Pac-Man'i yeniden yorumlamak tek başına oyunlaştırma değil, **oyun geliştirme/tasarım** sayılır. Bu alanı seçersen "oyun öğeleri öğrenmeyi/motivasyonu artırdı mı?" diye
bir **kullanıcı çalışması** (anket, ön-test/son-test, farklı güç sistemleriyle karşılaştırma) eklemen gerekir; bu daha fazla katılımcı ve etik/izin işi demektir.
Oyun Tasarımı alanında ise başarı ölçütleri daha öznel kalır.

**Hangisinde daha başarılı oluruz?** Elimizdeki güçlü yan *ölçülebilir algoritma karşılaştırması* olduğu için **Robotik ve Kodlama**. Sonuçları destekleyen ek kanıt olarak
oyun içi veriyi (hangi algoritmada oyuncular kaçıncı seviyeye ulaştı) ve "MERAL" gibi özgün haritaları kullan.

> Not: Bu, deneyimden çıkan bir öneridir; jüri değerlendirmesini garanti edemem. Başvuru kılavuzundaki güncel kriterleri ve tematik alan tanımlarını mutlaka kontrol edin.

### 🧪 Başvuruda öne çıkaracağın 5 şey
1. **Net soru:** "Hangi yol bulma algoritması labirent kovalamacasında hem doğru hem verimli?"
2. **Kontrol grubu:** Rastgele strateji; **tekrarlanabilirlik:** sabit tohum ve doğrulanmış haritalar.
3. **Çoklu ölçüt:** yol uzunluğu, genişletilen düğüm, süre, yakalama oranı, oyuncu seviyesi.
4. **Özgünlük:** MERAL harf labirenti, 10 seviyeli zorluk eğrisi, öğrenen hayalet, 2D/3D, oyun kolu desteği.
5. **Veri toplama:** Her oyun otomatik kaydedilir; sunumda canlı grafikler.

### ✅ Kontrol listesi
- [ ] Her algoritma için en az 10-15 gerçek oyun verisi topla (farklı oyuncular, aynı harita).
- [ ] Benchmark'ı en az 3 farklı haritada çalıştır (açık alan, halka, dar sokak) ve karşılaştır (H5).
- [ ] Q-Learning'i 2-3 farklı α/γ ile eğitip öğrenme eğrilerini rapora ekle.
- [ ] Raporda sınırlılıkları dürüstçe yaz (basit oyuncu modeli, küçük örneklem).
""")


def tab_guide():
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
#### 🎮 Klavye
| Tuş | İşlev |
|---|---|
| ← ↑ ↓ → / W A S D | Hareket |
| P veya Boşluk | Duraklat / devam |
| 1 · 2 · 3 · 4 | Geçici güçler: 🔥 Ateş · ⏳ Dondur · 🚀 Turbo · 💣 Bomba (E: ilk uygun) |
| M | Müzik · C: 3D kamera · R: yeniden başlat · F: tam ekran |
| Enter / Tık | Başlat, tekrar oyna, güç kartı seç |

#### 🕹️ Oyun kolu (Xbox / PlayStation / standart gamepad)
| Düğme | İşlev |
|---|---|
| D-pad veya sol analog | Hareket |
| A (✕) | Başlat / onayla |
| Start (≡) | Duraklat |
| X · Y · LB · RB | 🔥 Ateş · ⏳ Dondur · 🚀 Turbo · 💣 Bomba |
| Back (Select) | 3D kamerayı değiştir |
| Güç seçiminde D-pad ← → / LB RB | Kart seç, A ile onayla |

Titreşim desteklenen kollarda ölüm, güç topu ve hayalet yemede çalışır. Kolu bağladıktan sonra oyun alanına **bir kez tıklayıp** kolda bir tuşa bas (tarayıcı kuralı).
**3D Takip kamerasında** kontroller göreli: ↑ ileri, ← / → dön, ↓ geri.
""")
        st.markdown("#### 📈 10 seviyelik zorluk eğrisi (Normal)")
        st.dataframe(level_table("Normal"), use_container_width=True)
        st.caption("Kolay ve Zor eğrileri hızı ve hata olasılığını ölçekler. Seviye 1'de tek hayalet vardır ve %55 olasılıkla yanlış yön seçer.")
    with c2:
        st.markdown("#### 🧑‍🚀 Karakterler ve yetenekleri")
        st.dataframe(pd.DataFrame({"karakter": list(SKINS), "yetenek": list(SKINS.values())}).set_index("karakter"), use_container_width=True)
        st.markdown("""
#### ⭐ Seviye ödülleri (her seviye sonunda 3 karttan birini seç)
**DAİMİ (kalıcı):** ❤️ Ekstra can · 🏃 Çeviklik (+%6 hız, 3 kez) · 🧲 Mıknatıs+ (2) · 🛡️ Seviye kalkanı · ⚡ Uzun güç (+%25, 3) · 💎 Altın puan (+%10, 5) · 🔗 Kombo ustası (2) · 🐌 Yavaş hayalet (3)

**GEÇİCİ (kullanım hakkı, her seçim +2):** 🔥 Ateş modu (12 sn hayalet ye) · ⏳ Zaman dondur (6 sn) · 🚀 Turbo (10 sn %50 hız) · 💣 Hayalet bombası

Sol menüde **Seviye ödülü** ile yalnız Daimi, yalnız Geçici veya Karışık seçebilirsin.
""")
        st.markdown("""
#### 🎁 Haritadaki eşyalar
🛡️ Kalkan · ⚡ Hız (8 sn) · 🧲 Mıknatıs (9 sn) · ❄️ Dondurma (4 sn) · 💎 Çift puan (10 sn) · ❤️ Can
#### 🧮 Puanlama
Nokta 10 · Güç topu 50 · Hayalet 200 → 400 → 800 → 1600 · Kombo x1 → x5 · Meyve 100-1500 · Seviye bonusu 500 × seviye + can × 100
#### 👻 Hayaletler
🔴 Blinky doğrudan kovalar · 🌸 Pinky 4 kare ilerini hedefler · 🩵 Inky Blinky'yi hesaba katar · 🟠 Clyde yakınken köşeye kaçar.
Hepsi seçtiğin algoritmayı kullanır; **Karma** modda her biri farklı algoritma çalıştırır.
""")


# ===========================================================================
# 7) ANA UYGULAMA
# ===========================================================================
def main():
    st.set_page_config(page_title="MERAL Maze Chase", page_icon="🤖", layout="wide")
    render_header()
    init_db()
    st.session_state.setdefault("nonce", 0)
    st.session_state.setdefault("kaos_seed", 12345)

    with st.sidebar:
        st.markdown("## 🎮 Oyun Ayarları")
        name = st.text_input("👤 Oyuncu adı", "Meral Robotik", max_chars=24, key="player_name")
        skin = st.selectbox("🧑‍🚀 Karakter", list(SKINS), key="skin")
        st.caption("Yetenek: " + SKINS[skin])
        st.markdown("### 🗺️ Harita")
        view = st.radio("Görünüm modu", ["2D", "3D"], horizontal=True, key="view",
                        help="3D: gerçek perspektif kamera, yükselen duvarlar, gölgeler.")
        ids = [k for k, v in MAPS.items() if v[1] == view]
        map_id = st.selectbox("Harita seç", ids, format_func=lambda k: MAPS[k][0], key=f"map_{view}")
        st.caption(MAPS[map_id][3])
        cam = "Eğik"
        if view == "3D":
            cam = st.selectbox("📷 Kamera", ["Eğik", "Takip"], key="cam",
                               help="Eğik: tüm haritayı gösterir · Takip: Pac-Man'in arkasından (kontroller göreli). Oyunda C tuşu ile de değişir.")
        st.divider()
        st.markdown("### 🧠 Hayalet yapay zekâsı")
        algo = st.selectbox("Algoritma", ALGOS, index=0, key="algo",
                            help="A*, BFS, Dijkstra, Greedy Best-First: yol bulma · Açgözlü: kuş uçuşu · Rastgele: kontrol · Q-Öğrenme: kendi eğittiğin ajan · Karma: her hayalet farklı algoritma")
        ramp = st.selectbox("📈 Zorluk eğrisi", ["Kolay", "Normal", "Zor"], index=1, key="ramp",
                            help="Seviye 1 çok kolay başlar (tek hayalet, yavaş, hatalı). Eğri seviye ilerledikçe zorlaşma hızını belirler.")
        qid = q_id(map_id)
        q, q_meta, _ = get_q(qid)
        if algo == "Q-Öğrenme" and not q:
            st.warning("Bu harita için Q-tablosu yok: hayaletler A* gibi davranır. 'Yapay Zekâ' sekmesinden eğit.")
        levels = st.slider("🏁 Seviye sayısı", 1, 10, 10, key="levels")
        perk_mode = st.radio("⭐ Seviye ödülü", ["Karışık", "Daimi", "Geçici"], horizontal=True, key="perk_mode",
                             help="Her seviye sonunda 3 güç kartından birini seçersin. Daimi: kalıcı yükseltme. Geçici: süreli kullanım hakkı (1-4 tuşları / kol düğmeleri).")
        lives = st.slider("❤️ Can", 1, 5, 3, key="lives")
        speed = st.slider("⚡ Oyun hızı", 0.7, 1.4, 1.0, 0.05, key="speed")
        st.divider()
        st.markdown("### 🎨 Görünüm")
        theme = st.selectbox("Tema (HUD ve 2D renkler)", ["MERAL Neon", "Retro Arcade", "Siber Mor", "Gündüz"], key="theme")
        weather = st.selectbox("Hava durumu", ["Açık", "Yağmur", "Kar", "Sis", "Gece"], key="weather")
        tilt = st.slider("🎥 2D eğim (°)", 0, 30, 0, key="tilt", disabled=(view == "3D"))
        particles = st.toggle("✨ Parçacık efektleri", True, key="particles")
        scan = st.toggle("📺 Tarama çizgileri (CRT)", False, key="scan")
        reduce = st.toggle("♿ Hareketi azalt", False, key="reduce")
        st.markdown("### 🔊 Ses")
        sound = st.toggle("Ses efektleri", True, key="sound")
        music = st.toggle("Müzik", False, key="music")
        volume = st.slider("Ses seviyesi", 0.0, 1.0, 0.5, 0.05, key="volume")
        st.divider()
        if st.button("🔄 Yeni oyun başlat", use_container_width=True):
            st.session_state["nonce"] += 1
            st.session_state["kaos_seed"] = random.randrange(1, 10 ** 6)

    seed = st.session_state["kaos_seed"] if map_id == "kaos" else None
    m = cached_map(map_id, seed)
    cfg = dict(layout=m["layout"], groups=m["groups"], heights=m["heights"], pal3d=m["pal3d"], mapId=map_id,
               mapKey=f"{map_id}-{seed or 0}", view=view, cam=cam, algo=algo, ramp=ramp, perkMode=perk_mode,
               lives=lives, levels=levels, nonce=st.session_state["nonce"], gameSpeed=speed, theme=theme, skin=skin,
               weather=weather, tilt=tilt, sound=sound, music=music, volume=volume, particles=particles,
               reduceMotion=reduce, scanlines=scan, playerName=name.strip() or "Oyuncu",
               highScore=high_score(map_id),
               qtable={str(k): [round(x, 3) for x in v] for k, v in q.items()} if (q and algo == "Q-Öğrenme") else None)

    game = get_game_component()
    ev = game(config=cfg, key="meral_game", default=None)

    if isinstance(ev, dict) and ev.get("id") and ev.get("id") != st.session_state.get("last_ev"):
        st.session_state["last_ev"] = ev["id"]
        if save_result(ev):
            st.session_state["last_result"] = ev
            st.toast("🏆 Kazandın! Skor kaydedildi." if ev.get("type") == "win" else "💀 Oyun bitti, skor kaydedildi.")
            st.rerun()

    last = st.session_state.get("last_result")
    if last:
        c = st.columns(5)
        c[0].metric("Son skor", last.get("score", 0))
        c[1].metric("Seviye", f"{last.get('level', 1)}/{levels}")
        c[2].metric("Nokta", last.get("dots", 0))
        c[3].metric("Yenilen hayalet", last.get("ghosts", 0))
        c[4].metric("Maks kombo", last.get("maxCombo", 0))

    tabs = st.tabs(["🗺️ Haritalar", "🏆 Liderlik", "📊 İstatistik", "🧠 Yapay Zekâ Laboratuvarı", "🔬 Proje Raporu", "🎯 2204-A Rehberi", "📖 Rehber"])
    with tabs[0]:
        tab_maps(st.session_state["kaos_seed"])
    with tabs[1]:
        tab_leaderboard()
    with tabs[2]:
        tab_stats()
    with tabs[3]:
        tab_ai_lab(map_id, m)
    with tabs[4]:
        tab_report(map_id, m)
    with tabs[5]:
        tab_rehber()
    with tabs[6]:
        tab_guide()
    st.caption("© MERAL Robotik Kodlama ve Yazılım Kulübü · MERAL Maze Chase v" + APP_VERSION)


if __name__ == "__main__":
    main()
