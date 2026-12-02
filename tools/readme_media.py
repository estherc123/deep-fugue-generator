"""Render the README's showcase: a scrolling video with organ sound and a silent GIF per piece.

    PYTHONPATH=src .venv/bin/python tools/readme_media.py [slug ...]   # -> docs/media/
    PYTHONPATH=src .venv/bin/python tools/readme_media.py --dir FUGUE_DIR --version 1 --qpm 96 --out DIR

Reads composed fugues from data/review/ (not committed). Needs ffmpeg, numpy and Pillow.
The audio is an additive pipe organ (principal chorus, one stop set per voice)
with a synthetic hall reverb: no samples or soundfonts.
"""
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fugue_data.generator.encode import MIDI_LO, NOTE0, STOI

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "media"
SET = ROOT / "data" / "review" / "compositions_v7t"
# slug: (folder, version, title, subtitle, quarter notes per minute)
PIECES = {
    "fugue-a-minor": ("kernscores-organ_bwv543_s1", 1, "Fugue in A minor", "subject from BWV 543", 84),
    "fugue-a-flat-major": ("bach_wtc2_fugue_17_s1", 2, "Fugue in A-flat major", "subject from BWV 886 (WTC II, no. 17)", 66),
    "fugue-c-minor": ("bach_wtc1_fugue_02_s2", 2, "Fugue in C minor", "subject from BWV 847 (WTC I, no. 2)", 76),
    "fugue-van-noordt": ("kernscores-organ_VNoordt_F1_s1", 1, None, "subject by Anthoni van Noordt", 84),
}
SR, FPS, W, H = 44100, 30, 1280, 640
BG, GRID, TEXT, DIM = (15, 18, 28), (33, 38, 54), (236, 238, 245), (140, 148, 170)
COLOURS = [(255, 138, 101), (255, 209, 102), (102, 217, 178), (108, 166, 255)]
NAMES = {4: ["Soprano", "Alto", "Tenor", "Bass"], 3: ["Soprano", "Alto", "Bass"]}
TONICS = "C,C-sharp,D,E-flat,E,F,F-sharp,G,A-flat,A,B-flat,B".split(",")


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def notes_of(grid):
    """(voice, start step, end step, midi)"""
    out = []
    for v in range(grid.shape[1]):
        cur = None
        for s in range(len(grid) + 1):
            t = int(grid[s, v]) if s < len(grid) else STOI["REST"]
            if cur and t != STOI["HOLD"]:
                out.append((v, cur[0], s, cur[1]))
                cur = None
            if NOTE0 <= t < NOTE0 + 88:
                cur = (s, MIDI_LO + t - NOTE0)
    return out


def synth(notes, nv, n_steps, spb, path):
    lead, tail = 0.6, 3.5
    total = int((lead + n_steps * spb + tail) * SR)
    dry = np.zeros((2, total))
    ranks = [(1, 1.0), (2, 0.55), (3, 0.2), (4, 0.28), (6, 0.08), (8, 0.1)]
    for v, a, b, m in notes:
        dur = (b - a) * spb + (1.2 if b >= n_steps else 0)
        # a repeated pitch needs a small gap to be heard as a new attack
        n = int((max(dur - 0.025, 0.05) + 0.09) * SR)
        t = np.arange(n) / SR
        f = 440 * 2 ** ((m - 69) / 12)
        y = np.zeros(n)
        for r, g in ranks + ([(0.5, 0.5)] if v == nv - 1 else []):
            if f * r < 12000:
                det = 1 + 0.0006 * np.sin(r * 7 + v)
                y += g * np.sin(2 * np.pi * f * r * det * t + r * 1.7) / (1 + (f * r / 5000) ** 2)
        env = np.minimum(1, t / 0.028) * np.clip((n / SR - t) / 0.09, 0, 1)
        chiff = np.sin(2 * np.pi * f * 5 * t) * np.exp(-t / 0.012) * 0.10
        y = (y + chiff) * env * 0.12 * (440 / f) ** 0.18
        pan = 0.5 + (0.25 - 0.5 * v / max(1, nv - 1)) * 0.8
        i = int((lead + a * spb) * SR)
        y = y[:total - i]
        dry[0, i:i + len(y)] += y * np.sqrt(1 - pan)
        dry[1, i:i + len(y)] += y * np.sqrt(pan)
    rng = np.random.default_rng(1)
    k = int(2.6 * SR)
    tt = np.arange(k) / SR
    L = 1 << int(np.ceil(np.log2(total + k)))
    out = []
    for c in range(2):
        ir = rng.standard_normal(k) * np.exp(-tt * 3.2) * np.minimum(1, tt / 0.02)
        spec = np.fft.rfft(ir) / (1 + (np.fft.rfftfreq(k, 1 / SR) / 2500) ** 2)
        ir = np.fft.irfft(spec, k)
        ir /= np.sqrt((ir ** 2).sum())
        wet = np.fft.irfft(np.fft.rfft(dry[c], L) * np.fft.rfft(ir, L), L)[:total]
        out.append(dry[c] + 0.38 * wet)
    x = np.stack(out, 1)
    x *= 0.85 / np.abs(x).max()
    x[-SR // 2:] *= np.linspace(1, 0, SR // 2)[:, None]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return lead, total / SR


def render(slug, d=None, ver=None, title=None, sub=None, qpm=None, out=None, gif=True):
    if d is None:
        folder, ver, title, sub, qpm = PIECES[slug]
        d = SET / folder
    d, out = Path(d), Path(out or OUT)
    meta = json.loads((d / "meta.json").read_text())
    form = meta["form"]
    grid = np.load(d / f"generated_{ver}.npy")
    nv, bar, n = grid.shape[1], form["bar"], len(grid)
    title = title or f"Fugue in {TONICS[form['tonic']]} {form['mode']}"
    spb = 60 / qpm / 4
    notes = notes_of(grid)
    ents = form["entries"]
    L = form["subject_steps"]
    entry = lambda v, s: any(e["voice"] == v and e["start"] <= s < e["start"] + L for e in ents)
    tmp = Path(tempfile.mkdtemp())
    lead, dur = synth(notes, nv, n, spb, tmp / "a.wav")

    pps = 150                                    # pixels per second
    lo, hi = min(x[3] for x in notes) - 1, max(x[3] for x in notes) + 2
    top, bot = 112, H - 46
    ph = (bot - top) / (hi - lo)
    px, play = spb * pps, int(W * 0.36)
    SW = int(n * px) + 2 * W
    X = lambda s: W + s * px
    y0 = lambda m: bot - (m - lo + 1) * ph
    strip = Image.new("RGB", (SW, H), BG)
    dr = ImageDraw.Draw(strip)
    for b in range(n // bar + 1):
        dr.line([(X(b * bar), top), (X(b * bar), bot)], fill=GRID, width=1)
        dr.text((X(b * bar) + 5, bot + 8), str(b + 1), font=font(13), fill=mix(DIM, BG, 0.4))
    boxes = []
    for v, a, b, m in notes:
        box = (X(a) + 1, y0(m) + 1, X(b) - 2, y0(m) + ph - 1)
        full = entry(v, a)
        dr.rounded_rectangle(box, 4, fill=mix(BG, COLOURS[v], 0.85 if full else 0.34))
        boxes.append((a, b, v, box))
    for e in ents:
        mine = [y0(m) for v, a, b, m in notes if v == e["voice"] and e["start"] <= a < e["start"] + L]
        if mine:
            dr.text((X(e["start"]) + 2, max(top, min(mine) - 22)),
                    "subject, inverted" if "inv" in e["kind"] else e["kind"],
                    font=font(14, True), fill=COLOURS[e["voice"]])
    head = Image.new("RGB", (W, 100), BG)
    hd = ImageDraw.Draw(head)
    hd.text((36, 22), title, font=font(32, True), fill=TEXT)
    hd.text((36, 64), f"composed by deep-fugue-generator  ·  {sub}", font=font(16), fill=DIM)
    for i, name in enumerate(NAMES[nv]):
        x = W - 36 - (nv - i) * 104
        hd.rounded_rectangle((x, 36, x + 14, 50), 3, fill=COLOURS[i])
        hd.text((x + 22, 34), name, font=font(15), fill=TEXT)

    out.mkdir(parents=True, exist_ok=True)
    mp4 = out / f"{slug}.mp4"
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-i", str(tmp / "a.wav"), "-c:v", "libx264", "-crf", "26",
         "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
         "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    for k in range(int(dur * FPS)):
        step = (k / FPS - lead) / spb
        x0 = int(round(X(step) - play))
        fr = strip.crop((x0, 0, x0 + W, H))
        fd = ImageDraw.Draw(fr)
        fd.line([(play, top), (play, bot)], fill=mix(BG, TEXT, 0.55), width=2)
        for a, b, v, (l, t, r, bt) in boxes:
            if a <= step < b:
                fd.rounded_rectangle((l - x0 - 1, t - 2, r - x0 + 1, bt + 2), 5,
                                     fill=mix(COLOURS[v], (255, 255, 255), 0.35))
        fr.paste(head, (0, 0))
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    assert p.wait() == 0

    if not gif:
        return mp4
    # The GIF: 10 s ending once every voice has entered, so it shows voices joining.
    last = max(e["start"] for e in ents if e["section"] == "exposition")
    t0 = max(0, lead + last * spb - 4)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0:.2f}", "-t", "10", "-i", str(mp4), "-vf",
         "fps=15,scale=840:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=full[p];"
         "[b][p]paletteuse=dither=none:diff_mode=rectangle", str(out / f"{slug}.gif")], check=True)
    print(slug, title, f"{nv} voices, {n // bar} bars, {dur:.0f} s", "audit", meta["audit"][ver - 1]["forbidden"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("slugs", nargs="*", help="README pieces to render (default: all)")
    ap.add_argument("--dir", help="any composed fugue folder instead (needs meta.json with 'form')")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--slug"), ap.add_argument("--title"), ap.add_argument("--sub", default="")
    ap.add_argument("--qpm", type=float, default=80, help="quarter notes per minute")
    ap.add_argument("--out", help="output folder (default docs/media)")
    a = ap.parse_args()
    if a.dir:
        render(a.slug or Path(a.dir).name, a.dir, a.version, a.title, a.sub, a.qpm, a.out, gif=False)
    else:
        for s in a.slugs or PIECES:
            render(s)
