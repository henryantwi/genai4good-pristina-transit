"""Text layer for image sources (scanned map sheets, figures): the vision-capable model transcribes each tile of the
image, and the transcriptions become ordinary excerpts for retrieval and answering.

Each image is cut into COLS x ROWS overlapping tiles at SCALE of its full resolution (small print stays legible to the
model). A tile's transcription depends only on the image and the fixed prompt, so it is cached on disk; every question
that uses the image is still charged the calls and generated tokens its tiles cost (recorded in the cache), so the
per-question limits (15 calls, 12,000 tokens) are respected exactly as if the tiles were transcribed for that question.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import urllib.request
from pathlib import Path

from pipeline import MODEL, OLLAMA, SEED
from readers import ROOT

IMAGE_EXT = (".jpg", ".jpeg", ".png")
SCALE = 0.5
COLS, ROWS = 2, 2  # 2 images x 4 tiles + at most 5 answer calls stays within 15 calls
OVERLAP = 80
MAX_TOKENS = 900
CACHE = ROOT / "cache" / "imagetext"

TILE_PROMPT = ("This is part of a scanned printed map or document page. Transcribe every piece of printed text you can "
               "read in this image (titles, notes, legend entries, index entries, street names, building labels, numbers), "
               "one item per line, top to bottom. For a building label, add the fill colour of that building "
               "(yellow, pink, blue, green, brown, grey or none).")

TILE_NAMES = {(0, 0): "upper left", (1, 0): "upper right", (0, 1): "lower left", (1, 1): "lower right"}     if COLS == 2 else {(0, 0): "upper left", (1, 0): "upper middle", (2, 0): "upper right",
                       (0, 1): "lower left", (1, 1): "lower middle", (2, 1): "lower right"}


def _tiles(path: Path):
    """(name, JPEG bytes) for each tile; tiles cut once are reused from the cache directory."""
    out = []
    tdir = CACHE / f"{path.stem}_tiles_{COLS}x{ROWS}_{SCALE}"
    names = [(c, r) for r in range(ROWS) for c in range(COLS)]
    if all((tdir / f"{c}_{r}.jpg").exists() for c, r in names):
        return [((c, r), (tdir / f"{c}_{r}.jpg").read_bytes()) for c, r in names]
    from PIL import Image  # Kaggle images ship Pillow
    im = Image.open(path).convert("RGB")
    im = im.resize((int(im.width * SCALE), int(im.height * SCALE)))
    w, h = im.size
    tdir.mkdir(parents=True, exist_ok=True)
    for c, r in names:
        box = (max(0, c * w // COLS - OVERLAP), max(0, r * h // ROWS - OVERLAP),
               min(w, (c + 1) * w // COLS + OVERLAP), min(h, (r + 1) * h // ROWS + OVERLAP))
        buf = io.BytesIO()
        im.crop(box).save(buf, "JPEG", quality=90)
        (tdir / f"{c}_{r}.jpg").write_bytes(buf.getvalue())
        out.append(((c, r), buf.getvalue()))
    return out


def _cut_repeats(line: str) -> str:
    """Keep the first copy of a phrase the model began to repeat within one line (a generation loop)."""
    for size in range(12, len(line) // 2 + 1):
        for i in range(0, len(line) - 2 * size + 1):
            if line[i:i + size] == line[i + size:i + 2 * size] and len(line[i:i + size].strip()) >= 6:
                return line[:i + size].rstrip()
    m = re.search(r"((?:\b\S+\s+){1,3}?)\1{3,}", line + " ")  # "x x x x ..." runs of short tokens
    return line[:m.start() + len(m.group(1))].rstrip() if m else line


def _dedupe_lines(text: str) -> str:
    """Drop repeated lines and cut generation loops (repeated lines, phrases or number runs)."""
    seen, out = set(), []
    for line in text.splitlines():
        s = _cut_repeats(line.strip()) if len(line) > 60 else line.strip()
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    text = "\n".join(out)
    # a long run of bare numbers is a counting loop, not map text
    return re.sub(r"(?:^\d{1,3}\n){8,}", "", text + "\n", flags=re.M).strip()


def _stream_chat(body: dict, timeout=1500):
    """Streamed /api/chat: returns (text, generated tokens). Ollama aborts a generation that keeps repeating itself
    ("token repeat limit reached", sent as an error line mid-stream); the text produced before the abort is kept."""
    req = urllib.request.Request(OLLAMA + "/api/chat", json.dumps({**body, "stream": True}).encode(),
                                 {"Content-Type": "application/json"})
    parts, tokens = [], 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            if not raw.strip():
                continue
            msg = json.loads(raw)
            if "error" in msg:
                print("imagetext: generation stopped early:", msg["error"][:120], flush=True)
                break
            piece = (msg.get("message") or {}).get("content", "")
            if piece:
                parts.append(piece)
                tokens += 1
            if msg.get("done"):
                tokens = int(msg.get("eval_count", tokens))
                break
    return "".join(parts), tokens


def transcribe(sid: str, path: Path):
    """Chunks for an image source plus the calls/tokens its transcription costs (charged to every question using it)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((path.name + TILE_PROMPT + MODEL + f"{SCALE}{COLS}{ROWS}{OVERLAP}{MAX_TOKENS}").encode()).hexdigest()[:12]
    cf = CACHE / f"{sid}_{key}.json"
    if cf.exists():
        rec = json.loads(cf.read_text(encoding="utf-8"))
    else:
        rec = {"tiles": [], "calls": 0, "tokens": 0}
        for (c, r), data in _tiles(path):
            body = {"model": MODEL, "think": False,
                                     "messages": [{"role": "user", "content": TILE_PROMPT,
                                                   "images": [base64.b64encode(data).decode()]}],
                                     "options": {"temperature": 0, "seed": SEED, "num_ctx": 12288,
                                                 "num_predict": MAX_TOKENS}}
            try:
                text, tok = _stream_chat(body)
            except Exception as e:  # one unreadable tile must not cost the whole image
                print("imagetext: tile failed:", type(e).__name__, str(e)[:120], flush=True)
                text, tok = "", 0
            rec["calls"] += 1
            rec["tokens"] += tok
            rec["tiles"].append({"tile": TILE_NAMES.get((c, r), f"tile {c},{r}"), "text": _dedupe_lines(text)})
        cf.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    chunks = [{"sid": sid, "loc": f"{t['tile']} region of the image (transcribed)", "text": t["text"]}
              for t in rec["tiles"] if t["text"]]
    return chunks, rec["calls"], rec["tokens"]
