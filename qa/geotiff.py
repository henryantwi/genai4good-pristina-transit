"""Minimal pure-Python GeoTIFF reader (no GDAL): tiled or stripped, uncompressed / deflate / LZW / PackBits, one band.
Returns the pixel array plus georeferencing (origin, pixel size, EPSG, nodata)."""
import struct
import zlib

import numpy as np

DT = {(1, 8): np.uint8, (1, 16): np.uint16, (1, 32): np.uint32, (2, 8): np.int8, (2, 16): np.int16, (2, 32): np.int32,
      (3, 32): np.float32, (3, 64): np.float64}
TYPES = {1: "B", 2: "s", 3: "H", 4: "I", 5: "II", 6: "b", 7: "B", 8: "h", 9: "i", 10: "ii", 11: "f", 12: "d", 16: "Q"}
SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8}


def _lzw(data: bytes) -> bytes:
    """TIFF LZW (MSB-first codes, early change)."""
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    bits, prev = 9, None
    acc, nacc, i, size = 0, 0, 0, len(data)
    while True:
        while nacc < bits and i < size:
            acc = ((acc << 8) | data[i]) & 0xFFFFFFFF
            nacc += 8
            i += 1
        if nacc < bits:
            break
        code = (acc >> (nacc - bits)) & ((1 << bits) - 1)
        nacc -= bits
        if code == 256:
            table = table[:258]
            bits, prev = 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        else:
            entry = table[code] if code < len(table) else prev + prev[:1]
            table.append(prev + entry[:1])
        out += entry
        prev = entry
        nt = len(table) + 1
        bits = 12 if nt >= 2048 else 11 if nt >= 1024 else 10 if nt >= 512 else 9
    return bytes(out)


def _packbits(data: bytes) -> bytes:
    out, i = bytearray(), 0
    while i < len(data):
        n = data[i] if data[i] < 128 else data[i] - 256
        i += 1
        if n >= 0:
            out += data[i:i + n + 1]
            i += n + 1
        elif n != -128:
            out += bytes([data[i]]) * (1 - n)
            i += 1
    return bytes(out)


class GeoTiff:
    def __init__(self, path):
        self.path = path
        self.b = open(path, "rb").read()
        b = self.b
        self.e = "<" if b[:2] == b"II" else ">"
        magic = struct.unpack(self.e + "H", b[2:4])[0]
        self.big = magic == 43
        off = struct.unpack(self.e + ("Q" if self.big else "I"), b[8:16] if self.big else b[4:8])[0]
        self.tags = self._ifd(off)
        t = self.tags
        self.width, self.height = int(t[256][0]), int(t[257][0])
        self.bits = int(t.get(258, [8])[0])
        self.comp = int(t.get(259, [1])[0])
        self.fmt = int(t.get(339, [1])[0])
        self.pred = int(t.get(317, [1])[0])
        self.spp = int(t.get(277, [1])[0])
        self.dtype = np.dtype(DT[(self.fmt, self.bits)]).newbyteorder(self.e)
        sc = t.get(33550, [1, 1, 0])
        tp = t.get(33922, [0, 0, 0, 0, 0, 0])
        self.res = (float(sc[0]), float(sc[1]))
        self.origin = (float(tp[3]) - float(tp[0]) * self.res[0], float(tp[4]) + float(tp[1]) * self.res[1])
        nd = t.get(42113)
        try:
            self.nodata = float(nd.strip("\x00 ")) if isinstance(nd, str) else None
        except ValueError:
            self.nodata = None
        self.epsg, self.geographic = None, False
        gk = t.get(34735)
        if gk:
            for i in range(4, 4 + 4 * int(gk[3]), 4):
                key, loc, cnt, val = (int(x) for x in gk[i:i + 4])
                if key == 3072 and loc == 0:
                    self.epsg = val
                elif key == 2048 and loc == 0 and self.epsg is None:
                    self.epsg, self.geographic = val, True
                elif key == 1024 and loc == 0:
                    self.geographic = val == 2
        self._arr = None

    def _ifd(self, off):
        e, b = self.e, self.b
        n = struct.unpack(e + ("Q" if self.big else "H"), b[off:off + (8 if self.big else 2)])[0]
        base, step = off + (8 if self.big else 2), 20 if self.big else 12
        tags = {}
        for i in range(n):
            p = base + i * step
            if self.big:
                tag, typ, cnt = struct.unpack(e + "HHQ", b[p:p + 12])
                vo = p + 12
                inline = SIZES.get(typ, 1) * cnt <= 8
                voff = vo if inline else struct.unpack(e + "Q", b[vo:vo + 8])[0]
            else:
                tag, typ, cnt = struct.unpack(e + "HHI", b[p:p + 8])
                vo = p + 8
                inline = SIZES.get(typ, 1) * cnt <= 4
                voff = vo if inline else struct.unpack(e + "I", b[vo:vo + 4])[0]
            raw = b[voff:voff + SIZES.get(typ, 1) * cnt]
            if typ == 2:
                tags[tag] = raw.decode("latin-1")
            elif typ in (5, 10):
                v = struct.unpack(e + TYPES[typ][0] * (2 * cnt), raw)
                tags[tag] = [v[k] / v[k + 1] if v[k + 1] else 0 for k in range(0, len(v), 2)]
            else:
                tags[tag] = list(struct.unpack(e + TYPES.get(typ, "B") * cnt, raw))
        return tags

    def _decode(self, data):
        if self.comp == 1:
            return data
        if self.comp in (8, 32946):
            return zlib.decompress(data)
        if self.comp == 5:
            return _lzw(data)
        if self.comp == 32773:
            return _packbits(data)
        raise ValueError(f"unsupported TIFF compression {self.comp}")

    def read(self):
        """The full first band as a 2-D array (cached)."""
        if self._arr is not None:
            return self._arr
        import hashlib
        import os
        cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache", "rasters")
        key = hashlib.sha1(f"{os.path.basename(self.path)}:{len(self.b)}".encode()).hexdigest()[:16]
        cpath = os.path.join(cache, key + ".npy")
        if os.path.exists(cpath):
            self._arr = np.load(cpath)
            return self._arr
        arr = self._read()
        try:
            os.makedirs(cache, exist_ok=True)
            np.save(cpath, arr)
        except OSError:
            pass
        self._arr = arr
        return arr

    def _read(self):
        t = self.tags
        W, H = self.width, self.height
        arr = np.zeros((H, W), dtype=self.dtype.newbyteorder("="))
        if 322 in t:
            tw, th = int(t[322][0]), int(t[323][0])
            offs, cnts = t[324], t[325]
            across = (W + tw - 1) // tw
            for k, (o, c) in enumerate(zip(offs, cnts)):
                tile = np.frombuffer(self._decode(self.b[o:o + c]), dtype=self.dtype)[: tw * th * self.spp]
                tile = tile.reshape(th, tw, self.spp)[:, :, 0] if self.spp > 1 else tile.reshape(th, tw)
                if self.pred == 2:
                    tile = np.cumsum(tile, axis=1, dtype=tile.dtype)
                r, cc = divmod(k, across)
                y, x = r * th, cc * tw
                h, w = min(th, H - y), min(tw, W - x)
                arr[y:y + h, x:x + w] = tile[:h, :w]
        else:
            rps = int(t.get(278, [H])[0])
            y = 0
            for o, c in zip(t[273], t[279]):
                strip = np.frombuffer(self._decode(self.b[o:o + c]), dtype=self.dtype)
                rows = min(rps, H - y)
                strip = strip[: rows * W * self.spp].reshape(rows, W, self.spp)[:, :, 0] if self.spp > 1 else strip[: rows * W].reshape(rows, W)
                if self.pred == 2:
                    strip = np.cumsum(strip, axis=1, dtype=strip.dtype)
                arr[y:y + rows] = strip
                y += rows
        return arr

    def centers(self):
        """x (columns) and y (rows) coordinates of pixel centres."""
        x = self.origin[0] + (np.arange(self.width) + 0.5) * self.res[0]
        y = self.origin[1] - (np.arange(self.height) + 0.5) * self.res[1]
        return x, y

    def describe(self) -> str:
        return (f"{self.width}x{self.height} pixels, {self.dtype.name}, pixel size {self.res[0]:g} x {self.res[1]:g} "
                f"{'degrees' if self.geographic else 'map units'}, origin (top-left) {self.origin[0]:.6f}, {self.origin[1]:.6f}, "
                f"EPSG {self.epsg}, nodata {self.nodata}")
