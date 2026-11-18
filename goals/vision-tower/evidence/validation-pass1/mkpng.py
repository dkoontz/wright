"""PNG tools with no third-party deps.

  mkpng.py out.png W H R,G,B [--noise]     solid (optionally noisy) image
  mkpng.py out.png W H R,G,B TEXT...       big blocky text on a solid background
  mkpng.py info out.png                    print size and mean color
"""
import struct
import sys
import zlib

FONT = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "G": "01110 10001 10000 10111 10001 10001 01110",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "I": "11111 00100 00100 00100 00100 00100 11111",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 10000 11110 00001 00001 11110",
    "6": "01110 10000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 00100 00100 00100",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00001 01110",
    " ": "00000 00000 00000 00000 00000 00000 00000",
}


def chunk(tag, data):
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def write_png(path, w, h, pixel):
    """pixel(x, y) -> (r, g, b)."""
    raw = b"".join(
        b"\x00" + b"".join(bytes(pixel(x, y)) for x in range(w)) for y in range(h)
    )
    body = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    open(path, "wb").write(body)
    print(f"{path} {w}x{h} {len(body)} bytes")


def text_image(w, h, bg, text):
    """Background bg, white blocky text centered, scaled to the image."""
    scale = max(2, min(h // 24, (w * 3) // (40 * len(text) + 8)))
    glyph_w, glyph_h = 6 * scale, 7 * scale
    lines = text.split("|")
    lw = max(len(ln) for ln in lines) * glyph_w
    lh = len(lines) * glyph_h
    ox, oy = (w - lw) // 2, (h - lh) // 2

    def pixel(x, y):
        ty = (y - oy) // glyph_h
        tx = (x - ox) // glyph_w
        if 0 <= ty < len(lines) and 0 <= tx < len(lines[ty]):
            code = FONT.get(lines[ty][tx].upper(), FONT[" "]).split()
            rows = (y - oy) % glyph_h // scale
            cols = (x - ox) % glyph_w // scale
            if rows < 7 and cols < 5 and code[rows][cols] == "1":
                return (255, 255, 255)
        return bg

    return pixel


def info(path):
    data = open(path, "rb").read()
    w, h = struct.unpack(">II", data[16:24])
    idat = b""
    pos = 8
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos : pos + 4])
        tag = data[pos + 4 : pos + 8]
        if tag == b"IDAT":
            idat += data[pos + 8 : pos + 8 + n]
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = w * 3 + 1
    # Unfilter enough rows to sample the mean color.
    prev = bytearray(w * 3)
    total = [0, 0, 0]
    count = 0
    for y in range(h):
        row = bytearray(raw[y * stride + 1 : y * stride + 1 + w * 3])
        ft = raw[y * stride]
        for x in range(w * 3):
            a = row[x - 3] if x >= 3 else 0
            b = prev[x]
            c = prev[x - 3] if x >= 3 else 0
            if ft == 1:
                row[x] = (row[x] + a) & 255
            elif ft == 2:
                row[x] = (row[x] + b) & 255
            elif ft == 3:
                row[x] = (row[x] + (a + b) // 2) & 255
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[x] = (row[x] + pred) & 255
            if (x % 3 == 0) and (x // 3) % 8 == 0 and y % 8 == 0:
                total[0] += row[x]
                total[1] += row[x + 1]
                total[2] += row[x + 2]
                count += 1
        prev = row
    print(f"{path}: {w}x{h} mean rgb = {tuple(t // count for t in total)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "info":
        info(args[1])
        sys.exit()
    out, w, h = args[0], int(args[1]), int(args[2])
    rgb = tuple(int(c) for c in args[3].split(","))
    rest = args[4:]
    if rest and rest[0] == "--noise":
        write_png(out, w, h, lambda x, y: ((x * 37 + y * 11) % 256, (x * 13) % 256, (y * 29) % 256))
    elif rest:
        write_png(out, w, h, text_image(w, h, rgb, rest[0]))
    else:
        write_png(out, w, h, lambda x, y: rgb)
