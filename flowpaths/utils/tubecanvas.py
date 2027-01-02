"""
Curves and shapes for the tube maps (see `tubemap.py`), and their output as SVG and PDF files, without other packages.

A shape is a list of pieces: pairs of a kind and a curve or a list of points. All coordinates are in pixels, and the y-coordinates grow downwards.
"""

import math
import re
import zlib

# the widths of the characters 32 to 126 of the font Helvetica, in thousandths of the font size
_WIDTHS = ([278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278] + [556] * 10 + [278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667]
           + [556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556]
           + [333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584])


def text_width(s, size):
    return sum(_WIDTHS[ord(c) - 32] if 32 <= ord(c) < 127 else 584 for c in s) * size / 1000


class Curve:
    """
    A smooth curve of lines and arcs, which starts at a point, in a direction. Its parts are pairs `(turn, size)`: an arc with its angle (positive if it turns to the right)
    and its radius, or a line with the angle 0 and its length. So the curves that are parallel to it are exact.
    """

    def __init__(self, x, y, angle=0.0):
        self.x, self.y, self.angle, self.parts = x, y, angle, []

    def line(self, length):
        if abs(length) > 1e-9:
            self.parts.append((0.0, length))
        return self

    def arc(self, turn, radius):
        self.parts.append((turn, radius))
        return self

    def shift(self, forward, right, radii=None):
        """
        Goes forward and to the right (to the left, if negative), and ends in the same direction: two arcs, with a line between them if this is steep. The radii of the arcs can
        be given; they are used if there is enough space.
        """
        side, right = (1 if right > 0 else -1), abs(right)
        if right < 1e-6:
            return self.line(forward)
        if radii and min(radii) > 0:
            r = sum(radii)
            square = forward ** 2 + right ** 2 - 2 * right * r
            if square >= 0:
                length = math.sqrt(square)
                turn = math.atan2(right - r, forward) + math.atan2(r, length)
                return self.arc(side * turn, radii[0]).line(length).arc(-side * turn, radii[1])
        if right <= forward:
            turn, radius, length = 2 * math.atan2(right, forward), (forward ** 2 + right ** 2) / (4 * right), 0.0
        else:
            turn, radius, length = math.pi / 2, forward / 2, right - forward
        return self.arc(side * turn, radius).line(length).arc(-side * turn, radius)

    def offset(self, d):
        """The parallel curve at distance d on the right-hand side (this is below, for a curve that goes to the right)"""
        curve = Curve(self.x - d * math.sin(self.angle), self.y + d * math.cos(self.angle), self.angle)
        curve.parts = [(turn, size - d * math.copysign(1, turn)) if turn else (turn, size) for turn, size in self.parts]
        return curve

    def corners(self):
        """`(x, y, angle, turn, size)` at the start of every part, and at the end of the curve (with the turn and the size 0)"""
        x, y, angle = self.x, self.y, self.angle
        for turn, size in self.parts:
            yield x, y, angle, turn, size
            x, y, angle = _move(x, y, angle, turn, size)
        yield x, y, angle, 0.0, 0.0

    def end(self):
        *_, (x, y, angle, _, _) = self.corners()
        return x, y, angle

    def reversed(self):
        x, y, angle = self.end()
        curve = Curve(x, y, angle + math.pi)
        curve.parts = [(-turn, size) for turn, size in reversed(self.parts)]
        return curve

    def extended(self, before, after):
        """With lines of the given lengths at both ends"""
        curve = Curve(self.x - before * math.cos(self.angle), self.y - before * math.sin(self.angle), self.angle).line(before)
        curve.parts += self.parts
        return curve.line(after)

    def length(self):
        return sum(abs(turn * size) if turn else size for turn, size in self.parts)

    def at(self, t):
        """`(x, y, angle)` at the fraction t of the length"""
        rest = t * self.length()
        for x, y, angle, turn, size in self.corners():
            length = abs(turn * size) if turn else size
            if rest <= length and length > 0:
                return _move(x, y, angle, turn * rest / length, size) if turn else _move(x, y, angle, 0.0, rest)
            rest -= length
        return self.end()

    def sample(self, step=4.0):
        """`(x, y, angle)` at distances of at most `step`"""
        for x, y, angle, turn, size in self.corners():
            n = math.ceil((abs(turn * size) if turn else size) / step) or 1
            for i in range(n):
                yield _move(x, y, angle, turn * i / n, size) if turn else _move(x, y, angle, 0.0, size * i / n)


def _move(x, y, angle, turn, size):
    if not turn:
        return x + size * math.cos(angle), y + size * math.sin(angle), angle
    s = math.copysign(1, turn) * size
    return x + s * (math.sin(angle + turn) - math.sin(angle)), y - s * (math.cos(angle + turn) - math.cos(angle)), angle + turn


# ---------------------------------------------------------------------- shapes


def line(*curves):
    """An open line along curves, of which every one starts at the end of the one before"""
    return [("move" if i == 0 else "go on", curve) for i, curve in enumerate(curves)]


def band(upper, lower):
    """The closed area between two lists of curves, of which every one starts at the end of the one before"""
    return line(*upper) + [("line" if i == 0 else "go on", curve.reversed()) for i, curve in enumerate(reversed(lower))] + [("close", None)]


def box(x, y, width, height, radius=0.0):
    radius = min(radius, width / 2, height / 2)
    if radius <= 0:
        return polygon((x, y), (x + width, y), (x + width, y + height), (x, y + height))
    curve = Curve(x + radius, y)
    for length in (width, height, width, height):
        curve.line(length - 2 * radius).arc(math.pi / 2, radius)
    return [("move", curve), ("close", None)]


def polygon(*points):
    return [("points", points), ("close", None)]


def segments(*lists):
    """Lines through points"""
    return [("points", points) for points in lists]


def _bounds(shape):
    points = []
    for kind, x in shape:
        points += x if kind == "points" else [p[:2] for p in x.sample(8)] if x is not None else []
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _n(x):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


# ---------------------------------------------------------------------- files


class SVGCanvas:
    """Collects the elements of an SVG file. The coordinates of a text are those of its anchor, at the middle of its height."""

    def __init__(self, theme):
        self.theme, self.items, self.hatched = theme, [], False
        self.pattern = "hatch-" + theme["error"].strip("#")  # a page can contain drawings with different themes

    def _data(self, shape):
        out = []
        for kind, x in shape:
            if kind == "close":
                out.append("Z")
            elif kind == "points":
                out.append("M" + "L".join(f"{_n(a)} {_n(b)}" for a, b in x))
            else:
                if kind != "go on":
                    out.append(("M" if kind == "move" else "L") + f"{_n(x.x)} {_n(x.y)}")
                corners = list(x.corners())
                for (_, _, _, turn, size), (a, b, *_) in zip(corners, corners[1:]):
                    r = _n(abs(size))
                    out.append(f"A{r} {r} 0 0 {1 if turn > 0 else 0} {_n(a)} {_n(b)}" if turn else f"L{_n(a)} {_n(b)}")
        return "".join(out)

    def shape(self, shape, fill=None, stroke=None, width=1.0, dash=None, hatch=False, title=None, attributes=""):
        if hatch:
            self.hatched, fill = True, f"url(#{self.pattern})"
        a = f' fill="{fill or "none"}"' + (f' stroke="{stroke}" stroke-width="{_n(width)}"' if stroke else "") + (f' stroke-dasharray="{dash[0]} {dash[1]}"' if dash else "") + attributes
        self.items.append(f'<path d="{self._data(shape)}"{a}' + (f"><title>{escape(title)}</title></path>" if title else "/>"))

    def text(self, x, y, s, size, fill, anchor="middle", bold=False, upwards=False, halo=None, attributes=""):
        y0 = size * .36  # from the middle of the height of the digits and capitals to the baseline
        place = f'transform="translate({_n(x + y0)} {_n(y)}) rotate(-90)"' if upwards else f'x="{_n(x)}" y="{_n(y + y0)}"'
        a = (' font-weight="bold"' if bold else "") + (f' stroke="{halo}" stroke-width="{_n(size * .25)}" stroke-linejoin="round" paint-order="stroke"' if halo else "") + attributes
        self.items.append(f'<text {place} font-size="{_n(size)}" fill="{fill}" text-anchor="{anchor}"{a}>{escape(s)}</text>')

    def document(self, left, top, width, height, title="", transparent=False):
        t, size = self.theme, f'width="{_n(width)}" height="{_n(height)}"'
        pattern = (f'<defs><pattern id="{self.pattern}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" fill="{t["background"]}" '
                   f'fill-opacity="{t["hatch"]}"/><rect width="1.7" height="5" fill="{t["error"]}"/></pattern></defs>') if self.hatched else ""
        page = "" if transparent else f'<rect x="{_n(left)}" y="{_n(top)}" {size} fill="{t["background"]}"/>'
        return (f'<svg xmlns="http://www.w3.org/2000/svg" {size} viewBox="{_n(left)} {_n(top)} {_n(width)} {_n(height)}" role="img" aria-label="{escape(title)}" font-family="Helvetica, Arial, sans-serif">{pattern}'
                f'{page}{"".join(self.items)}</svg>\n')


def escape(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


class PDFCanvas:
    """Collects the drawing operators of a PDF file with one page. The fonts are Helvetica and Helvetica-Bold, which every PDF viewer has, with the characters of Western European languages."""

    LARGEST = 14400  # points: the largest page that all viewers support

    def __init__(self, theme):
        self.theme, self.items = theme, []
        self.missing = set()  # the characters that the fonts do not have

    def _data(self, shape):
        out = []
        for kind, x in shape:
            if kind == "close":
                out.append("h")
            elif kind == "points":
                out += [f"{_n(a)} {_n(b)} {'l' if i else 'm'}" for i, (a, b) in enumerate(x)]
            else:
                if kind != "go on":
                    out.append(f"{_n(x.x)} {_n(x.y)} {'m' if kind == 'move' else 'l'}")
                for a, b, angle, turn, size in x.corners():
                    if not turn:
                        if size:
                            a, b, _ = _move(a, b, angle, turn, size)
                            out.append(f"{_n(a)} {_n(b)} l")
                        continue
                    n = max(math.ceil(abs(turn) / (math.pi / 2) - 1e-6), 1)
                    handle = size * 4 / 3 * math.tan(abs(turn) / n / 4)
                    for _ in range(n):  # an arc of at most 90 degrees, as a Bezier curve
                        c, d, new = _move(a, b, angle, turn / n, size)
                        points = (a + handle * math.cos(angle), b + handle * math.sin(angle), c - handle * math.cos(new), d - handle * math.sin(new), c, d)
                        out.append(" ".join(map(_n, points)) + " c")
                        a, b, angle = c, d, new
        return "\n".join(out)

    @staticmethod
    def _color(color, operator):
        return " ".join(_n(int(color[i:i + 2], 16) / 255) for i in (1, 3, 5)) + " " + operator

    def shape(self, shape, fill=None, stroke=None, width=1.0, dash=None, hatch=False, title=None, attributes=""):
        data, out = self._data(shape), ["q"]
        if hatch:
            x0, y0, x1, y1 = _bounds(shape)
            out += [data, "W n", "q /Hatch gs", self._color(self.theme["background"], "rg"), f"{_n(x0)} {_n(y0)} {_n(x1 - x0)} {_n(y1 - y0)} re f Q", self._color(self.theme["error"], "RG"), "1.7 w"]
            step, height = 5 * math.sqrt(2), y1 - y0
            for i in range(math.ceil((x1 - x0 + height) / step) + 1):
                out.append(f"{_n(x0 - height + i * step)} {_n(y1)} m {_n(x0 + i * step)} {_n(y0)} l")
            out += ["S", "Q q"]
        if fill:
            out.append(self._color(fill, "rg"))
        if stroke:
            out += [self._color(stroke, "RG"), f"{_n(width)} w"] + ([f"[{dash[0]} {dash[1]}] 0 d"] if dash else [])
        if fill or stroke:
            out += [data, "B" if fill and stroke else "f" if fill else "S"]
        self.items += out + ["Q"]

    def text(self, x, y, s, size, fill, anchor="middle", bold=False, upwards=False, halo=None, attributes=""):
        s = s.replace("−", "–").replace("→", "->").replace("≥", ">=")  # these symbols are not in the encoding
        self.missing.update(c for c in s if not c.encode("cp1252", "ignore"))
        start = {"start": 0.0, "middle": .5, "end": 1.0}[anchor] * text_width(s, size)
        x, y, matrix = (x + size * .36, y + start, "0 -1 -1 0") if upwards else (x - start, y + size * .36, "1 0 0 -1")
        code = s.encode("cp1252", "replace").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)").decode("latin-1")
        show = f"{matrix} {_n(x)} {_n(y)} Tm ({code}) Tj"
        out = ["q BT", f"/F{2 if bold else 1} {_n(size)} Tf"]
        if halo:
            out += [self._color(halo, "RG"), f"1 j {_n(size * .25)} w 1 Tr", show, "0 Tr"]
        self.items += out + [self._color(fill, "rg"), show, "ET Q"]

    def document(self, left, top, width, height, title="", transparent=False):
        scale = min(.75, self.LARGEST / max(width, height))  # one pixel is 0.75 points
        page = f"{_n(width * scale)} {_n(height * scale)}"
        content = [f"{scale:.5f} 0 0 {-scale:.5f} {_n(-left * scale)} {_n((top + height) * scale)} cm"] + self.items
        if not transparent:
            content[1:1] = [self._color(self.theme["background"], "rg"), f"{_n(left)} {_n(top)} {_n(width)} {_n(height)} re f"]
        stream = zlib.compress("\n".join(content).encode("latin-1"))
        font = "<< /Type /Font /Subtype /Type1 /BaseFont /{} /Encoding /WinAnsiEncoding >>"
        objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                   f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> /ExtGState << /Hatch << /ca {self.theme['hatch']} >> >> >> >>",
                   None, font.format("Helvetica"), font.format("Helvetica-Bold"), f"<< /Title ({re.sub(r'[^ -~]|[()]', '_', title)}) /Producer (flowpaths) >>".replace("\\", "/")]
        out, places = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
        for i, obj in enumerate(objects):
            places.append(len(out))
            body = f"<< /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode() + stream + b"\nendstream" if obj is None else obj.encode("latin-1")
            out += f"{i + 1} 0 obj\n".encode() + body + b"\nendobj\n"
        start = len(out)
        out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{p:010d} 00000 n \n".encode() for p in places)
        return bytes(out + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 7 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
