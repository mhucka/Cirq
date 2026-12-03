# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from typing import cast, NamedTuple, TYPE_CHECKING

import matplotlib.font_manager
import matplotlib.textpath

if TYPE_CHECKING:
    import cirq

FONT = matplotlib.font_manager.FontProperties()
EMPTY_MOMENT_COLWIDTH = float(21)  # assumed default column width
# Base Cirq quantum control prefixes: '@' (standard / SumOfProducts), '(-@)'
# (negated-Z PauliInteractionGate), or '(0)'/'(0,1)' (ProductOfSums), followed
# only by end-of-string or a wrapper/name delimiter ('[' or '('), never '^'.
_CONTROL_PREFIX_RE = re.compile(r'^(?:@|\(-@\)|\(\d+(?:,\d+)*\))(?=$|[\[(])')
_CONTROL_EXPONENT_RE = re.compile(r'[@)\]]\^')


def _strip_virtual_tags(text: str) -> str:
    # https://github.com/quantumlib/Cirq/issues/2905
    return text.replace('[<virtual>]', '').replace('[cirq.VirtualTag()]', '')


# Half-spacing between paired strokes of a doubled line; paired with
# stroke-width="1" this leaves a 2 px gap so the two lines stay visually distinct.
DOUBLED_LINE_OFFSET = 1.5
_METER_REF_BOX_SIZE = 40.0
_METER_KEY_FONTSIZE = 10
# Match plain ('M') and non-whitespace keyed ("M('key')") measurement labels.
# Use \A/\Z instead of ^/$ so trailing newlines are rejected, and leave
# annotated variants (!M, ?M, M(''), M(X), M[tag]) as boxed text.
_MEASUREMENT_RE = re.compile(r"\AM(?:\('(.*\S.*)'\))?\Z")


def fixup_text(text: str) -> str:
    if '\n' in text:
        # https://github.com/quantumlib/Cirq/issues/4499
        # TODO: Visualize Custom MatrixGate
        return '?'
    text = _strip_virtual_tags(text)
    text = text.replace('&', '&amp;')
    text = text.replace('<', '&lt;').replace('>', '&gt;')
    return text


def _is_quantum_control_symbol(text: str) -> bool:
    """Return True if `text` is a Cirq quantum control symbol without an exponent."""
    return (
        '\n' not in text
        and _CONTROL_PREFIX_RE.match(text) is not None
        and text[-1] in '@)]'
        and _CONTROL_EXPONENT_RE.search(text) is None
    )


def _controlled_x_targets(tdd: cirq.TextDiagramDrawer) -> set[tuple[float, float]]:
    """Return `(x, y)` coordinates of single-target quantum-controlled `X` cells.

    Operates purely on `TextDiagramDrawer` symbols so `svg.py` stays decoupled
    from `cirq.ops` and supports direct `tdd_to_svg` callers. Requires strictly
    one `'X'` and at least one quantum control on a vertical connector span
    (allowing classical-control `'^'` markers alongside quantum controls, while
    keeping purely classical `X` and multi-`'X'` spans boxed).
    """
    by_col: dict[float, list[tuple[float, str]]] = defaultdict(list)
    for (xi, yi), entry in tdd.entries.items():
        if xi != 0 and (text := _strip_virtual_tags(entry.text)):
            by_col[xi].append((yi, text))

    targets: set[tuple[float, float]] = set()
    for line in tdd.vertical_lines:
        if line.x == 0 or line.y1 == line.y2:
            continue
        y_lo, y_hi = min(line.y1, line.y2), max(line.y1, line.y2)
        span = [(yi, text) for yi, text in by_col.get(line.x, ()) if y_lo <= yi <= y_hi]
        x_ys = [yi for yi, text in span if text == 'X']
        controls = [text for _, text in span if text not in ('X', '^')]
        if len(x_ys) == 1 and controls and all(_is_quantum_control_symbol(t) for t in controls):
            targets.add((line.x, x_ys[0]))
    return targets


def _get_text_width(t: str, fontsize: int = 14) -> float:
    t = fixup_text(t)
    if t == '':  # in case of an empty moment or virtual-tag-only entry
        return EMPTY_MOMENT_COLWIDTH
    tp = matplotlib.textpath.TextPath((0, 0), t, size=fontsize, prop=FONT)
    bb = tp.get_extents()
    return bb.width + 10


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = 'black',
    strokewidth: float = 1,
    *,
    doubled: bool = False,
) -> str:
    """Draw an SVG <line> segment, or two parallel segments if doubled.

    When `doubled` is True, assumes an axis-aligned segment and returns two
    concatenated `<line>` elements offset by ±DOUBLED_LINE_OFFSET along the
    perpendicular axis. Callers must ensure `strokewidth < 2 * DOUBLED_LINE_OFFSET`
    to preserve a visible gap between the paired lines.
    """
    if doubled:
        # Lines in circuit diagrams are axis-aligned; offset perpendicular to the line.
        dx, dy = (0.0, DOUBLED_LINE_OFFSET) if y1 == y2 else (DOUBLED_LINE_OFFSET, 0.0)
        return _line(
            x1 - dx, y1 - dy, x2 - dx, y2 - dy, stroke=stroke, strokewidth=strokewidth
        ) + _line(x1 + dx, y1 + dy, x2 + dx, y2 + dy, stroke=stroke, strokewidth=strokewidth)
    return (
        f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" '
        f'stroke="{stroke}" stroke-width="{strokewidth}" />'
    )


def _rect(
    x: float,
    y: float,
    boxwidth: float,
    boxheight: float,
    fill: str = 'none',
    strokewidth: float = 1,
) -> str:
    """Draw an SVG <rect> rectangle."""
    return (
        f'<rect x="{x}" y="{y}" width="{boxwidth}" height="{boxheight}" '
        f'stroke="black" fill="{fill}" stroke-width="{strokewidth}" />'
    )


class _MeterStyle(NamedTuple):
    scale: float
    key_fontsize: int


def _meter_style(ref_boxwidth: float, ref_boxheight: float) -> _MeterStyle:
    """Compute uniform meter icon scale and clamped key label font size."""
    scale = min(ref_boxwidth, ref_boxheight) / _METER_REF_BOX_SIZE
    return _MeterStyle(scale=scale, key_fontsize=max(1, round(_METER_KEY_FONTSIZE * scale)))


def _meter(x: float, y: float, scale: float = 1.0, strokewidth: float = 1) -> str:
    """Draw an SVG meter symbol (arc and needle) relative to center (x, y).

    Coordinates are calibrated to a 40x40 gate box at `scale=1.0` and scale
    proportionally for other box sizes.
    """
    r = 16 * scale
    return (
        f'<path d="M {x - 14 * scale} {y - 1 * scale} A {r} {r} 0 0 1 {x + 14 * scale} '
        f'{y - 1 * scale} M {x} {y + 7 * scale} L {x + 12 * scale} {y - 12 * scale}" '
        f'fill="none" stroke="black" stroke-width="{strokewidth}" />'
    )


def _render_measurement(x: float, y: float, key: str | None, style: _MeterStyle) -> list[str]:
    """Render a meter icon and optional key label centered in a gate box at (x, y)."""
    if key is None:
        return [_meter(x, y, style.scale)]
    # Shift the meter upward and place the key below it so both fit within the
    # 40x40 reference box (needle spans [-12, +7] relative to meter center).
    return [
        _meter(x, y - 3.5 * style.scale, style.scale),
        _text(x, y + 12.5 * style.scale, key, fontsize=style.key_fontsize),
    ]


def _subtract_intervals(
    start: float, end: float, cutouts: Iterable[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return ascending sub-intervals of [min(start, end), max(start, end)] outside all cutouts."""
    cursor, limit = min(start, end), max(start, end)
    segments: list[tuple[float, float]] = []
    for c_start, c_end in sorted(cutouts):
        if c_start >= c_end or c_end <= cursor or c_start >= limit:
            continue
        if cursor < c_start:
            segments.append((cursor, c_start))
        cursor = max(cursor, c_end)
    if cursor < limit:
        segments.append((cursor, limit))
    return segments


def _text(x: float, y: float, text: str, fontsize: int = 14):
    """Draw SVG <text> text."""
    return (
        f'<text x="{x}" y="{y}" dominant-baseline="middle" '
        f'text-anchor="middle" font-size="{fontsize}px" '
        f'font-family="{FONT}">{fixup_text(text)}</text>'
    )


def _circled_plus(x: float, y: float, boxwidth: float, boxheight: float) -> tuple[str, float]:
    """Draw a transparent circled-plus (⊕) SVG symbol centered at (x, y) and return its radius."""
    # At default 40x40 cells: diameter=18px (r=9px, matching 18px box letters), stroke=2px.
    scale = min(boxwidth, boxheight)
    r = round(0.225 * scale, 2)
    sw = round(0.05 * scale, 2)
    cx, cy = round(x, 2), round(y, 2)
    svg = (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="black" fill="none" stroke-width="{sw}" />'
        f'<line x1="{round(cx - r, 2)}" y1="{cy}" x2="{round(cx + r, 2)}" y2="{cy}" '
        f'stroke="black" stroke-width="{sw}" />'
        f'<line x1="{cx}" y1="{round(cy - r, 2)}" x2="{cx}" y2="{round(cy + r, 2)}" '
        f'stroke="black" stroke-width="{sw}" />'
    )
    return svg, r


def _fit_horizontal(
    tdd: cirq.TextDiagramDrawer, ref_boxwidth: float, col_padding: float, key_fontsize: int
) -> tuple[list[float], list[float]]:
    """Figure out the horizontal spacing of columns to fit everything in.

    Returns:
        col_starts: a list of where (in pixels) each column starts.
        col_widths: a list of each column's width in pixels
    """
    max_xi = max(xi for xi, _ in tdd.entries.keys())
    max_xi = max(max_xi, max(cast(int, xi2) for _, _, xi2, _, _ in tdd.horizontal_lines))
    col_widths = [0.0] * (max_xi + 2)
    for (xi, _), v in tdd.entries.items():
        if xi != 0 and (m := _MEASUREMENT_RE.match(_strip_virtual_tags(v.text))):
            key = m.group(1)
            tw = ref_boxwidth if key is None else _get_text_width(key, fontsize=key_fontsize)
        else:
            tw = _get_text_width(v.text)
        if tw > col_widths[xi]:
            col_widths[xi] = max(ref_boxwidth, tw)

    for i in range(len(col_widths)):
        # horizontal_padding seems to only zero-out certain paddings
        # we use col_padding as a default
        padding = tdd.horizontal_padding.get(i, col_padding)
        col_widths[i] += padding

    col_starts = [0.0]
    for i in range(1, max_xi + 3):
        col_starts.append(col_starts[i - 1] + col_widths[i - 1])

    return col_starts, col_widths


def _fit_vertical(
    tdd: cirq.TextDiagramDrawer, ref_boxheight: float, row_padding: float
) -> tuple[list[float], list[float], dict[float, int]]:
    """Return data structures used to turn tdd vertical coordinates into
    well-spaced SVG coordinates.

    The eagle eyed coder may notice that this function is very
    similar to `_fit_horizontal`. That function was written first
    because horizontal spacing is very important for being able
    to see all the gates but vertical spacing is just for aesthetics.
    It wasn't until this function was written that I (mpharrigan)
    noticed that -- unlike the x-coordinates (which are all integers) --
    y-coordinates come in half-integers. Please use yi_map to convert
    TextDiagramDrawer y-values to y indices which can be used to index
    into row_starts and row_heights.

    See gh-2313 to track this (and other) hacks that could be improved.

    Returns:
        row_starts: A list that maps y indices to the starting y position
            (in SVG px)
        row_heights: A list that maps y indices to the height of each row
            (in SVG px). Y-index `yi` goes from row_starts[yi] to
            row_starts[yi] + row_heights[yi]
        yi_map:
            A mapping from half-integer TextDiagramDrawer coordinates
            to integer y indices. Apply this mapping before indexing into
            the former two return values (ie row_starts and row_heights)
    """
    # Note: y values come as half integers. Map to integers
    all_yis = sorted(
        {yi for _, yi in tdd.entries.keys()}
        | {yi1 for _, yi1, _, _, _ in tdd.vertical_lines}
        | {yi2 for _, _, yi2, _, _ in tdd.vertical_lines}
        | {yi for yi, _, _, _, _ in tdd.horizontal_lines}
    )
    yi_map = {yi: i for i, yi in enumerate(all_yis)}

    max_yi = max(yi_map[yi] for yi in all_yis)
    row_heights = [0.0] * (max_yi + 2)
    for _, yi in tdd.entries.keys():
        yi = yi_map[yi]
        row_heights[yi] = max(ref_boxheight, row_heights[yi])

    for yi_float in all_yis:
        row_heights[yi_map[yi_float]] += row_padding

    row_starts = [0.0]
    for i in range(1, max_yi + 3):
        row_starts.append(row_starts[i - 1] + row_heights[i - 1])

    return row_starts, row_heights, yi_map


def _debug_spacing(col_starts, row_starts):  # pragma: no cover
    """Return a string suitable for inserting inside an <svg> tag that
    draws green lines where columns and rows start. This is very useful
    if you're developing this code and are debugging spacing issues.
    """
    t = ''
    for i, cs in enumerate(col_starts):
        t += (
            f'<line id="cs-{i}" '
            f'x1="{cs}" x2="{cs}" y1="0" y2="{row_starts[-1]}" '
            f'stroke="green" stroke-width="1" />'
        )
    for i, rs in enumerate(row_starts):
        t += (
            f'<line id="rs-{i}" '
            f'x1="0" x2="{col_starts[-1]}" y1="{rs}" y2="{rs}" '
            f'stroke="green" stroke-width="1" />'
        )
    return t


def _render_entries(
    tdd: cirq.TextDiagramDrawer,
    col_starts: list[float],
    col_widths: list[float],
    row_starts: list[float],
    row_heights: list[float],
    yi_map: dict[float, int],
    ref_boxheight: float,
    col_padding: float,
    meter_style: _MeterStyle,
) -> tuple[list[str], dict[int, list[tuple[float, float]]], dict[int, list[tuple[float, float]]]]:
    """Render diagram entries and collect per-row and per-column wire cutouts."""
    row_cutouts: defaultdict[int, list[tuple[float, float]]] = defaultdict(list)
    col_cutouts: defaultdict[int, list[tuple[float, float]]] = defaultdict(list)
    parts: list[str] = []

    controlled_x_targets = _controlled_x_targets(tdd)
    for (xi, raw_yi), v in tdd.entries.items():
        yi = yi_map[raw_yi]
        x = col_starts[xi] + col_widths[xi] / 2
        y = row_starts[yi] + row_heights[yi] / 2
        boxheight = ref_boxheight
        boxwidth = col_widths[xi] - tdd.horizontal_padding.get(xi, col_padding)

        # Pass-through symbols let wires cross underneath without clipping.
        clean_text = _strip_virtual_tags(v.text)
        if xi != 0:
            match clean_text:
                case '@':
                    parts.append(f'<circle cx="{x}" cy="{y}" r="{ref_boxheight / 8}" />')
                    continue
                case '×':
                    parts.append(_text(x, y + 1.5, '×', fontsize=20))
                    continue
                case '':
                    continue
            if (xi, raw_yi) in controlled_x_targets:
                cx, cy = round(x, 2), round(y, 2)
                symbol, r = _circled_plus(cx, cy, boxwidth, boxheight)
                row_cutouts[yi].append((round(cx - r, 2), round(cx + r, 2)))
                col_cutouts[xi].append((round(cy - r, 2), round(cy + r, 2)))
                parts.append(symbol)
                continue

        boxx = x - boxwidth / 2
        boxy = y - boxheight / 2
        row_cutouts[yi].append((boxx, boxx + boxwidth))
        col_cutouts[xi].append((boxy, boxy + boxheight))

        if xi == 0:
            # Qubits omit a <rect> but still register a cutout so wires start after the label.
            parts.append(_text(x, y, v.text))
            continue

        parts.append(_rect(boxx, boxy, boxwidth, boxheight))
        if m := _MEASUREMENT_RE.match(clean_text):
            parts.extend(_render_measurement(x, y, m.group(1), meter_style))
        else:
            fontsize = 14 if len(v.text) > 1 and '\n' not in v.text else 18
            parts.append(_text(x, y, v.text, fontsize=fontsize))

    return parts, row_cutouts, col_cutouts


def tdd_to_svg(
    tdd: cirq.TextDiagramDrawer,
    ref_boxwidth: float = 40,
    ref_boxheight: float = 40,
    col_padding: float = 20,
    row_padding: float = 10,
) -> str:
    meter_style = _meter_style(ref_boxwidth, ref_boxheight)
    row_starts, row_heights, yi_map = _fit_vertical(
        tdd=tdd, ref_boxheight=ref_boxheight, row_padding=row_padding
    )
    col_starts, col_widths = _fit_horizontal(
        tdd=tdd,
        ref_boxwidth=ref_boxwidth,
        col_padding=col_padding,
        key_fontsize=meter_style.key_fontsize,
    )

    # Render entries first so wire segments can be clipped around transparent
    # boxes and qubit labels instead of relying on opaque white fills to hide wires.
    entry_parts, row_cutouts, col_cutouts = _render_entries(
        tdd=tdd,
        col_starts=col_starts,
        col_widths=col_widths,
        row_starts=row_starts,
        row_heights=row_heights,
        yi_map=yi_map,
        ref_boxheight=ref_boxheight,
        col_padding=col_padding,
        meter_style=meter_style,
    )

    svg_header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{col_starts[-1]}" height="{row_starts[-1]}">'
    )
    svg_parts: list[str] = [svg_header]

    # Developers: uncomment below to draw green lines to debug
    #             col_starts and row_starts
    # svg_parts.append(_debug_spacing(col_starts, row_starts))

    for raw_yi, xi1, xi2, _, doubled in tdd.horizontal_lines:
        xi1 = cast(int, xi1)
        xi2 = cast(int, xi2)
        x1 = col_starts[xi1] + col_widths[xi1] / 2
        x2 = col_starts[xi2] + col_widths[xi2] / 2

        yi = yi_map[raw_yi]
        y = row_starts[yi] + row_heights[yi] / 2

        for seg_x1, seg_x2 in _subtract_intervals(x1, x2, row_cutouts.get(yi, ())):
            svg_parts.append(_line(seg_x1, y, seg_x2, y, doubled=doubled))

    for raw_xi, yi1, yi2, _, doubled in tdd.vertical_lines:
        yi1 = yi_map[yi1]
        yi2 = yi_map[yi2]
        y1 = row_starts[yi1] + row_heights[yi1] / 2
        y2 = row_starts[yi2] + row_heights[yi2] / 2

        xi = cast(int, raw_xi)
        x = col_starts[xi] + col_widths[xi] / 2

        for seg_y1, seg_y2 in _subtract_intervals(y1, y2, col_cutouts.get(xi, ())):
            # Use stroke-width="1" for doubled lines so the paired lines stay separated by a gap.
            svg_parts.append(
                _line(x, seg_y1, x, seg_y2, strokewidth=1 if doubled else 3, doubled=doubled)
            )

    svg_parts.extend(entry_parts)
    svg_parts.append('</svg>')
    return ''.join(svg_parts)


def _validate_circuit(circuit: cirq.Circuit):
    if len(circuit) == 0:
        raise ValueError("Can't draw SVG diagram for empty circuits")


class SVGCircuit:
    """A wrapper around cirq.Circuit to enable rich display in a Jupyter
    notebook.

    Jupyter will display the result of the last line in a cell. Often,
    this is repr(o) for an object. This class defines a magic method
    which will cause the circuit to be displayed as an SVG image.
    """

    def __init__(self, circuit: cirq.Circuit):
        self.circuit = circuit

    def _repr_svg_(self) -> str:
        return circuit_to_svg(self.circuit)


def circuit_to_svg(circuit: cirq.Circuit) -> str:
    """Render a circuit as SVG."""
    _validate_circuit(circuit)
    tdd = circuit.to_text_diagram_drawer(transpose=False)
    if len(tdd.horizontal_lines) == 0:  # in circuits with no non-empty moments,return a blank SVG
        return '<svg></svg>'
    return tdd_to_svg(tdd)
