"""Headless rendering of Conductor's four-bar loops.

Valid Core loops are expanded by Core, so chord tones and rolled attacks are
drawn like individual notes. Anything Core rejects, such as Gemini-style
number words, falls back to reading each bar's ``notes`` from the public shape
of Core's models, as mappings or model instances.
"""

from __future__ import annotations

import io
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .core_adapter import expanded_loop_notes

SIXTEENTHS_PER_BAR = 16
BAR_COUNT = 4
LOOP_SIXTEENTHS = SIXTEENTHS_PER_BAR * BAR_COUNT
# Shared by the interactive roll and its card thumbnails.
_ROLL_BACKGROUND, _ROLL_BLACK_KEY, _ROLL_BEAT, _ROLL_BAR, _ROLL_TEXT = (
    "#1a1a2e",
    "#252540",
    "#2a2a4a",
    "#4a4a6a",
    "#e0e0e0",
)
_BLACK_KEYS = {1, 3, 6, 8, 10}
MIDI_MIN = 0
MIDI_MAX = 127

_PITCH_CLASSES = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_NUMBER_WORDS = {
    name: number
    for number, name in enumerate(
        (
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
        )
    )
}
_NUMBER_WORDS.update(
    {
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
        "twenty": 20,
        "thirty_two": 32,
        "sixty_four": 64,
    }
)


@dataclass(frozen=True)
class _RenderedNote:
    """A normalized note in global sixteenth-note and MIDI coordinates."""

    start: float
    end: float
    midi: int
    velocity: int


def _mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="python")
        if isinstance(dumped, Mapping):
            return dumped
    attributes = getattr(value, "__dict__", None)
    return attributes if isinstance(attributes, Mapping) else None


def _field(value: Any, name: str, default: Any = None) -> Any:
    payload = _mapping(value)
    if payload is not None and name in payload:
        return payload[name]
    return getattr(value, name, default)


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def _integer(value: Any) -> int | None:
    value = _enum_value(value)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip().lower().replace("-", "_").replace(" ", "_")
        if text in _NUMBER_WORDS:
            return _NUMBER_WORDS[text]
        try:
            parsed = float(text)
        except ValueError:
            return None
        return int(parsed) if parsed.is_integer() else None
    return None


def _pitch_to_midi(pitch: Any, octave: Any) -> int | None:
    pitch = _enum_value(pitch)
    octave_value = _integer(octave)
    if not isinstance(pitch, str) or octave_value is None:
        return None
    match = re.fullmatch(r"\s*([A-Ga-g])([#b♯♭]{0,2})\s*", pitch)
    if match is None:
        return None
    letter, accidental = match.groups()
    accidental = accidental.replace("♯", "#").replace("♭", "b")
    offset = accidental.count("#") - accidental.count("b")
    midi = 12 * (octave_value + 1) + _PITCH_CLASSES[letter.upper()] + offset
    return midi if MIDI_MIN <= midi <= MIDI_MAX else None


def _bars(loop: Any) -> list[Any]:
    payload = _mapping(loop)
    if payload is not None:
        bars = payload.get("bars")
        if isinstance(bars, Sequence) and not isinstance(bars, (str, bytes)):
            return list(bars)[:BAR_COUNT]
    result: list[Any] = []
    for number in range(1, BAR_COUNT + 1):
        bar = _field(loop, f"Bar_{number}")
        if bar is None:
            bar = _field(loop, f"bar_{number}")
        result.append(bar)
    return result


def _bar_notes(loop: Any) -> list[tuple[int, Any]]:
    """Return ``(zero-based bar, note)`` pairs, chord tones included when valid."""
    try:
        return [(bar - 1, note) for bar, note in expanded_loop_notes(loop)]
    except ValueError:
        pass
    pairs: list[tuple[int, Any]] = []
    for bar_index, bar in enumerate(_bars(loop)):
        if bar is None:
            continue
        notes = _field(bar, "notes", ())
        if isinstance(notes, Sequence) and not isinstance(notes, (str, bytes)):
            pairs.extend((bar_index, note) for note in notes)
    return pairs


def _notes(loop: Any) -> tuple[_RenderedNote, ...]:
    rendered: list[_RenderedNote] = []
    for bar_index, note in _bar_notes(loop):
        timing = _field(note, "time")
        if timing is None:
            continue
        start = _integer(_field(timing, "start_beat"))
        duration = _integer(_field(timing, "duration"))
        midi = _pitch_to_midi(_field(note, "pitch"), _field(note, "octave"))
        velocity = _integer(_field(note, "velocity"))
        if start is None or duration is None or midi is None or velocity is None:
            continue
        if duration <= 0:
            continue
        velocity = max(1, min(127, velocity))
        start_position = bar_index * SIXTEENTHS_PER_BAR + start - 1
        end_position = start_position + duration
        clipped_start = max(0, min(LOOP_SIXTEENTHS, start_position))
        clipped_end = max(0, min(LOOP_SIXTEENTHS, end_position))
        if clipped_end <= clipped_start:
            continue
        rendered.append(
            _RenderedNote(
                start=clipped_start,
                end=clipped_end,
                midi=midi,
                velocity=velocity,
            )
        )
    return tuple(rendered)


def _pitch_label(midi: int) -> str:
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return f"{names[midi % 12]}{midi // 12 - 1}"


def _pitch_bounds(notes: Sequence[_RenderedNote]) -> tuple[int, int]:
    """Frame played notes with context while retaining a readable minimum span."""
    if not notes:
        return MIDI_MIN, MIDI_MAX
    lower = min(note.midi for note in notes) - 5
    upper = max(note.midi for note in notes) + 5
    minimum_span = 24
    if upper - lower < minimum_span:
        missing = minimum_span - (upper - lower)
        lower -= missing // 2
        upper += missing - missing // 2
    if lower < MIDI_MIN:
        upper = min(MIDI_MAX, upper - lower)
        lower = MIDI_MIN
    if upper > MIDI_MAX:
        lower = max(MIDI_MIN, lower - (upper - MIDI_MAX))
        upper = MIDI_MAX
    return lower, upper


def _roll_range(notes: Sequence[_RenderedNote]) -> tuple[int, int]:
    """Frame the played notes with one spare row on each side."""
    if not notes:
        return 48, 72
    return (
        max(MIDI_MIN, min(note.midi for note in notes) - 1),
        min(MIDI_MAX, max(note.midi for note in notes) + 1),
    )


def _velocity_color(velocity: int) -> str:
    amount = velocity / 127.0
    return (
        f"rgb({int(45 + amount * 210)},{int(27 + amount * 80)},{int(78 + amount * 13)})"
    )


def empty_piano_roll() -> go.Figure:
    """Return the blank four-bar grid shown before a slot has a loop.

    Giving ``gr.Plot`` a figure at page load makes Gradio fetch and parse its
    Plotly bundle while the user writes a prompt, instead of when the first
    variant arrives. Empty slots keep this grid so the card height stays put.
    """
    return build_loop_figure({"bars": []}, empty_message="No loop available")


def build_loop_figure(
    loop: Any, *, empty_message: str = "No notes in this loop"
) -> go.Figure:
    """Build an interactive four-bar roll using the PNG renderer's note normalization."""
    notes = _notes(loop)
    minimum, maximum = _roll_range(notes)
    figure = go.Figure()
    shapes = [
        {
            "type": "rect",
            "x0": 0,
            "x1": LOOP_SIXTEENTHS,
            "y0": pitch - 0.5,
            "y1": pitch + 0.5,
            "fillcolor": _ROLL_BLACK_KEY,
            "line": {"width": 0},
            "layer": "below",
        }
        for pitch in range(minimum, maximum + 1)
        if pitch % 12 in _BLACK_KEYS
    ]
    for position in range(0, LOOP_SIXTEENTHS + 1, 4):
        is_bar = position % SIXTEENTHS_PER_BAR == 0
        shapes.append(
            {
                "type": "line",
                "x0": position,
                "x1": position,
                "y0": minimum - 0.5,
                "y1": maximum + 0.5,
                "line": {
                    "color": _ROLL_BAR if is_bar else _ROLL_BEAT,
                    "width": 2 if is_bar else 1,
                },
                "layer": "below",
            }
        )
    annotations = [
        {
            "x": bar * SIXTEENTHS_PER_BAR + 8,
            "y": maximum + 1,
            "text": f"Bar {bar + 1}",
            "showarrow": False,
            "font": {"color": _ROLL_TEXT, "size": 12},
            "yanchor": "bottom",
        }
        for bar in range(BAR_COUNT)
    ]
    colors, hover = [], []
    duration_labels = {1: "1/16", 2: "1/8", 4: "1/4", 8: "1/2", 16: "1 bar"}
    for note in notes:
        colors.append(_velocity_color(note.velocity))
        bar = int(note.start // 16) + 1
        beat = int((note.start % 16) // 4) + 1
        subdivision = int(note.start % 4) + 1
        duration = int(note.end - note.start)
        duration_label = duration_labels.get(duration, f"{duration}/16")
        hover.append(
            f"Note: {_pitch_label(note.midi)} (MIDI {note.midi})<br>"
            f"Velocity: {note.velocity}<br>"
            f"Position: Bar {bar}, Beat {beat}.{subdivision}<br>"
            f"Duration: {duration_label} ({duration} sixteenths)"
        )
    if notes:
        # Bars provide hover targets across the full note rectangle.
        figure.add_trace(
            go.Bar(
                orientation="h",
                base=[note.start for note in notes],
                x=[note.end - note.start for note in notes],
                y=[note.midi for note in notes],
                width=0.8,
                marker={
                    "color": colors,
                    "line": {"color": "rgba(255,255,255,0.3)", "width": 1},
                },
                hovertext=hover,
                hovertemplate="%{hovertext}<extra></extra>",
                hoverlabel={
                    "bgcolor": _ROLL_BEAT,
                    "font_size": 12,
                    "font_color": _ROLL_TEXT,
                },
            )
        )
    else:
        annotations.append(
            {
                "text": empty_message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"color": _ROLL_TEXT},
            }
        )
    # Match Main's octave-only pitch ticks and unlabeled bar-boundary ticks.
    ticks = [pitch for pitch in range(minimum, maximum + 1) if pitch % 12 == 0]
    # Validate background decorations together, avoiding repeated shape-list rebuilds.
    figure.update_layout(
        plot_bgcolor=_ROLL_BACKGROUND,
        paper_bgcolor=_ROLL_BACKGROUND,
        xaxis={
            "range": [0, LOOP_SIXTEENTHS],
            "showgrid": False,
            "zeroline": False,
            "tickmode": "array",
            "tickvals": [0, 16, 32, 48, 64],
            "ticktext": ["", "", "", "", ""],
            "fixedrange": False,
        },
        yaxis={
            "range": [minimum - 0.5, maximum + 1.5],
            "showgrid": False,
            "zeroline": False,
            "tickmode": "array",
            "tickvals": ticks,
            "ticktext": [_pitch_label(pitch) for pitch in ticks],
            "tickfont": {"color": _ROLL_TEXT, "size": 10},
            "fixedrange": False,
        },
        showlegend=False,
        barmode="overlay",
        dragmode="zoom",
        margin={"l": 45, "r": 10, "t": 25, "b": 15},
        height=220,
        hovermode="closest",
        hoverdistance=20,
        modebar={
            "bgcolor": "rgba(0,0,0,0)",
            "color": _ROLL_TEXT,
            "activecolor": "#FF6B5B",
        },
        shapes=shapes,
        annotations=annotations,
    )
    return figure


def loop_thumbnail(loop: Any) -> str:
    """Draw the interactive roll's keys, grid and notes as a small, unlabeled SVG.

    One unit is a sixteenth note across and a semitone down. The SVG stretches
    to its box, so lines keep their pixel width with ``non-scaling-stroke``.
    """
    notes = _notes(loop)
    low, high = _roll_range(notes)
    rows = high - low + 1
    keys = "".join(
        f"M0 {high - pitch}h{LOOP_SIXTEENTHS}v1H0z"
        for pitch in range(low, high + 1)
        if pitch % 12 in _BLACK_KEYS
    )
    beats = "".join(f"M{x} 0v{rows}" for x in range(4, LOOP_SIXTEENTHS, 4) if x % 16)
    bars = "".join(f"M{x} 0v{rows}" for x in range(16, LOOP_SIXTEENTHS, 16))
    # Notes of equal velocity share a path to keep a long History page small.
    shades: dict[str, str] = {}
    for note in notes:
        color = _velocity_color(note.velocity)
        length = note.end - note.start
        shades[color] = shades.get(color, "") + (
            f"M{note.start:g} {high - note.midi + 0.1:g}h{length:g}v.8h-{length:g}z"
        )
    line = 'fill="none" vector-effect="non-scaling-stroke"'
    edge = 'stroke="#fff" stroke-opacity=".3" vector-effect="non-scaling-stroke"'
    return (
        f'<svg viewBox="0 0 {LOOP_SIXTEENTHS} {rows}" preserveAspectRatio="none" '
        f'aria-hidden="true" style="background:{_ROLL_BACKGROUND}">'
        f'<path d="{keys}" fill="{_ROLL_BLACK_KEY}"/>'
        f'<path d="{beats}" stroke="{_ROLL_BEAT}" {line}/>'
        f'<path d="{bars}" stroke="{_ROLL_BAR}" stroke-width="2" {line}/>'
        + "".join(
            f'<path d="{path}" fill="{color}" {edge}/>'
            for color, path in shades.items()
        )
        + "</svg>"
    )


def _draw(loop: Any, *, width: float, height: float, dpi: int) -> bytes:
    notes = _notes(loop)
    figure = Figure(figsize=(width, height), dpi=dpi, facecolor="#10141d")
    FigureCanvasAgg(figure)
    try:
        axis = figure.add_subplot(111)
        axis.set_facecolor("#171d29")
        axis.set_xlim(0, LOOP_SIXTEENTHS)
        pitch_min, pitch_max = _pitch_bounds(notes)
        axis.set_ylim(pitch_min - 0.5, pitch_max + 0.5)
        axis.set_xticks((8, 24, 40, 56), ("BAR 1", "BAR 2", "BAR 3", "BAR 4"))
        played_pitches = {note.midi for note in notes}
        y_ticks = tuple(
            pitch
            for pitch in range(pitch_min, pitch_max + 1)
            if pitch % 12 == 0 or pitch in played_pitches
        )
        axis.set_yticks(y_ticks, tuple(_pitch_label(note) for note in y_ticks))
        axis.set_ylabel("Pitch", color="#aab4c5")
        axis.tick_params(colors="#c8d2e3", labelsize=9)
        for spine in axis.spines.values():
            spine.set_color("#3b4657")

        for position in range(LOOP_SIXTEENTHS + 1):
            axis.axvline(
                position,
                color="#273244" if position % 4 else "#344156",
                linewidth=0.35 if position % 4 else 0.55,
                zorder=0,
            )
        for bar in range(BAR_COUNT + 1):
            axis.axvline(
                bar * SIXTEENTHS_PER_BAR,
                color="#74839a",
                linewidth=1.1,
                zorder=1,
            )
        for pitch in range(pitch_min, pitch_max + 1):
            axis.axhline(
                pitch,
                color="#45536a" if pitch % 12 == 0 else "#253044",
                linewidth=0.7 if pitch % 12 == 0 else 0.3,
                zorder=0,
            )

        cmap = matplotlib.colormaps["viridis"]
        for note in notes:
            velocity_fraction = (note.velocity - 1) / 126
            color = cmap(0.18 + 0.76 * velocity_fraction)
            axis.add_patch(
                Rectangle(
                    (note.start, note.midi - 0.42),
                    note.end - note.start,
                    0.84,
                    facecolor=color,
                    edgecolor="#effcff",
                    linewidth=0.75,
                    alpha=0.82 + 0.18 * velocity_fraction,
                    joinstyle="round",
                    zorder=2,
                )
            )
        if not notes:
            axis.text(
                LOOP_SIXTEENTHS / 2,
                (pitch_max + pitch_min) / 2,
                "No notes in this loop",
                color="#7f8ba0",
                ha="center",
                va="center",
                fontsize=10,
            )
        figure.tight_layout(pad=0.35)
        stream = io.BytesIO()
        figure.savefig(
            stream,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.025,
            metadata={"Software": "Conductor Studio", "Creation Time": None},
        )
        return stream.getvalue()
    finally:
        plt.close(figure)


def render_loop(
    loop: Any,
    output_path: str | Path,
    *,
    width: float = 12.0,
    height: float = 3.6,
    dpi: int = 144,
) -> Path:
    """Render ``loop`` to a deterministic PNG and atomically replace the target.

    ``loop`` may be a Core ``Loop``/``Loop_G`` instance, a Pydantic
    ``model_dump`` mapping, or a normalized mapping containing a ``bars`` list.
    Invalid notes are ignored because Core has already validated its own
    results; plain persisted payloads are clipped to the four-bar viewport.
    """

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = _draw(loop, width=width, height=height, dpi=dpi)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


__all__ = ["build_loop_figure", "empty_piano_roll", "render_loop"]
