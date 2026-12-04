"""Core music utilities: pitch conversions, note naming, key spelling.

The facts every reader shares — the pitch-class name tables, the piano
range, the seconds<->beats guard, and now the key signature and the way a
MIDI note is spelled in it — live here so that no two writers can answer
the same musical question differently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

A4_HZ = 440.0

# English (sharp) note names, C-based
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# French (Latin) sol-fa names, same pitch-class order.
NOTE_NAMES_FR = ("Do", "Do#", "Ré", "Ré#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si")

# kept as a backwards-compatible alias used by earlier revisions
NOTE_NAMES_SHARP = NOTE_NAMES

# The 88 keys of a classical piano: A0 (MIDI 21) to C8 (108). Nothing outside
# them is a note a piano has, so no recognition path may produce one — the
# staff, the keyboard view and the export all assume a piano key.
PIANO_MIN_MIDI = 21
PIANO_MAX_MIDI = 108


def on_piano(midi) -> bool:
    """True when a MIDI number (float allowed) is a classical piano key.

    Undecidable input is not a key either — None, NaN, or a string that is
    not even a number: the point is a guarantee, not a best effort.
    """
    try:
        value = float(midi)
    except (TypeError, ValueError):
        return False
    return PIANO_MIN_MIDI <= value <= PIANO_MAX_MIDI


def sane_bpm(bpm, default: float = 120.0) -> float:
    """A tempo a grid can divide by: seconds <-> beats needs bpm > 0.

    Steps that engrave or export divide by the tempo, so a missing or
    failed detection (None, 0, NaN) falls back on a plausible default
    instead of raising ZeroDivisionError inside a finished analysis.
    """
    try:
        value = float(bpm)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) and value > 0 else default


def hz_to_midi(hz):
    """Frequency in Hz -> float MIDI number (NaN passes through)."""
    return 69.0 + 12.0 * np.log2(np.asarray(hz, dtype=float) / A4_HZ)


def midi_to_hz(midi):
    """MIDI number -> frequency in Hz."""
    return A4_HZ * 2.0 ** ((np.asarray(midi, dtype=float) - 69.0) / 12.0)


def _named(midi: int, names: tuple[str, ...]) -> str:
    m = int(round(midi))
    return f"{names[m % 12]}{m // 12 - 1}"


def midi_to_name(midi: int) -> str:
    """MIDI number -> English note name, e.g. 69 -> 'A4'."""
    return _named(midi, NOTE_NAMES)


def midi_to_name_fr(midi: int) -> str:
    """MIDI number -> French note name, e.g. 69 -> 'La4'."""
    return _named(midi, NOTE_NAMES_FR)


def format_note_fr(midi: int) -> str:
    """'La4/A4' — French name first, English kept alongside (display helper)."""
    return f"{midi_to_name_fr(midi)} / {midi_to_name(midi)}"


# ----------------------------------------------------------------------
# Key signature and pitch spelling
# ----------------------------------------------------------------------
LETTERS = ("C", "D", "E", "F", "G", "A", "B")
LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# The circle-of-fifths position of every tonic a caller may name. A key is
# engraved at the position its OWN spelling writes: C# is seven sharps and
# Db five flats, one pitch class under two signatures. The three sharp names
# at the end are the ones the detector can emit while no signature can draw
# them (D# major would take nine sharps), so they land on the enharmonic
# flat key a staff reads — and `spell` then engraves flats with it.
FIFTHS_BY_TONIC = {
    "C": 0,
    "G": 1,
    "D": 2,
    "A": 3,
    "E": 4,
    "B": 5,
    "F#": 6,
    "C#": 7,
    "F": -1,
    "Bb": -2,
    "Eb": -3,
    "Ab": -4,
    "Db": -5,
    "Gb": -6,
    "Cb": -7,
    "D#": -3,
    "G#": -4,
    "A#": -2,
}

SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")


@dataclass(frozen=True)
class Pitch:
    """A spelled pitch: letter + octave + accidental + staff step."""

    letter: str
    octave: int
    alter: int  # -1 flat, 0 natural, +1 sharp
    step: int  # diatonic steps above C0
    midi: int


def key_fifths(key) -> int:
    """Signed circle-of-fifths position of a key (None -> 0).

    Accepts a `keys.KeyResult` (unwrapped to its chosen candidate), anything
    carrying a `tonic` and a `mode` (a `keys.KeyCandidate`) or a plain label
    like "C major". A KeyResult that reached the table unread used to answer
    0 — a silent C major — so the unwrapping belongs here, once. A minor key
    shares the relative major's signature, which is exactly three fifths
    below its own tonic, so no relative-major name lookup is needed.
    """
    if key is None:
        return 0
    key = getattr(key, "best", None) or key
    tonic = getattr(key, "tonic", None)
    mode = getattr(key, "mode", None)
    if tonic is None:  # a "C major" label
        tonic, _, mode = str(key).partition(" ")
    fifths = FIFTHS_BY_TONIC.get(str(tonic), 0)
    return fifths - 3 if mode == "minor" else fifths


def key_alter(letter: str, fifths: int) -> int:
    """The alteration the key signature gives this letter (0 = natural)."""
    if letter in SHARP_ORDER[: max(0, fifths)]:
        return 1
    return -1 if letter in FLAT_ORDER[: max(0, -fifths)] else 0


def key_pitch_classes(fifths: int) -> dict[int, tuple[str, int]]:
    """Map each diatonic pitch class of the key to (letter, alter)."""
    out: dict[int, tuple[str, int]] = {}
    for letter, pc in LETTER_PC.items():
        alter = key_alter(letter, fifths)
        out[(pc + alter) % 12] = (letter, alter)
    return out


def spell(midi: int, fifths: int = 0) -> Pitch:
    """Spell a MIDI note in the given key.

    Diatonic notes keep their letter; chromatic notes take the neighbour
    letter one accidental away ("C#" in C major, "Db" in F major).
    """
    pc = int(midi) % 12
    scale = key_pitch_classes(fifths)
    if pc in scale:
        letter, alter = scale[pc]
    else:
        # Chromatic note: take the neighbouring letter one accidental away.
        # delta=-1 raises the letter below (a sharp spelling: F# in C),
        # delta=+1 lowers the letter above (a flat spelling: Gb in F).
        # A NATURAL spelling always wins when reachable: F natural in G
        # major is not E# — the singer sang the key's F# UNDONE, and the
        # score must show a natural sign (measured report). Ties keep the
        # key's side (sharpen in sharp keys and C, flatten in flat keys).
        directions = ((1, -1), (-1, 1)) if fifths < 0 else ((-1, 1), (1, -1))
        candidates = []
        for priority, (delta, shift) in enumerate(directions):
            neighbor = scale.get((pc + delta) % 12)
            if neighbor is not None:
                alter = neighbor[1] + shift
                candidates.append((abs(alter), priority, neighbor[0], alter))
        if candidates:
            _, _, letter, alter = min(candidates)
        else:
            letter, alter = "C", 0
    octave = (int(midi) - LETTER_PC[letter] - alter) // 12 - 1
    step = octave * 7 + LETTERS.index(letter)
    return Pitch(letter=letter, octave=octave, alter=alter, step=step, midi=int(midi))
