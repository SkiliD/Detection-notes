"""Key tests: known scales -> expected candidates."""

import pytest

from v2m.core.intonation import summarize
from v2m.core.keys import (
    CLOSE_KEY_MARGIN,
    KeyCandidate,
    KeyResult,
    detect_key,
    key_is_close,
    key_is_thin,
    key_margin,
    pitch_class_histogram,
    runner_up,
    scale_pitch_classes,
    snap_to_key,
)
from v2m.core.notes import Note


def _notes_from_midis(midis_durs: list[tuple[int, float]]) -> list[Note]:
    out = []
    t = 0.0
    for midi, dur in midis_durs:
        out.append(Note(start=t, end=t + dur, midi=midi, confidence=0.9))
        t += dur + 0.05
    return out


def test_c_major_scale():
    # C major scale, C insisted on (long tonic + dominant)
    midis = [60, 62, 64, 65, 67, 69, 71, 72]
    durs = [0.6, 0.25, 0.25, 0.25, 0.5, 0.25, 0.25, 0.6]
    notes = _notes_from_midis(list(zip(midis, durs, strict=True)))
    res = detect_key(notes)
    assert res.best.tonic == "C"
    assert res.best.mode == "major"
    assert res.best.score > 0.5


def test_a_minor():
    # A minor scale, A insisted on
    midis = [57, 59, 60, 62, 64, 65, 67, 69]
    durs = [0.6, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.6]
    notes = _notes_from_midis(list(zip(midis, durs, strict=True)))
    res = detect_key(notes)
    assert res.best.tonic == "A"
    assert res.best.mode == "minor"


def test_alternatives_present():
    midis = [60, 62, 64, 65, 67, 69, 71, 72]
    notes = _notes_from_midis([(m, 0.3) for m in midis])
    res = detect_key(notes)
    assert 1 <= len(res.alternatives) <= 2
    # the score decreases
    scores = [res.best.score] + [a.score for a in res.alternatives]
    assert scores == sorted(scores, reverse=True)


def test_the_runner_up_is_the_best_score_wherever_it_sits():
    """An unsorted alternatives list must not fake a negative gap."""
    key = KeyResult(
        KeyCandidate("F", "minor", 0.60),
        [KeyCandidate("C", "major", 0.55), KeyCandidate("F", "major", 0.58)],
    )
    assert runner_up(key) is not None and runner_up(key).label == "F major"
    assert key_margin(key) == pytest.approx(0.02, abs=5e-6)
    assert key_is_close(key)


def test_a_near_tie_exposes_its_margin_and_names_its_runner_up():
    """A 0.02 call is a tie, not a verdict.

    The named F major/F minor take came out 0.0203 apart (measured on the
    exported reports); showing only the winner would present that tie as a
    reading. A clear call keeps the runner-up out of the displayed line.
    """
    close = KeyResult(
        KeyCandidate("F", "minor", 0.6011),
        [KeyCandidate("F", "major", 0.5808), KeyCandidate("C", "major", 0.41)],
    )
    assert key_margin(close) == pytest.approx(0.0203)
    assert key_is_close(close) is True

    clear = KeyResult(KeyCandidate("C", "major", 0.91), [KeyCandidate("A", "minor", 0.74)])
    assert key_is_close(clear) is False

    alone = KeyResult(KeyCandidate("C", "major", 0.0), [])
    assert (key_margin(alone), key_is_close(alone)) == (0.0, False)


def test_a_key_from_four_pitch_classes_is_thin():
    """Four bins cannot identify a 12-value profile: the display must say so.

    The corpus cell is A-C-D-E, read A minor with a margin over 0.06; a wide
    margin over four histogram bins is not evidence of a key, so the call is
    qualified rather than suppressed (no ground-truth keys exist).
    """
    notes = _notes_from_midis([(57, 0.5), (60, 0.5), (62, 0.5), (64, 0.5)])
    res = detect_key(notes)
    assert res.best.label == "A minor"
    assert res.n_pitch_classes == 4
    assert key_is_thin(res)
    assert key_margin(res) > CLOSE_KEY_MARGIN


def test_thin_evidence_is_measured_not_guessed():
    """The detector records its evidence; an unmeasured result stays silent."""
    scale = _notes_from_midis([(midi, 0.3) for midi in (60, 62, 64, 65, 67, 69, 71)])
    full = detect_key(scale)
    assert full.n_pitch_classes == 7
    assert not key_is_thin(full)

    empty = detect_key([])
    assert empty.n_pitch_classes == 0
    assert key_is_thin(empty)

    # a caller that never measured the evidence says nothing
    assert not key_is_thin(KeyResult(KeyCandidate("C", "major", 0.9), []))


def test_histogram_weighted_by_duration():
    notes = [
        Note(start=0, end=1.0, midi=60, confidence=0.9),  # C
        Note(start=1, end=1.1, midi=67, confidence=0.9),  # short G
    ]
    h = pitch_class_histogram(notes)
    assert h[0] > h[7] * 5  # C >> G


def test_empty_notes():
    res = detect_key([])
    assert res.best.score == 0.0
    assert (res.n_pitch_classes, res.alternatives) == (0, [])


# ---------------------------------------------------------------------------
# snap_to_key: the key snap (residual deviation + context)
# ---------------------------------------------------------------------------


def _one(midi: int, dev: float) -> Note:
    return Note(start=0.0, end=0.5, midi=midi, confidence=0.9, deviation=dev)


def test_scale_pitch_classes_covers_the_key():
    s = scale_pitch_classes(detect_key(_notes_from_midis([(60, 0.4), (64, 0.4), (67, 0.4)])).best)
    assert len(s) == 7 and 0 in s and 7 in s  # C major: C and G present, F# absent
    assert 6 not in s


def test_ambiguous_out_of_scale_note_resolves_toward_its_lean():
    """An F# sung NEARLY in tune (deviation -0.4: leaning down) in C major
    joins F, the degree it leans toward — the key-snap rule. A frank F#
    (deviation ~0) stays chromatic.

    The move is RECORDED (`snap_st`) and the mistune is re-measured against
    the new label: the snap decides a label, it does not erase a
    measurement."""
    key = detect_key(_notes_from_midis([(60, 0.4), (64, 0.4), (67, 0.4)])).best
    flat_fsharp = [_one(66, -0.4)]  # 40 cents flat of F#3 -> leans to F
    assert snap_to_key(flat_fsharp, key) == 1
    assert flat_fsharp[0].midi == 65  # F3
    assert flat_fsharp[0].snap_st == -1.0  # the label moved DOWN one semitone
    # the pitch is 40 cents flat of F#, i.e. 60 sharp of F: read against the
    # label the key chose, clipped to the documented ±0.5 st bound
    assert flat_fsharp[0].deviation == 0.5
    sharp_fsharp = [_one(66, 0.05)]  # a chromatic shade: untouched
    assert snap_to_key(sharp_fsharp, key) == 0
    assert sharp_fsharp[0].midi == 66


def test_a_snapped_note_shifts_its_fine_measurement_with_the_label():
    """The fine report reading follows the label the snap chose.

    The note is 40 cents flat of F#, so it leans down to F: the fine residual
    was -0.4 against F# and must become +0.5 (clipped) against F, exactly as
    the coarse residual does. A note with no fine reading stays None: the
    report then falls back to pYIN for that note.
    """
    key = detect_key(_notes_from_midis([(60, 0.4), (64, 0.4), (67, 0.4)])).best
    measured = [_one(66, -0.4)]
    measured[0].fine_deviation = -0.4
    unread = [_one(66, -0.4)]
    assert snap_to_key(measured + unread, key) == 2
    assert measured[0].midi == 65 and measured[0].snap_st == -1.0
    assert measured[0].deviation == 0.5
    assert measured[0].fine_deviation == 0.5
    assert unread[0].midi == 65 and unread[0].deviation == 0.5
    assert unread[0].fine_deviation is None

    # the symmetric move: an F# 40 cents SHARP leans up to G, so a +0.4
    # fine residual becomes -0.5 against the new label.
    upward = [_one(66, 0.4)]
    upward[0].fine_deviation = 0.4
    assert snap_to_key(upward, key) == 1
    assert upward[0].midi == 67 and upward[0].snap_st == 1.0
    assert upward[0].deviation == -0.5
    assert upward[0].fine_deviation == -0.5


def test_mistuned_scale_degree_keeps_its_measured_mistune():
    """A scale degree sung off is ALREADY the degree the key names: its
    label was right, so nothing moves and its 45 cents of mistune are the
    singer's to report — not the snap's to erase. A shade under the
    threshold stays a shade."""
    key = detect_key(_notes_from_midis([(60, 0.4), (64, 0.4), (67, 0.4)])).best
    mistuned = [_one(65, 0.45)]  # F sung 45 cents sharp: a scale degree anyway
    assert snap_to_key(mistuned, key) == 0
    assert mistuned[0].midi == 65 and mistuned[0].deviation == 0.45
    assert mistuned[0].snap_st == 0.0
    shade = [_one(65, 0.10)]
    assert snap_to_key(shade, key) == 0
    assert shade[0].deviation == 0.10  # kept: expression, not mistune


def test_the_intonation_report_sees_what_the_snap_used_to_erase():
    """A diatonic note's measured deviation remains available to the report.

    For this take shape every note is 45 cents sharp, so the summary must
    report that tendency and keep the in-tune share at zero.
    """
    key = detect_key(_notes_from_midis([(60, 0.4), (64, 0.4), (67, 0.4)])).best
    notes = [_one(65, 0.45) for _ in range(5)]
    assert snap_to_key(notes, key) == 0
    report = summarize(notes)
    assert report["mean_cents"] == 45.0
    assert report["tendency"] == "sharp"
    assert report["in_tune_share"] == 0.0


def test_a_relabelled_note_stays_distinguishable_from_a_plain_miss():
    """Two notes 40 cents off: one on a degree (a miss), one a chromatic
    neighbour the key moved (a relabel). Both keep their mistune; only the
    second carries a `snap_st`."""
    key = detect_key(_notes_from_midis([(60, 0.4), (64, 0.4), (67, 0.4)])).best
    miss = [_one(65, -0.4)]  # F, 40 cents flat: already the key's degree
    relabelled = [_one(66, -0.4)]  # F#, 40 cents flat: leans to F
    assert snap_to_key(miss + relabelled, key) == 1
    assert miss[0].midi == 65 and miss[0].snap_st == 0.0
    assert miss[0].deviation == -0.4
    assert relabelled[0].midi == 65 and relabelled[0].snap_st == -1.0
    assert relabelled[0].deviation == 0.5


def test_snap_without_key_or_without_deviation_is_a_noop():
    notes = [_one(66, -0.4)]
    assert snap_to_key(notes, None) == 0
    assert notes[0].midi == 66
    bare = [Note(start=0.0, end=0.5, midi=66, confidence=0.9)]  # no deviation field value
    key = detect_key(_notes_from_midis([(60, 0.4), (64, 0.4), (67, 0.4)])).best
    assert snap_to_key(bare, key) == 0  # default dev 0.0: below the band
    assert bare[0].midi == 66
