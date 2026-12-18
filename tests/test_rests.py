"""Rests tests: breaths between phrases and rest figures.

`rests.py` had no direct test (it was covered indirectly by the vocal
accuracy, the Staff and the MusicXML). This file pins its contract: what
a gap becomes, and under which name.

Guards already carried by the code, tested here because they are the
module's contract: unordered or overlapping notes (the cursor never goes
back), a gap under the articulation threshold, a take's end that is not a
rest, an absent tempo (no guessed figure).
"""

from v2m.core.grid import BeatGrid
from v2m.core.notation import layout_staff
from v2m.core.notes import BOUNDARY_ANCHOR_TOL_S, Note
from v2m.core.rests import BREATH_EDGE_GUARD_S, MIN_REST_S, Rest, classify_rest, detect_rests

GRID = BeatGrid(120.0)


def _note(midi, start, dur_s, figure=None):
    return Note(start=start, end=start + dur_s, midi=midi, confidence=0.9, figure=figure)


# ------------------------------------------------------------------- figures
def test_classify_rest_speaks_rest_not_note():
    """The classifier is the notes' one, the lexicon the rests': a 1-beat
    gap is a sung "noire", a written "soupir"."""
    assert classify_rest(1.0) == "soupir"
    assert classify_rest(2.0) == "demi-pause"
    assert classify_rest(4.0) == "pause"
    assert classify_rest(0.5) == "demi-soupir"


def test_classify_rest_never_labels_a_triplet():
    """Measured on chant.wav: a 1.17-beat breath came out as "triolet de
    blanche" (13.5% error) ahead of the quarter (16.9%), engraving an
    absurd silence. A rest is never under a bracket."""
    for beats in (0.33, 0.67, 1.17, 1.33, 2.67):
        fig = classify_rest(beats)
        assert fig is None or "triolet" not in fig, (beats, fig)


def test_classify_rest_rejects_a_non_positive_duration():
    assert classify_rest(0.0) is None
    assert classify_rest(-2.0) is None


def test_rest_figures_are_translatable():
    """Figures stored in French (the core's convention), translated for
    display: "demi-pause" must not come out as "demi-whole rest"."""
    from v2m.core.i18n import set_language, tr_figure

    set_language("en")
    try:
        assert tr_figure("demi-pause") == "half rest"
        assert tr_figure("quart de soupir") == "sixteenth rest"
    finally:
        set_language("fr")


# ----------------------------------------------------------------- detection
def test_lead_in_and_breaths_both_become_rests():
    notes = [_note(60, 0.41, 0.2), _note(62, 1.0, 0.2)]
    rests = detect_rests(notes, GRID)
    assert [(round(r.start, 2), round(r.end, 2)) for r in rests] == [(0.0, 0.41), (0.61, 1.0)]


def test_the_tail_of_the_take_is_not_a_rest():
    """A take stops where the engineer cut, not where the song ends."""
    rests = detect_rests([_note(60, 0.0, 0.5), _note(62, 1.0, 0.5)], GRID)
    assert max(r.end for r in rests) <= 1.0


def test_lead_in_can_be_excluded():
    notes = [_note(60, 0.41, 0.2), _note(62, 1.0, 0.2)]
    rests = detect_rests(notes, GRID, include_lead_in=False)
    assert [(round(r.start, 2), round(r.end, 2)) for r in rests] == [(0.61, 1.0)]


def test_a_seam_is_not_a_breath():
    """Under the threshold, the gap is an articulation transition (the
    interpolation filler works in that zone)."""
    notes = [_note(60, 0.0, 0.5), _note(62, 0.53, 0.5)]
    assert detect_rests(notes, GRID, include_lead_in=False) == []


def test_the_rest_floor_clears_the_whole_start_anchor_window():
    """A start moved onto its attack can skip up to the 80 ms anchor
    window of a voiced transition; the rest floor must sit above it so
    the skipped part is never engraved as a silence."""
    assert MIN_REST_S > BOUNDARY_ANCHOR_TOL_S


def test_an_attack_anchored_transition_is_not_a_rest():
    """A 70 ms or 80 ms gap left by anchoring a start is transition, not
    breath: no Rest is written for it, with or without a grid."""
    for gap_s in (0.070, BOUNDARY_ANCHOR_TOL_S):
        notes = [_note(60, 0.0, 0.5), _note(62, 0.5 + gap_s, 0.5)]
        for grid in (None, GRID):
            rests = detect_rests(notes, grid, include_lead_in=False)
            assert rests == [], (gap_s, grid)


def test_a_real_rest_at_the_floor_is_still_written():
    """The floor rejects transitions, not the breaths at or above it: an
    exact 85 ms gap and a 150 ms phrase breath both survive."""
    for gap_s in (MIN_REST_S, 0.150):
        notes = [_note(60, 0.0, 0.5), _note(62, 0.5 + gap_s, 0.5)]
        rests = detect_rests(notes, GRID, include_lead_in=False)
        assert len(rests) == 1, gap_s
        assert rests[0].start == 0.5, gap_s
        assert abs(rests[0].duration - gap_s) < 1e-9, gap_s


def test_a_gap_just_under_the_floor_is_not_a_rest():
    """The inclusive 85 ms boundary must not round an 84.9 ms transition
    up: the microsecond tolerance is for float representation, not for a
    shorter gap."""
    notes = [_note(60, 0.0, 0.5), _note(62, 0.5 + MIN_REST_S - 0.0001, 0.5)]
    assert detect_rests(notes, GRID, include_lead_in=False) == []


def test_unordered_and_overlapping_notes_never_go_backwards():
    notes = [
        _note(62, 1.0, 0.5),
        _note(60, 0.0, 0.8),  # overlaps the next one
        _note(64, 0.4, 0.4),
        _note(65, 2.0, 0.4),
    ]
    rests = detect_rests(notes, GRID)
    assert all(r.duration > 0 for r in rests)
    assert [r.start for r in rests] == sorted(r.start for r in rests)


def test_figure_follows_the_grid_tempo():
    notes = [_note(60, 0.0, 0.2), _note(62, 1.2, 0.2)]  # 1 s of breath
    at_120 = detect_rests(notes, GRID, include_lead_in=False)[0]
    at_60 = detect_rests(notes, BeatGrid(60.0), include_lead_in=False)[0]
    assert at_120.figure == "demi-pause"  # 2 beats at 120
    assert at_60.figure == "soupir"  # 1 beat at 60


def test_without_a_grid_the_rests_stay_unlabeled():
    """Without a Grid no figure is guessed: the Staff engraves from the
    real duration, which is honest."""
    notes = [_note(60, 0.0, 0.2), _note(62, 1.2, 0.2)]
    rests = detect_rests(notes)
    assert rests and all(r.figure is None for r in rests)


# -------------------------------------------------------- Staff and MusicXML
def test_layout_engraves_a_labeled_breath_in_the_gap():
    notes = [_note(60, 0.0, 0.5, figure="noire"), _note(62, 1.0, 0.5, figure="noire")]
    rests = [Rest(start=0.5, end=1.0, figure="soupir")]
    lay = layout_staff(notes, grid=GRID, rests=rests)
    assert len(lay.rests) == 1
    assert (lay.rests[0].shape, lay.rests[0].onset) == ("soupir", 1.0)


def test_a_70_ms_transition_is_not_drawn_on_the_staff():
    """The staff's own drawable-seam floor already skipped the two 70 ms
    chant transitions: a rest below it must not add a mark to the score."""
    notes = [_note(60, 0.0, 0.5, figure="noire"), _note(62, 0.57, 0.5, figure="noire")]
    positions = GRID.positions(notes)
    lay = layout_staff(
        notes,
        grid=GRID,
        positions=positions,
        rests=[Rest(start=0.5, end=0.57)],
    )
    assert lay.rests == []


def test_a_missing_tempo_never_raises_mid_engraving():
    """Guard: layout and export both divide by the tempo, an absent tempo
    must not make a finished analysis raise."""
    from v2m.core.musicxml import build_score_xml

    notes = [_note(60, 0.0, 0.5, figure="noire"), _note(62, 1.0, 0.5, figure="noire")]
    for bpm in (None, 0):
        grid = BeatGrid(bpm)
        lay = layout_staff(notes, grid=grid, rests=[Rest(start=0.5, end=1.0)])
        assert len(lay.notes) == 2 and lay.total_beats > 0, bpm
        assert "<rest/>" in build_score_xml(notes, grid, None), bpm


def test_musicxml_writes_the_written_duration_not_a_wider_label():
    """A <type> contradicting the <duration> makes the file flimsy: the
    duration is what fills the measure, so a half rest detected inside a
    written beat stays a one-beat figure."""
    from v2m.core.musicxml import build_score_xml

    notes = [_note(60, 0.0, 0.5), _note(62, 1.0, 0.5)]
    rests = [Rest(start=0.5, end=1.0, figure="demi-pause")]
    xml = build_score_xml(notes, BeatGrid(120.0), None, snap=False, rests=rests)
    assert "<rest/>" in xml and "<type>quarter</type>" in xml
    assert "<type>half</type>" not in xml


def test_musicxml_fuses_a_silent_run_into_a_real_figure():
    """A two-beat breath is written as ONE half rest, not two filler
    quarters."""
    from v2m.core.musicxml import build_score_xml

    notes = [_note(60, 0.0, 0.5), _note(62, 1.5, 0.5)]
    rests = detect_rests(notes, GRID, include_lead_in=False)
    assert rests and rests[0].figure == "demi-pause"
    xml = build_score_xml(notes, GRID, None, snap=False, rests=rests)
    assert "<type>half</type>" in xml


# ------------------------------------------------------------------- breaths
def test_a_heard_air_intake_is_marked_on_its_rest():
    """A gap whose envelope clearly rises over the take's floor carries the
    `breath` mark; a bare musical gap (near the floor) stays unmarked."""
    import numpy as np

    from v2m.core.rests import detect_breaths

    hop_s = 0.01
    env = np.full(600, 0.01, dtype=np.float32)  # a quiet floor everywhere
    env[195:200] = 0.05  # a SHORT bump leading gap 1
    rests = [Rest(start=1.9, end=2.4), Rest(start=4.0, end=4.5)]
    detect_breaths(rests, env, hop_s)
    assert rests[0].breath is True  # the bump sits inside [1.9, 2.4]
    assert rests[1].breath is False  # only the floor behind it


def test_the_next_notes_attack_is_not_a_breath():
    """The rest ends at the next note's start, so the attack ramp is the last
    thing inside it: a rising peak there belongs to the note, not to an
    intake. Anchoring three chant starts onto their attacks put such a peak
    7-11 ms before the rest end and flipped those rests to breath=True; the
    edge guard keeps them silent while a real intake earlier stays marked.
    """
    import numpy as np

    from v2m.core.rests import detect_breaths

    hop_s = 0.01
    env = np.full(300, 0.01, dtype=np.float32)
    # the next note's attack rises inside the last BREATH_EDGE_GUARD_S before 2.4 s
    env[233:240] = np.linspace(0.02, 0.2, 7)
    attack = Rest(start=1.9, end=2.4)
    detect_breaths([attack], env, hop_s)
    assert attack.breath is False
    assert BREATH_EDGE_GUARD_S == 0.070
    assert BREATH_EDGE_GUARD_S < MIN_REST_S

    env[200:210] = 0.05  # a real intake inside the gap's own body
    intake = Rest(start=1.9, end=2.4)
    detect_breaths([intake], env, hop_s)
    assert intake.breath is True


def test_a_rest_too_short_for_the_guard_is_not_a_breath():
    """At exactly BREATH_EDGE_GUARD_S the guard consumes the whole gap: the
    rest is still written, but it has no body left to attest an intake."""
    import numpy as np

    from v2m.core.rests import detect_breaths

    env = np.full(300, 0.01, dtype=np.float32)
    rest = Rest(start=1.9, end=1.9 + BREATH_EDGE_GUARD_S, breath=True)
    detect_breaths([rest], env, 0.01)
    assert rest.breath is False


def test_a_ninety_ms_rest_can_still_be_heard_as_a_breath():
    """The rest floor and the attack guard are independent: a 90 ms written
    rest still leaves 20 ms after the 70 ms attack ramp, enough for a short
    intake to be marked."""
    import numpy as np

    from v2m.core.rests import detect_breaths

    hop_s = 256 / 22050  # the accent envelope's hop at the analysis rate
    start = 1.9
    env = np.full(400, 0.01, dtype=np.float32)
    env[int(start / hop_s)] = 0.05  # a ~12 ms intake in the rest's body
    rest = Rest(start=start, end=start + 0.090)
    detect_breaths([rest], env, hop_s)
    assert rest.breath is True


def test_a_sixteenth_rest_at_the_chant_tempo_is_written():
    """A written sixteenth at 170.88 BPM is 87.78 ms, above the 85 ms
    floor: the floor must not erase a real notated value."""
    grid = BeatGrid(170.88)
    gap_s = 60.0 / 170.88 / 4
    notes = [_note(60, 0.0, 0.5), _note(62, 0.5 + gap_s, 0.5)]
    rests = detect_rests(notes, grid, include_lead_in=False)
    assert len(rests) == 1
    assert rests[0].figure == "quart de soupir"


def test_an_empty_envelope_body_clears_a_stale_breath():
    """A pre-marked rest whose window lies beyond the envelope must not keep
    a mark the current evidence cannot support."""
    import numpy as np

    from v2m.core.rests import detect_breaths

    env = np.full(10, 0.01, dtype=np.float32)
    rest = Rest(start=1.0, end=2.0, breath=True)
    detect_breaths([rest], env, 0.1)
    assert rest.breath is False


def test_zero_floor_accepts_only_audible_local_breath_bumps():
    import numpy as np

    from v2m.core.audio_io import GATE_RMS
    from v2m.core.rests import detect_breaths

    for height, expected in [(GATE_RMS * 2, True), (GATE_RMS / 100, False), (0, False)]:
        env = np.zeros(600)
        env[195:200] = height
        rests = [Rest(start=1.9, end=2.4)]
        detect_breaths(rests, env, 0.01)
        assert rests[0].breath is expected
    env = np.zeros(600)
    env[190:240] = GATE_RMS * 2
    rests = [Rest(start=1.9, end=2.4)]
    detect_breaths(rests, env, 0.01)
    assert rests[0].breath is False


def test_breath_marking_degrades_to_silence_without_evidence():
    """No envelope (or a degenerate one) marks nothing: the annotation is
    an addition, never a prerequisite of the rests."""
    from v2m.core.rests import detect_breaths

    rests = [Rest(start=0.5, end=1.0)]
    detect_breaths(rests, None, 0.01)
    assert rests[0].breath is False
    detect_breaths(rests, [], 0.01)
    assert rests[0].breath is False


def test_musicxml_annotates_a_heard_breath():
    """The score tells the singer where the air was taken: a breath-marked
    rest engraves a `Respiration` direction; a silent gap engraves none."""
    from v2m.core.musicxml import build_score_xml

    notes = [_note(60, 0.0, 0.5), _note(62, 1.0, 0.5)]
    marked = [Rest(start=0.5, end=1.0, figure="soupir", breath=True)]
    xml = build_score_xml(notes, GRID, None, snap=False, rests=marked)
    assert "Respiration" in xml
    plain = [Rest(start=0.5, end=1.0, figure="soupir")]
    xml = build_score_xml(notes, GRID, None, snap=False, rests=plain)
    assert "Respiration" not in xml


def test_detect_rests_annotates_from_the_observation():
    """The pipeline path: `detect_rests` reads the observation's accent
    envelope and marks the gap where the air intake actually sounds."""
    import numpy as np

    from v2m.core.observation import VoiceObservation

    notes = [_note(60, 0.0, 0.2), _note(62, 1.2, 0.2)]
    env = np.full(200, 0.01, dtype=np.float32)
    env[60:85] = 0.06  # the intake inside the gap
    obs = VoiceObservation(
        pitch=None,
        attacks=None,
        duration_s=2.0,
        sample_rate=22050,
        frame_dt=0.02,
        accent_envelope=env,
        accent_hop=220,
    )
    rests = detect_rests(notes, GRID, include_lead_in=False, observation=obs)
    assert len(rests) == 1 and rests[0].breath is True
    # the same gaps without the observation stay unmarked
    plain = detect_rests(notes, GRID, include_lead_in=False)
    assert plain[0].breath is False


def test_a_failing_breath_annotation_is_counted_not_silent(monkeypatch):
    # detect_breaths raising must degrade to unmarked rests AND bump the
    # counter: the failure is visible, never swallowed
    import v2m.core.rests as rests_mod

    notes = [
        Note(start=0.0, end=0.5, midi=60, confidence=0.9),
        Note(start=1.0, end=1.5, midi=62, confidence=0.9),
    ]
    before = rests_mod.breath_annotation_failures

    def boom(*args, **kwargs):
        raise AttributeError("synthetic annotation failure")

    monkeypatch.setattr(rests_mod, "detect_breaths", boom)
    env = [0.0] * 100
    from v2m.core.observation import VoiceObservation

    obs = VoiceObservation(
        pitch=None,
        attacks=None,
        duration_s=2.0,
        sample_rate=22050,
        frame_dt=0.02,
        accent_envelope=env,
        accent_hop=220,
    )
    rests = detect_rests(notes, GRID, include_lead_in=False, observation=obs)
    assert len(rests) == 1 and rests[0].breath is False  # degraded, not fatal
    assert rests_mod.breath_annotation_failures == before + 1
