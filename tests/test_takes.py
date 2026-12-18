"""One take's export prefix, Qt-free: `core.takes.export_stem_prefix`."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest


@pytest.fixture
def live_root(tmp_path, monkeypatch):
    from v2m.core import takes

    root = tmp_path / "prises_live"
    monkeypatch.setattr(takes, "LIVE_TAKES_DIR", root)
    return root


def test_a_live_take_gets_its_own_folder_under_the_takes_root(live_root):
    from v2m.core.takes import export_stem_prefix

    prefix = export_stem_prefix("live", "live_20260101_120000")
    assert prefix == live_root / "live_20260101_120000" / "live_20260101_120000"


def test_a_file_source_keeps_its_stem_without_the_suffix(live_root):
    from v2m.core.takes import export_stem_prefix

    assert export_stem_prefix("chant.wav", "chant.wav") == Path("chant")


def test_the_report_name_appends_json_to_the_prefix_it_is_given():
    """`report_path` is `<prefix>.json`, folder included."""
    from v2m.core.takes import report_path

    prefix = Path("prises_live") / "live_20261004_120000" / "live_20261004_120000"
    assert report_path(prefix) == prefix.with_suffix(".json")
    assert report_path("chant") == Path("chant.json")


def test_no_reader_hand_builds_a_report_name():
    """`<stem>.json` is spelled by `report_path` and nowhere else.

    A computed suffix — an f-string or a `+ ".json"` — is how independent
    spellings drift; every writer and reader asks the artifact owner.
    """
    import ast

    root = Path(__file__).resolve().parents[1]
    core = root / "src" / "v2m" / "core"
    modules = [
        core / name
        for name in (
            "takes.py",
            "report.py",
            "verify.py",
            "coherence.py",
            "reading_archives.py",
            "phrase.py",
        )
    ] + [root / "scripts" / name for name in ("reinterpret.py", "compare_takes.py")]
    offenders: list[str] = []
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            tail = None
            if isinstance(node, ast.JoinedStr) and node.values:
                tail = node.values[-1]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                tail = node.right
            if isinstance(tail, ast.Constant) and tail.value == ".json":
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == []


def test_a_file_source_never_lands_under_the_live_root(live_root):
    from v2m.core.takes import export_stem_prefix

    prefix = export_stem_prefix("sub/chant.wav", "sub/chant.wav")
    assert prefix == Path("sub/chant")
    assert live_root not in prefix.parents


def _write_take(root, stem, *, notes=7, duration=3.25, audio=True):
    """One archived take the home page can read (its report, then its WAV)."""
    folder = root / stem
    folder.mkdir(parents=True)
    (folder / f"{stem}.json").write_text(
        json.dumps({"n_notes": notes, "duration_s": duration}),
        encoding="utf-8",
    )
    if audio:
        (folder / f"{stem}.wav").write_bytes(b"RIFF")
    return folder


def test_recent_takes_lists_the_newest_readable_takes(live_root):
    """The archive's index is the core's: the view only prints it."""
    from v2m.core.takes import recent_takes

    _write_take(live_root, "live_20261001_120000")
    newest = _write_take(live_root, "live_20261002_120000", notes=27, duration=12.3)
    rows = recent_takes(limit=4)
    assert [row.stem for row in rows] == [
        "live_20261002_120000",
        "live_20261001_120000",
    ]
    assert rows[0].notes == 27
    assert rows[0].duration == pytest.approx(12.3)
    assert rows[0].moment.day == 2
    assert rows[0].audio == newest / "live_20261002_120000.wav"


def test_recent_takes_skips_a_folder_without_a_readable_report(live_root):
    """A stray folder or a hand-made date is not a take this index can print."""
    from v2m.core.takes import recent_takes

    (live_root / "live_20261003_120000").mkdir(parents=True)
    (live_root / "notes.txt").write_text("not a take", encoding="utf-8")
    assert recent_takes(limit=3) == []


def test_recent_takes_refuses_a_limit_below_one(live_root):
    """An empty list is a fact; one row under a zero limit is a bug."""
    from v2m.core.takes import recent_takes

    _write_take(live_root, "live_20261001_120000")
    assert recent_takes(limit=0) == []
    assert recent_takes(limit=-2) == []


def _write(root, stem, report, *, audio=True):
    """One take folder with the exact report payload the test needs."""
    folder = root / stem
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(report), encoding="utf-8")
    if audio:
        (folder / f"{stem}.wav").write_bytes(b"RIFF")
    return folder


def _counting_reports(monkeypatch):
    """Wrap `read_report` so a test can count and locate every read attempt."""
    from v2m.core import takes

    calls: list[Path] = []
    real_read = takes.read_report

    def counting(path):
        calls.append(Path(path))
        return real_read(path)

    monkeypatch.setattr(takes, "read_report", counting)
    return calls


def test_take_summary_reads_bpm_and_preview(live_root):
    from v2m.core.takes import TakePoint, recent_takes

    _write(
        live_root,
        "live_20261027_184431",
        {
            "n_notes": 27,
            "duration_s": 12.3,
            "tempo": {"bpm": 144},
            "notes": [
                {"start_s": 0.0, "end_s": 0.5, "midi": 60},
                {"start_s": 0.6, "end_s": 1.1, "midi": 64},
            ],
        },
        audio=False,
    )
    _write(
        live_root,
        "live_20261027_183000",
        {
            "n_notes": 5,
            "duration_s": 2.5,
            "tempo": {"bpm": 96.5},
            "notes": [{"start_s": 0.0, "end_s": 0.4, "midi": 72}],
        },
    )

    rows = recent_takes(limit=4)
    assert [row.stem for row in rows] == [
        "live_20261027_184431",
        "live_20261027_183000",
    ]
    newest = rows[0]
    assert newest.bpm == 144.0
    assert isinstance(newest.bpm, float)
    assert newest.preview == (
        TakePoint(start_s=0.0, end_s=0.5, midi=60),
        TakePoint(start_s=0.6, end_s=1.1, midi=64),
    )
    assert newest.notes == 27
    assert newest.duration == pytest.approx(12.3)
    assert newest.audio is None
    assert rows[1].bpm == 96.5
    assert rows[1].audio == live_root / "live_20261027_183000" / "live_20261027_183000.wav"


def test_take_summary_drops_bad_tempo_and_note_points(live_root):
    from v2m.core.takes import TakePoint, recent_takes

    tempo_cases = [
        {"tempo": "fast"},
        {"tempo": []},
        {"tempo": {}},
        {"tempo": {"bpm": True}},
        {"tempo": {"bpm": False}},
        {"tempo": {"bpm": float("nan")}},
        {"tempo": {"bpm": float("inf")}},
        {"tempo": {"bpm": float("-inf")}},
        {"tempo": {"bpm": -5}},
        {"tempo": {"bpm": 0}},
        {"tempo": {"bpm": "144"}},
        {"tempo": {"bpm": 10**400}},
        {},
    ]
    for index, extra in enumerate(tempo_cases):
        _write(
            live_root,
            f"live_20261001_1200{index:02d}",
            {"n_notes": 3, "duration_s": 2.0, **extra},
        )

    valid_a = {"start_s": 0.0, "end_s": 0.5, "midi": 60}
    valid_b = {"start_s": 1.0, "end_s": 1.5, "midi": 62}
    valid_c = {"start_s": 2, "end_s": 3, "midi": 65}
    bad_points = [
        "bad",
        None,
        {"end_s": 1.5, "midi": 64},
        {"start_s": 0.0, "midi": 64},
        {"start_s": 0.0, "end_s": 0.5},
        {"start_s": True, "end_s": 0.5, "midi": 60},
        {"start_s": 0.0, "end_s": False, "midi": 60},
        {"start_s": float("nan"), "end_s": 0.5, "midi": 60},
        {"start_s": 10**400, "end_s": 10**400 + 1, "midi": 60},
        {"start_s": 0.0, "end_s": 10**400, "midi": 60},
        {"start_s": 0.0, "end_s": float("inf"), "midi": 60},
        {"start_s": 0.0, "end_s": float("-inf"), "midi": 60},
        {"start_s": "0.0", "end_s": 0.5, "midi": 60},
        {"start_s": 0.0, "end_s": 0.5, "midi": 60.0},
        {"start_s": 0.0, "end_s": 0.5, "midi": True},
        {"start_s": 0.0, "end_s": 0.5, "midi": False},
        {"start_s": 0.0, "end_s": 0.5, "midi": 128},
        {"start_s": 0.0, "end_s": 0.5, "midi": -1},
        {"start_s": 1.0, "end_s": 0.5, "midi": 60},
    ]
    _write(
        live_root,
        "live_20261001_130000",
        {
            "n_notes": 99,
            "duration_s": 7.5,
            "tempo": {"bpm": 144},
            "notes": [valid_a, *bad_points, valid_b, valid_c],
        },
    )
    _write(
        live_root,
        "live_20261001_130001",
        {"n_notes": 5, "duration_s": 2.0, "notes": {"midi": 60}},
    )
    _write(
        live_root,
        "live_20261001_130002",
        {"n_notes": 6, "duration_s": 2.0, "notes": "not a list"},
    )
    _write(
        live_root,
        "live_20261001_130003",
        {"n_notes": 1, "duration_s": 10**400},
    )

    rows = recent_takes(limit=50)
    by_stem = {row.stem: row for row in rows}
    assert len(rows) == len(tempo_cases) + 3
    for index in range(len(tempo_cases)):
        row = by_stem[f"live_20261001_1200{index:02d}"]
        assert row.bpm is None
    mixed = by_stem["live_20261001_130000"]
    assert mixed.bpm == 144.0
    assert mixed.preview == (
        TakePoint(start_s=0.0, end_s=0.5, midi=60),
        TakePoint(start_s=1.0, end_s=1.5, midi=62),
        TakePoint(start_s=2.0, end_s=3.0, midi=65),
    )
    assert mixed.notes == 99
    assert mixed.duration == pytest.approx(7.5)
    assert by_stem["live_20261001_130001"].preview == ()
    assert by_stem["live_20261001_130002"].preview == ()
    assert by_stem["live_20261001_130001"].notes == 5
    assert "live_20261001_130003" not in by_stem


def _long_points(count):
    return [
        {"start_s": float(index), "end_s": float(index) + 0.25, "midi": index % 128}
        for index in range(count)
    ]


def test_preview_samples_long_takes_without_changing_the_report_count(live_root):
    from v2m.core.takes import TakePoint, recent_takes

    _write(
        live_root,
        "live_20261001_120003",
        {"n_notes": 240, "duration_s": 250.0, "notes": _long_points(240)},
    )
    _write(
        live_root,
        "live_20261001_120002",
        {"n_notes": 241, "duration_s": 251.0, "notes": _long_points(241)},
    )
    _write(
        live_root,
        "live_20261001_120001",
        {"n_notes": 1000, "duration_s": 1001.0, "notes": _long_points(1000)},
    )

    rows = {row.stem: row for row in recent_takes(limit=10)}
    unchanged = rows["live_20261001_120003"]
    assert unchanged.preview == tuple(
        TakePoint(start_s=float(index), end_s=float(index) + 0.25, midi=index % 128)
        for index in range(240)
    )
    assert unchanged.notes == 240
    assert unchanged.duration == pytest.approx(250.0)

    sampled = rows["live_20261001_120002"]
    expected_241 = [round(i * 240 / 239) for i in range(240)]
    assert len(sampled.preview) == 240
    assert [point.start_s for point in sampled.preview] == [
        float(index) for index in expected_241
    ]
    assert [point.midi for point in sampled.preview] == [
        index % 128 for index in expected_241
    ]
    assert expected_241[0] == 0 and expected_241[-1] == 240
    assert all(a < b for a, b in zip(expected_241, expected_241[1:], strict=False))
    assert all(point.end_s - point.start_s == pytest.approx(0.25) for point in sampled.preview)
    assert sampled.notes == 241
    assert sampled.duration == pytest.approx(251.0)

    long_take = rows["live_20261001_120001"]
    expected_1000 = [round(i * 999 / 239) for i in range(240)]
    assert len(long_take.preview) == 240
    assert [point.start_s for point in long_take.preview] == [
        float(index) for index in expected_1000
    ]
    assert expected_1000[0] == 0 and expected_1000[-1] == 999
    assert all(a < b for a, b in zip(expected_1000, expected_1000[1:], strict=False))
    assert long_take.notes == 1000
    assert long_take.duration == pytest.approx(1001.0)


def test_a_take_without_notes_or_audio_still_summarizes(live_root):
    from v2m.core.takes import recent_takes

    _write(
        live_root,
        "live_20261027_184431",
        {"n_notes": 0, "duration_s": 0.0},
        audio=False,
    )

    rows = recent_takes()
    assert len(rows) == 1
    assert rows[0].preview == ()
    assert rows[0].bpm is None
    assert rows[0].audio is None
    assert rows[0].notes == 0
    assert rows[0].duration == 0.0


def test_preview_skips_a_negative_start_and_a_refused_row(live_root):
    """The preview applies the shared row rule; the other rows stay."""
    from v2m.core.takes import TakePoint, recent_takes

    _write(
        live_root,
        "live_20261001_120000",
        {
            "n_notes": 3,
            "duration_s": 2.0,
            "notes": [
                {"start_s": -0.1, "end_s": 0.5, "midi": 60},
                {"start_s": 0.2, "end_s": 0.7, "midi": 64, "confidence": "high"},
                {"start_s": 0.8, "end_s": 1.1, "midi": 67},
            ],
        },
    )

    rows = recent_takes()
    assert len(rows) == 1
    assert rows[0].preview == (TakePoint(start_s=0.8, end_s=1.1, midi=67),)


def test_a_report_with_a_foreign_duration_is_not_summarized(live_root):
    """Non-finite and negative declared durations are refused by the header rule."""
    from v2m.core.takes import recent_takes

    for index, duration in enumerate((float("nan"), float("inf"), -1.0)):
        _write(
            live_root,
            f"live_20261001_1200{index:02d}",
            {"n_notes": 3, "duration_s": duration},
        )
    assert recent_takes() == []


def test_home_archive_reads_once_and_sums_the_practice_week(live_root, monkeypatch):
    from v2m.core import takes

    calls = _counting_reports(monkeypatch)

    def boom(*_args, **_kwargs):
        raise AssertionError("home_archive must not call recent_takes")

    monkeypatch.setattr(takes, "recent_takes", boom)
    entries = [
        ("live_20261027_184431", 27, 12.3),
        ("live_20261027_183023", 43, 24.8),
        ("live_20261027_181300", 31, 25.176),
    ]
    for stem, notes, duration in entries:
        _write(live_root, stem, {"n_notes": notes, "duration_s": duration})

    archive = takes.home_archive()
    assert isinstance(archive, takes.HomeArchive)
    assert [row.stem for row in archive.takes] == [stem for stem, _, _ in entries]
    assert archive.week is not None
    assert archive.week.monday == dt.date(2026, 10, 26)
    assert archive.week.sunday == dt.date(2026, 11, 1)
    assert archive.week.takes == 3
    assert archive.week.notes == 101
    assert archive.week.seconds == pytest.approx(62.276)
    assert len(calls) == 3
    assert len(set(calls)) == 3


def test_week_counts_takes_beyond_the_six_shown(live_root, monkeypatch):
    from v2m.core import takes

    calls = _counting_reports(monkeypatch)
    entries = [
        ("live_20261027_120006", 7, 1.5),
        ("live_20261027_120005", 6, 1.6),
        ("live_20261027_120004", 5, 1.7),
        ("live_20261027_120003", 4, 1.8),
        ("live_20261027_120002", 3, 1.9),
        ("live_20261027_120001", 2, 2.0),
        ("live_20261027_120000", 1, 2.1),
    ]
    for stem, notes, duration in entries:
        _write(live_root, stem, {"n_notes": notes, "duration_s": duration})

    archive = takes.home_archive(limit=6)
    assert [row.stem for row in archive.takes] == [stem for stem, _, _ in entries[:6]]
    assert archive.week is not None
    assert archive.week.takes == 7
    assert archive.week.notes == 28
    assert archive.week.seconds == pytest.approx(12.6)
    assert len(calls) == 7
    assert len(set(calls)) == 7


def test_week_ignores_unreadable_reports_and_counts_by_folder_name(
    tmp_path, monkeypatch
):
    from v2m.core import takes

    root = tmp_path / "some_unreadable"
    root.mkdir()
    (root / "live_20261027_184430").mkdir(parents=True)
    (root / "live_20261027_184428").mkdir(parents=True)
    _write(root, "live_20261027_184431", {"n_notes": 4, "duration_s": 3.0})
    _write(root, "live_20261027_184429", {"n_notes": 6, "duration_s": 5.0})

    calls = _counting_reports(monkeypatch)
    archive = takes.home_archive(root=root)
    assert [row.stem for row in archive.takes] == [
        "live_20261027_184431",
        "live_20261027_184429",
    ]
    assert archive.week is not None
    assert archive.week.takes == 2
    assert archive.week.notes == 10
    assert archive.week.seconds == pytest.approx(8.0)
    assert len(calls) == len(set(calls))
    unreadable_report = root / "live_20261027_184430" / "live_20261027_184430.json"
    assert calls.count(unreadable_report) == 1

    empty_root = tmp_path / "all_unreadable"
    empty_root.mkdir()
    (empty_root / "live_20261027_184430").mkdir(parents=True)
    (empty_root / "live_20261027_184431").mkdir(parents=True)
    archive = takes.home_archive(root=empty_root)
    assert archive == takes.HomeArchive(takes=(), week=None)


def test_week_absent_above_forty_named_entries_without_extra_reads(
    tmp_path, monkeypatch
):
    from v2m.core import takes

    def stem(minute):
        return f"live_20261027_12{minute:02d}00"

    root_41 = tmp_path / "forty_one"
    root_41.mkdir()
    for minute in range(0, 35):
        (root_41 / stem(minute)).mkdir(parents=True)
    for minute in range(35, 41):
        _write(root_41, stem(minute), {"n_notes": 1, "duration_s": 1.0})

    calls = _counting_reports(monkeypatch)
    archive = takes.home_archive(root=root_41)
    assert [row.stem for row in archive.takes] == [
        stem(minute) for minute in range(40, 34, -1)
    ]
    assert archive.week is None
    assert len(calls) == 6
    assert {path.parent.name for path in calls} == {
        stem(minute) for minute in range(35, 41)
    }

    root_40 = tmp_path / "forty"
    root_40.mkdir()
    for minute in range(0, 34):
        if minute < 4:
            _write(
                root_40,
                stem(minute),
                {"n_notes": 2, "duration_s": 2.0},
            )
        else:
            (root_40 / stem(minute)).mkdir(parents=True)
    for minute in range(34, 40):
        _write(root_40, stem(minute), {"n_notes": 1, "duration_s": 1.0})

    calls = _counting_reports(monkeypatch)
    archive = takes.home_archive(root=root_40)
    assert [row.stem for row in archive.takes] == [
        stem(minute) for minute in range(39, 33, -1)
    ]
    assert archive.week is not None
    assert archive.week.takes == 10
    assert archive.week.notes == 14
    assert archive.week.seconds == pytest.approx(14.0)
    assert len(calls) == 40
    assert len(set(calls)) == 40


def test_week_bounds_run_monday_to_sunday_across_a_year_change(tmp_path):
    from v2m.core import takes

    root_a = tmp_path / "year_a"
    root_a.mkdir()
    _write(root_a, "live_20270103_235900", {"n_notes": 2, "duration_s": 1.0})
    _write(root_a, "live_20270102_235900", {"n_notes": 3, "duration_s": 2.0})
    _write(root_a, "live_20261228_000000", {"n_notes": 4, "duration_s": 3.0})
    _write(root_a, "live_20261227_235900", {"n_notes": 5, "duration_s": 4.0})
    (root_a / "live_20270104_000000").mkdir(parents=True)

    archive = takes.home_archive(root=root_a)
    assert archive.week is not None
    assert archive.week.monday == dt.date(2026, 12, 28)
    assert archive.week.sunday == dt.date(2027, 1, 3)
    assert archive.week.takes == 3
    assert archive.week.notes == 9
    assert archive.week.seconds == pytest.approx(6.0)
    assert "live_20270104_000000" not in [row.stem for row in archive.takes]

    root_b = tmp_path / "year_b"
    root_b.mkdir()
    _write(root_b, "live_20270104_000000", {"n_notes": 4, "duration_s": 2.5})
    _write(root_b, "live_20270103_235900", {"n_notes": 100, "duration_s": 100.0})

    archive = takes.home_archive(root=root_b)
    assert archive.week is not None
    assert archive.week.monday == dt.date(2027, 1, 4)
    assert archive.week.sunday == dt.date(2027, 1, 10)
    assert archive.week.takes == 1
    assert archive.week.notes == 4
    assert archive.week.seconds == pytest.approx(2.5)


def test_limit_zero_returns_empty_archive(live_root):
    from v2m.core import takes

    _write(live_root, "live_20261027_184431", {"n_notes": 4, "duration_s": 2.0})
    assert takes.home_archive(limit=0) == takes.HomeArchive(takes=(), week=None)
    assert takes.home_archive(limit=-2) == takes.HomeArchive(takes=(), week=None)
