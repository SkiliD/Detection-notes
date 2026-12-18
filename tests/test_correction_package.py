"""The blind package: five coded renders, a key, and no version in `renders/`.

The take is the render suite's two-note excerpt: the first note is 20 cents
flat with a +30-cent target, the second is an expressive `keep`. The tests read
the written files back, because the package's product is what a listener
receives, not what the renderer returned in memory.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from v2m.core.correction import NoteTarget
from v2m.core.correction_package import (
    KEY_FIELDS,
    blind_codes,
    package_renders,
)
from v2m.core.correction_render import (
    ALL_VERSIONS,
    RenderMetadata,
    check_trials,
    render_versions,
)
from v2m.core.mapping import MappingEntry, NoteMapping
from v2m.core.notes import Note

SR = 22050
_FINGERPRINT = "a" * 64
_TAKE_HASH = "b" * 64


def _tone(frequency: float, duration: float, amplitude: float = 0.3) -> np.ndarray:
    """One steady tone with a 10 ms fade at each end, so it starts clean."""
    samples = int(round(duration * SR))
    t = np.arange(samples) / SR
    envelope = np.ones(samples)
    fade = min(int(0.01 * SR), samples // 4)
    if fade:
        envelope[:fade] = np.linspace(0.0, 1.0, fade)
        envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    return (amplitude * envelope * np.sin(2.0 * np.pi * frequency * t)).astype(
        np.float32
    )


def _study_take() -> tuple[np.ndarray, list[Note], dict[int, NoteTarget]]:
    """2 notes: the first 20 cents flat with a +30-cent target, the second kept."""
    signal = np.zeros(int(1.10 * SR), dtype=np.float32)
    first = _tone(220.0 * 2.0 ** (-20.0 / 1200.0), 0.40)
    second = _tone(329.6275569128699, 0.40)
    signal[int(0.10 * SR) : int(0.10 * SR) + len(first)] = first
    signal[int(0.60 * SR) : int(0.60 * SR) + len(second)] = second
    notes = [
        Note(start=0.10, end=0.50, midi=57, confidence=0.9, deviation=-0.20),
        Note(start=0.60, end=1.00, midi=64, confidence=0.9, deviation=0.0),
    ]
    targets = {0: NoteTarget(0, 30.0), 1: NoteTarget(1, None, "keep")}
    return signal, notes, targets


def _study_mapping() -> NoteMapping:
    return NoteMapping(
        entries=(
            MappingEntry(0, 0, None, 1.0),
            MappingEntry(1, 1, None, 1.0),
        ),
        unmatched_analysis=(),
        fingerprint=_FINGERPRINT,
    )


def _metadata() -> RenderMetadata:
    return RenderMetadata(
        take="excerpt.wav",
        take_sha256=_TAKE_HASH,
        truth="excerpt.truth.json",
        targets="excerpt.targets.json",
        analysis_fingerprint=_FINGERPRINT,
        reference_a4_hz=442.0,
    )


@pytest.fixture(scope="module")
def study():
    signal, notes, targets = _study_take()
    versions = render_versions(signal, SR, notes, targets)
    return versions, _study_mapping(), _metadata()


def test_the_blind_package_codes_the_five_renders_and_writes_the_key(
    study, tmp_path
):
    versions, mapping, metadata = study
    package = package_renders(
        versions,
        mapping,
        metadata,
        tmp_path,
        "e01",
        seed=7,
        target_source="reference",
    )

    assert package.codes == blind_codes(7)
    assert set(package.codes) == set(ALL_VERSIONS)
    assert len(set(package.codes.values())) == 5
    assert all(
        len(code) == 3 and code.isdigit() for code in package.codes.values()
    )
    assert set(package.renders) == set(ALL_VERSIONS)
    assert set(package.plans) == {"B", "C", "D", "E"}
    assert set(package.checks) == set(ALL_VERSIONS)
    assert package.key == tmp_path / "key.csv"
    assert package.key.parent == tmp_path

    renders_dir = tmp_path / "renders"
    files = list(renders_dir.iterdir())
    assert len(files) == 5
    assert {path.name for path in files} == {
        f"{package.codes[version]}.wav" for version in ALL_VERSIONS
    }
    # no version name, and no letter at all, survives in renders/
    assert all(path.stem.isdigit() and len(path.stem) == 3 for path in files)
    assert all(
        not any(character.isalpha() for character in path.stem) for path in files
    )
    for version, path in package.renders.items():
        info = sf.info(str(path))
        assert info.frames == len(versions[version].signal)
        assert info.samplerate == SR
        data, rate = sf.read(str(path), dtype="float32")
        assert rate == SR
        # the code carries THAT version's audio, not just some render
        assert np.allclose(data, versions[version].signal, atol=1e-4)

    with package.key.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(KEY_FIELDS)
        rows = list(reader)
    assert len(rows) == 5
    assert [row["code"] for row in rows] == sorted(package.codes.values())
    by_version = {row["version"]: row for row in rows}
    assert set(by_version) == set(ALL_VERSIONS)
    for version in ALL_VERSIONS:
        row = by_version[version]
        assert row["code"] == package.codes[version]
        assert row["seed"] == "7"
        assert row["take"] == metadata.take
        assert row["excerpt"] == "e01"
        assert row["target_source"] == "reference"
        assert row["render_sha256"] == hashlib.sha256(
            package.renders[version].read_bytes()
        ).hexdigest()
        if version == "A":
            assert row["plan_sha256"] == ""
        else:
            assert row["plan_sha256"] == hashlib.sha256(
                package.plans[version].read_bytes()
            ).hexdigest()

    for version, path in package.plans.items():
        assert path.name == f"{package.codes[version]}.plan.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["format"] == "v2m-correction-plan/1"
        assert "version" not in document
    assert not (tmp_path / "plans" / f"{package.codes['A']}.plan.json").exists()

    for version, path in package.checks.items():
        assert path.name == f"{package.codes[version]}.checks.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["format"] == "v2m-render-checks/1"
        assert "version" not in document
        assert document["code"] == package.codes[version]
        assert document["wav"] == f"{package.codes[version]}.wav"
        assert document["wav_sha256"] == by_version[version]["render_sha256"]
        for trial in document["trials"]:
            left, right = trial["pair"].split("/")
            assert left in package.codes.values()
            assert right in package.codes.values()
        if version == "A":
            assert document["plan"] is None
            assert document["plan_sha256"] is None
        else:
            assert document["plan"] == f"{package.codes[version]}.plan.json"
            assert document["plan_sha256"] == by_version[version]["plan_sha256"]


def test_the_shipped_wavs_pass_the_trial_check(study, tmp_path):
    """The check is re-run on the PCM_16 files the listener will hear."""
    versions, mapping, metadata = study
    package = package_renders(versions, mapping, metadata, tmp_path, "e01", seed=7)
    decoded = {}
    for version, path in package.renders.items():
        data, rate = sf.read(str(path), dtype="float32")
        assert rate == SR
        decoded[version] = replace(versions[version], signal=data)
    plan = versions["B"].plan
    assert plan is not None
    assert all(trial.ok for trial in check_trials(decoded, plan.shifts))


def test_blind_codes_are_three_digits_unique_and_seeded():
    first = blind_codes(7)
    assert first == blind_codes(7)
    assert set(first) == set(ALL_VERSIONS)
    values = list(first.values())
    assert len(set(values)) == 5
    assert all(
        len(code) == 3 and code.isdigit() and 100 <= int(code) <= 999
        for code in values
    )
    assert first != blind_codes(8)


@pytest.mark.parametrize("seed", [-1, True, 1.5])
def test_a_bad_seed_is_refused(seed):
    with pytest.raises(ValueError, match="seed"):
        blind_codes(seed)


def test_a_second_package_cannot_overwrite_the_first(study, tmp_path):
    versions, mapping, metadata = study
    first = package_renders(versions, mapping, metadata, tmp_path, "e01", seed=7)
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    with pytest.raises(ValueError, match="key.csv"):
        package_renders(versions, mapping, metadata, tmp_path, "e01", seed=7)
    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert first.key.exists()


def test_a_non_empty_renders_folder_is_refused(study, tmp_path):
    versions, mapping, metadata = study
    renders_dir = tmp_path / "renders"
    renders_dir.mkdir()
    leftover = renders_dir / "excerpt_a.wav"
    leftover.write_bytes(b"stale")
    with pytest.raises(ValueError, match="renders/"):
        package_renders(versions, mapping, metadata, tmp_path, "e01", seed=7)
    assert leftover.read_bytes() == b"stale"
    assert not (tmp_path / "key.csv").exists()


def test_a_bundle_folder_that_is_a_file_is_refused(study, tmp_path):
    versions, mapping, metadata = study
    (tmp_path / "renders").write_bytes(b"not a folder")
    with pytest.raises(ValueError, match="renders/"):
        package_renders(versions, mapping, metadata, tmp_path, "e01", seed=7)
    assert not (tmp_path / "key.csv").exists()


def test_a_missing_version_is_refused(study, tmp_path):
    versions, mapping, metadata = study
    incomplete = {
        version: rendered
        for version, rendered in versions.items()
        if version != "E"
    }
    with pytest.raises(ValueError, match="missing: E"):
        package_renders(incomplete, mapping, metadata, tmp_path, "e01", seed=7)
    assert list(tmp_path.iterdir()) == []


def test_a_missing_plan_is_refused(study, tmp_path):
    versions, mapping, metadata = study
    broken = dict(versions)
    broken["C"] = replace(versions["C"], plan=None)
    with pytest.raises(ValueError, match="version C has no plan"):
        package_renders(broken, mapping, metadata, tmp_path, "e01", seed=7)
    assert list(tmp_path.iterdir()) == []


def test_an_empty_target_source_is_refused(study, tmp_path):
    versions, mapping, metadata = study
    with pytest.raises(ValueError, match="target_source"):
        package_renders(
            versions, mapping, metadata, tmp_path, "e01", seed=7, target_source=" "
        )
    assert list(tmp_path.iterdir()) == []


def test_a_destination_that_is_a_file_is_refused(study, tmp_path):
    versions, mapping, metadata = study
    destination = tmp_path / "bundle.wav"
    destination.write_bytes(b"not a folder")
    with pytest.raises(ValueError, match="directory"):
        package_renders(versions, mapping, metadata, destination, "e01", seed=7)
    assert destination.read_bytes() == b"not a folder"


def test_a_non_empty_plans_folder_is_refused(study, tmp_path):
    versions, mapping, metadata = study
    plans = tmp_path / "plans"
    plans.mkdir()
    (plans / "old.plan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="plans/"):
        package_renders(versions, mapping, metadata, tmp_path, "e01", seed=7)
    assert not (tmp_path / "key.csv").exists()


def test_a_failed_trial_writes_no_bundle(study, tmp_path):
    versions, mapping, metadata = study
    broken = dict(versions)
    broken["C"] = replace(versions["C"], signal=versions["A"].signal)
    with pytest.raises(ValueError, match="B/C"):
        package_renders(broken, mapping, metadata, tmp_path, "e01", seed=7)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("excerpt", ["", "e/01", ".."])
def test_a_bad_excerpt_is_refused(study, tmp_path, excerpt):
    versions, mapping, metadata = study
    with pytest.raises(ValueError, match="excerpt"):
        package_renders(versions, mapping, metadata, tmp_path, excerpt, seed=7)
    assert list(tmp_path.iterdir()) == []
