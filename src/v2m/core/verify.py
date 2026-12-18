"""Verify one exported take: do the WAV and the JSON describe the SAME signal?

A GUI analysis hand-off can write one take's WAV under another take's name:
one folder's JSON and WAV then tell two different takes. This module is the
control the user (or a script) can run on any export: a take whose WAV
duration and JSON duration diverge is a WRONG take, whatever the analysis
says.

The verdict is a VALUE (`VerifyVerdict`): a status, the two measured
durations and the gap. The sentences are one rendering of it (`lines`), so
a caller never recovers meaning by counting lines — "nothing was on disk"
is `STATUS_NOTHING`, not "one line".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .i18n import tr
from .reading_rules import InvalidReading, declared_duration, reported_n_notes
from .takes import read_report, report_path, stem_path

# i18n keys (user-facing output): the table lives in i18n.py like every
# visible string — the AST guard (test_docs_guard) refuses them anywhere else.
VERIFY_DURATION_TOL_S = 0.1  # WAV vs JSON duration may differ by this much
VERIFY_OK = "verify ok"
VERIFY_BAD = "verify bad"
VERIFY_WAV = "verify wav"
VERIFY_JSON = "verify json"
VERIFY_GAP = "verify gap"
VERIFY_UNREADABLE = "verify unreadable"
VERIFY_NONE = "verify none"

# The verdict's four outcomes. NONE means nothing was on disk to judge.
STATUS_OK = "ok"
STATUS_BAD = "bad"
STATUS_UNREADABLE = "unreadable"
STATUS_NOTHING = "nothing"


@dataclass(frozen=True)
class VerifyVerdict:
    """What one take's artifacts say about each other, as measured facts.

    `status` is one of the four constants above. `wav_duration` and
    `json_duration` are the numbers actually read (None when the file was
    absent), `n_notes` the report's count and `gap_s` the absolute difference
    when it exceeds the tolerance — the coherence table can show the gap
    without parsing a sentence.
    """

    stem: Path
    status: str
    wav_name: str | None = None
    wav_duration: float | None = None
    wav_rate: int | None = None
    json_name: str | None = None
    json_duration: float | None = None
    n_notes: int | None = None
    gap_s: float | None = None

    @property
    def ok(self) -> bool:
        """True only when both artifacts were read and they agree."""
        return self.status == STATUS_OK

    @property
    def verified(self) -> bool | None:
        """The coherence gate: None when there was nothing on disk to verify."""
        return None if self.status == STATUS_NOTHING else self.ok

    def lines(self) -> list[str]:
        """The console rendering of this verdict, in the reading language."""
        if self.status == STATUS_NOTHING:
            return [tr(VERIFY_NONE).format(stem=self.stem)]
        body: list[str] = []
        if self.wav_name is not None:
            body.append(
                tr(VERIFY_WAV).format(
                    name=self.wav_name, dur=self.wav_duration, rate=self.wav_rate
                )
            )
        if self.status == STATUS_UNREADABLE:
            body.append(tr(VERIFY_UNREADABLE).format(name=self.json_name))
        if self.json_duration is not None:
            body.append(
                tr(VERIFY_JSON).format(
                    name=self.json_name, dur=self.json_duration, n=self.n_notes
                )
            )
        if self.gap_s is not None:
            body.append(
                tr(VERIFY_GAP).format(
                    dur_wav=self.wav_duration, dur_json=self.json_duration
                )
            )
        verdict = tr(VERIFY_OK) if self.ok else tr(VERIFY_BAD)
        return [verdict, *body]


def verify_take(stem: str | Path) -> VerifyVerdict:
    """Compare what a take's WAV and its JSON each tell.

    `stem` is the artifacts' common prefix (`prises_live/<take>/<take>`);
    missing files are simply skipped (a take exported without audio still
    verifies its JSON). A report that exists but cannot be read is
    `STATUS_UNREADABLE`: the pair cannot be judged, never "ok". The
    declared duration and note count follow the shared frozen-format rules
    (`reading_rules`); a foreign duration is unreadable, never an exception,
    and a report without `notes` stays readable.
    """
    stem = Path(stem)
    wav = stem_path(stem, ".wav")
    rep = report_path(stem)
    wav_duration: float | None = None
    wav_rate: int | None = None
    if wav.exists():
        import soundfile as sf

        info = sf.info(str(wav))
        wav_duration = info.frames / info.samplerate
        wav_rate = info.samplerate
    data = read_report(rep)
    status = STATUS_OK
    json_duration: float | None = None
    n_notes: int | None = None
    gap_s: float | None = None
    if data is None:
        if rep.exists():
            status = STATUS_UNREADABLE
    else:
        try:
            json_duration = declared_duration(data)
        except InvalidReading:
            status = STATUS_UNREADABLE
        else:
            n_notes = reported_n_notes(data)
            if wav_duration is not None:
                gap = abs(wav_duration - json_duration)
                if gap > VERIFY_DURATION_TOL_S:
                    status = STATUS_BAD
                    gap_s = gap
    if data is None and not rep.exists() and wav_duration is None:
        status = STATUS_NOTHING
    return VerifyVerdict(
        stem=stem,
        status=status,
        wav_name=wav.name if wav_duration is not None else None,
        wav_duration=wav_duration,
        wav_rate=wav_rate,
        json_name=rep.name if (data is not None or status == STATUS_UNREADABLE) else None,
        json_duration=json_duration,
        n_notes=n_notes,
        gap_s=gap_s,
    )


if __name__ == "__main__":  # pragma: no cover - manual diagnostic
    import sys

    for arg in sys.argv[1:]:
        verdict = verify_take(arg)
        print("\n".join(verdict.lines()))
        print()
        sys.exit(0 if verdict.ok else 1)
