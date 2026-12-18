# PESTO spike results

- Generated: 2026-12-06T23:53:30
- Python: 3.12.10 on Windows-11-10.0.26300-SP0
- CPU: 8 physical / 16 logical
- PESTO: 2.0.1; torch: 2.11.0+cpu; torchaudio: 2.11.0+cpu
- Isolated site-packages: 753.4 MB
- torchcodec installed: False
- torchaudio.load: {'ok': False, 'error': 'ImportError: TorchCodec is required for load_with_torchcodec. Please install torchcodec to use this function.'}
- streaming API: {'available': True, 'kwargs_accepted': True, 'cqt_class': 'StreamingCQT', 'high_level_predict_streaming': False, 'stateful': True}

## Verdict (package-level, not legal advice)

- **LGPL-3.0**: not a blocker for internal use/no distribution; a
  distributed application must meet LGPL source/license/relink duties.
- **torch**: BSD-3-Clause, so not a license blocker; its installed
  footprint is the dependency-install packaging burden for a slim desktop
  distribution. The 753.4 MB is the full isolated environment; the project
  already has numpy/scipy/soundfile, so the marginal cost is mostly torch.
- **Streaming**: `streaming=True` exists but has no model-level reset and
  loses start/boundary frames; good voiced agreement at 1–2 s is not a
  live validation.
- **Scope**: dependency installation and PyPI wheels only; no frozen app was
  built. This is not a full transitive-license/weight audit.

## Model load

| step ms | load s | parameters | weight MB | load RSS delta MB |
|---:|---:|---:|---:|---:|
| 10.0 | 0.107 | 2186766 | 0.63 | 35 |
| 20.0 | 0.036 | 2186766 | 0.63 | 14 |

Load RSS is incremental inside one worker: the 20 ms model is loaded after
the 10 ms model, so its delta is not a cold-start figure.

## Packaging

Isolated site-packages: **753.4 MB**.

| package | version | license | package tree MB |
|---|---|---|---:|
| pesto-pitch | 2.0.1 | OSI Approved :: GNU Lesser General Public License v3 (LGPLv3) | 0.73 |
| torch | 2.11.0 | BSD-3-Clause | 447.52 |
| torchaudio | 2.11.0 | OSI Approved :: BSD License | 2.32 |
| numpy | 2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | 31.02 |
| scipy | 1.18.1 | OSI Approved :: BSD License | 109.20 |
| soundfile | 0.14.0 | OSI Approved :: BSD License | 2.35 |

PESTO is LGPL-3.0 (declared by the upstream repository and its PyPI classifier; the PyPI `License` field itself is empty). Torch is BSD-3-Clause. The spike is local and is not distributed.

### PyPI wheels (pinned versions, 2026-12-06)

| wheel | bytes |
|---|---:|
| torch-2.11.0-cp312-cp312-win_amd64.whl | 114556047 |
| torch-2.11.0-cp312-cp312-manylinux_2_28_x86_64.whl | 530712279 |
| torchaudio-2.11.0-cp312-cp312-win_amd64.whl | 328663 |
| pesto_pitch-2.0.1-py3-none-any.whl | 627938 |

The Linux default wheel can pull CUDA packages; use the PyTorch CPU index on Linux. These figures are Windows CPU for the installed tree.

## Full-file inference

| audio | s | step ms | threads | median s | p95 s | max s | RTF | CPU % | peak RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| demo.wav | 9.5 | 10 | 1 | 0.966 | 0.981 | 0.981 | 0.1017 | 91 | 466 |
| demo.wav | 9.5 | 10 | 2 | 0.583 | 0.608 | 0.608 | 0.0613 | 197 | 466 |
| demo.wav | 9.5 | 10 | 4 | 0.314 | 0.323 | 0.323 | 0.0330 | 388 | 468 |
| demo.wav | 9.5 | 10 | 8 | 0.181 | 0.182 | 0.182 | 0.0190 | 766 | 470 |
| demo.wav | 9.5 | 20 | 1 | 0.469 | 0.482 | 0.482 | 0.0494 | 100 | 478 |
| demo.wav | 9.5 | 20 | 2 | 0.306 | 0.312 | 0.312 | 0.0322 | 198 | 479 |
| demo.wav | 9.5 | 20 | 4 | 0.168 | 0.168 | 0.168 | 0.0176 | 409 | 480 |
| demo.wav | 9.5 | 20 | 8 | 0.093 | 0.097 | 0.097 | 0.0098 | 786 | 482 |
| chant.wav | 13.4 | 10 | 1 | 1.359 | 1.394 | 1.394 | 0.1013 | 97 | 543 |
| chant.wav | 13.4 | 10 | 2 | 0.836 | 0.853 | 0.853 | 0.0623 | 194 | 544 |
| chant.wav | 13.4 | 10 | 4 | 0.449 | 0.453 | 0.453 | 0.0335 | 391 | 546 |
| chant.wav | 13.4 | 10 | 8 | 0.254 | 0.256 | 0.256 | 0.0189 | 770 | 550 |
| chant.wav | 13.4 | 20 | 1 | 0.682 | 0.692 | 0.692 | 0.0509 | 94 | 561 |
| chant.wav | 13.4 | 20 | 2 | 0.421 | 0.427 | 0.427 | 0.0314 | 194 | 562 |
| chant.wav | 13.4 | 20 | 4 | 0.227 | 0.230 | 0.230 | 0.0170 | 401 | 563 |
| chant.wav | 13.4 | 20 | 8 | 0.128 | 0.130 | 0.130 | 0.0096 | 791 | 566 |
| synthetic_60s.wav | 60.0 | 10 | 1 | 6.037 | 6.119 | 6.119 | 0.1006 | 98 | 1527 |
| synthetic_60s.wav | 60.0 | 10 | 2 | 3.668 | 3.721 | 3.721 | 0.0611 | 195 | 1529 |
| synthetic_60s.wav | 60.0 | 10 | 4 | 1.970 | 2.022 | 2.022 | 0.0328 | 393 | 1531 |
| synthetic_60s.wav | 60.0 | 10 | 8 | 1.138 | 1.152 | 1.152 | 0.0190 | 776 | 1533 |
| synthetic_60s.wav | 60.0 | 20 | 1 | 2.958 | 3.066 | 3.066 | 0.0493 | 98 | 1558 |
| synthetic_60s.wav | 60.0 | 20 | 2 | 1.824 | 1.858 | 1.858 | 0.0304 | 194 | 1559 |
| synthetic_60s.wav | 60.0 | 20 | 4 | 0.993 | 1.006 | 1.006 | 0.0165 | 392 | 1560 |
| synthetic_60s.wav | 60.0 | 20 | 8 | 0.573 | 0.579 | 0.579 | 0.0095 | 776 | 1562 |

`p95` is nearest-rank. With five repeats it equals the maximum; the max is
shown separately rather than presenting a five-sample tail as a p95.


## One-shot chunk calls (not stateful streaming)

| chunk s | step ms | threads | median s | p95 s | CPU % (n/a under 50 ms) | peak RSS MB |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 10 | 8 | 0.006 | 0.007 | n/a | 302 |
| 0.20 | 10 | 8 | 0.006 | 0.007 | n/a | 310 |
| 0.50 | 10 | 8 | 0.012 | 0.012 | n/a | 314 |
| 1.00 | 10 | 8 | 0.022 | 0.023 | n/a | 327 |
| 2.00 | 10 | 8 | 0.043 | 0.050 | n/a | 342 |
| 0.10 | 20 | 8 | 0.005 | 0.005 | n/a | 320 |
| 0.20 | 20 | 8 | 0.007 | 0.007 | n/a | 324 |
| 0.50 | 20 | 8 | 0.008 | 0.009 | n/a | 334 |
| 1.00 | 20 | 8 | 0.013 | 0.013 | n/a | 338 |
| 2.00 | 20 | 8 | 0.022 | 0.023 | n/a | 339 |
