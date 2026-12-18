# PESTO streaming spike

- `streaming=True` uses the packaged `StreamingCQT`; it is stateful and low-level.
- No model-level reset; the documented path is one fresh model per stream.
  `CachedPadding1d.init_cache()` can reset the CQT cache manually.
- The comparison uses a one-shot inference on the same audio as reference.
- Peak RSS includes that reference model; no standalone streaming-only figure is claimed.
- The closing interpretation describes the default demo/chant run; for other
  inputs the tables are authoritative.

## demo.wav (9.50 s)

| chunk s | first s | median s | p95 s | max s | RTF | CPU % | peak RSS MB | frames (stream/ref) | delay frames | p50 cents | p90 cents | ≤50 cents |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.0062 | 0.0058 | 0.0062 | 0.0065 | 0.0576 | 776 | 438 | 855/948 | 50 | 33.3 | 200.0 | 57.9% |
| 0.2 | 0.0064 | 0.0061 | 0.0071 | 0.0081 | 0.0307 | 778 | 444 | 902/948 | 12 | 15.5 | 101.8 | 88.1% |
| 0.5 | 0.0116 | 0.0116 | 0.0124 | 0.0124 | 0.0231 | 785 | 447 | 931/948 | -3 | 0.0 | 33.3 | 98.0% |
| 1.0 | 0.0209 | 0.0210 | 0.0227 | 0.0227 | 0.0210 | 779 | 448 | 940/948 | -5 | 0.0 | 33.3 | 99.9% |
| 2.0 | 0.0412 | 0.0406 | 0.0419 | 0.0419 | 0.0203 | 776 | 451 | 945/948 | -7 | 0.0 | 5.2 | 100.0% |

`delay frames` and cents use the best alignment over ±200 frames. The
stream loses frames at start-up and has boundary frames; cents are masked
to voiced frames (both confidence > 0.5). Latency columns are chunk
latencies within one stream, aggregated over repeats. Read the table for
the current input; large boundary loss below 0.5 s is the main limit. This
is promising for a chunked/offline path, not a validated live integration.

## chant.wav (13.41 s)

| chunk s | first s | median s | p95 s | max s | RTF | CPU % | peak RSS MB | frames (stream/ref) | delay frames | p50 cents | p90 cents | ≤50 cents |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.0058 | 0.0057 | 0.0062 | 0.0067 | 0.0565 | 772 | 562 | 1207/1338 | 54 | 100.0 | 666.7 | 38.7% |
| 0.2 | 0.0065 | 0.0061 | 0.0066 | 0.0072 | 0.0307 | 775 | 564 | 1274/1338 | 12 | 66.7 | 466.7 | 46.0% |
| 0.5 | 0.0117 | 0.0117 | 0.0125 | 0.0130 | 0.0234 | 796 | 563 | 1314/1338 | -1 | 33.3 | 166.7 | 67.9% |
| 1.0 | 0.0213 | 0.0208 | 0.0222 | 0.0222 | 0.0208 | 785 | 566 | 1327/1338 | -5 | 0.4 | 66.7 | 84.6% |
| 2.0 | 0.0411 | 0.0410 | 0.0434 | 0.0434 | 0.0205 | 782 | 570 | 1334/1338 | -7 | 0.0 | 33.3 | 97.5% |

`delay frames` and cents use the best alignment over ±200 frames. The
stream loses frames at start-up and has boundary frames; cents are masked
to voiced frames (both confidence > 0.5). Latency columns are chunk
latencies within one stream, aggregated over repeats. Read the table for
the current input; large boundary loss below 0.5 s is the main limit. This
is promising for a chunked/offline path, not a validated live integration.

