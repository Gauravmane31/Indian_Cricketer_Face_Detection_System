# Performance benchmark

## Environment and method

- Python 3.12.16, TensorFlow 2.16.2, OpenCV 4.11.0, CPU inference, local loopback API.
- Same trained artifacts and preprocessing; no GPU assumption.
- Warm single-request measurements used ten predictions after a warm-up call.
- Throughput comparison warmed both paths, then ran ten groups of ten serial single-image POST requests and ten ten-image batch POST requests. Each request contained the same held-out Virat Kohli test image repeated ten times in the batch; this isolates call batching and keeps input/artifacts identical.
- Group p95 uses nearest-rank with only ten groups, so p95 equals the largest observation and is a small-sample statistic.

## Single-image warm latency

Ten warmed predictions; stage measurements are from the API timing payload. Wall latency also includes the local HTTP request.

| Stage | Median (ms) | Mean (ms) | p95 (ms) |
|---|---:|---:|---:|
| Model/service initialization at startup* | 2.00 | — | — |
| Image decode | 0.76 | 0.77 | 1.29 |
| Face detection | 11.30 | 10.75 | 14.71 |
| FaceNet embedding | 115.04 | 120.29 | 157.91 |
| SVM classification | 0.75 | 0.72 | 1.01 |
| API internal total | 128.01 | 133.94 | 176.73 |
| HTTP wall time | 131.62 | 137.14 | 180.11 |

`*` The current `/api/health` response reported `model_load_seconds: 0.002`. That startup measurement covers `ModelService` initialization/predictor loading, not the lazy FaceNet model load on first inference.

The user-provided reference was 6,509.1ms embedding / 6,565.0ms total. A separate observed cold first-use request during this work took approximately 8.93s total / 8.85s embedding. These cold observations are initialization-sensitive and are not directly comparable to the warmed measurements above. The warmed median confirms FaceNet remains the dominant per-request stage; decode, detection, and classification are not meaningful optimization targets by comparison.

## Ten-image serial versus batch throughput

| Ten-image request strategy | Median group time (ms) | Mean group time (ms) | p95 group time (ms) |
|---|---:|---:|---:|
| Ten sequential single-image requests | 1,387.17 | 1,383.24 | 1,450.79 |
| One ten-image batch request | 353.18 | 349.86 | 381.64 |

The median group latency improved **3.93×** for the measured ten-image workload. The batch path's median internal FaceNet stage was 241.84ms for ten faces (versus about 10 × 115ms across independent warm single calls). Its batch classification median was 0.74ms and internal total median was 347.70ms. These are local CPU measurements, not a service-level guarantee.

The benchmarked real single and batch response both identified the known sample as Virat Kohli. Automated API tests additionally compare prediction class, rejection decision, and score for the same real image; the preserved threshold is unchanged. Earlier microbenchmarks found batch-vs-single score differences below `3e-8`; these are floating-point level differences and did not change decisions in the tested sample.

## Cold-start interpretation

The original reference run and observed cold run are much slower than warm inference because FaceNet is loaded lazily on first prediction. Forcing a warm-up at server startup would shift this time into startup rather than eliminate the work. FaceNet remains cached after first use. No unsafe model conversion, alternate runtime, CPU-thread override, lower input resolution, or preprocessing change was made.

## Frontend production bundle

Latest `npm run build` and TypeScript check succeeded.

| Output | Uncompressed | Gzip |
|---|---:|---:|
| Initial application JavaScript | 346.02 kB | 111.95 kB |
| Deferred Performance route JavaScript | 420.36 kB | 119.63 kB |
| CSS | 19.59 kB | 5.07 kB |

The prior monolithic JavaScript reference was 763.28 kB. The initial route is now about **54.7% smaller** (346.02 kB), because Performance/Recharts is deferred. Combined JS across routes is 766.38 kB, about 3.10 kB (0.4%) larger than the prior monolith; this is a loading improvement, not a total-bundle reduction. No functionality or dependency was removed to reach the initial-route size.
