# React + FastAPI Migration Performance Comparison

## Environment

- Python 3.12.16
- TensorFlow 2.16.2
- OpenCV 4.11.0.86
- CPU-based FaceNet-SVM inference
- React/Vite production build
- Local loopback HTTP

## Baseline vs migrated architecture

The baseline and new application use the same `src.preprocessing`, `src.face_detector`, FaceNet embedding predictor, SVM artifact, preprocessing order, and rejection threshold. The React frontend does not make ML inference faster.

## API measurements

One real held-out image request:

| Stage | Measured |
|---|---:|
| Image decode | 9.4 ms |
| Face detection | 22.1 ms |
| FaceNet embedding | 6509.1 ms |
| SVM classification | 14.2 ms |
| API total | 6565.0 ms |

Health/model startup state:

- Model ready after startup
- Missing or invalid artifacts are reported explicitly
- The model service holds one predictor instance

## Frontend build

- Production build: successful
- TypeScript check: successful
- JS bundle: 763.28 kB uncompressed
- CSS bundle: 19.32 kB uncompressed
- Build emitted a bundle-size advisory for the single application bundle

No accurate before/after end-to-end UI latency claim is made because the Streamlit UI and FastAPI architecture are not benchmarked by the same automated request harness. The main architectural benefit is separation of responsibilities and a maintained API contract, not ML speed.
