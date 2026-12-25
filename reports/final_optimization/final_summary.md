# Final optimization summary

## Implemented changes

- Batched valid images into one FaceNet/SVM predictor call while retaining order and per-file failures.
- Fixed F1 chart key usage, contain-fit bounding-box mapping, mixed-batch selection handling, and early theme restoration.
- Lazy-loaded the Performance route and removed the narrow-phone minimum-width overflow.
- Added focused API, frontend, utility, and real-image parity/rejection tests.
- Preserved FaceNet, the SVM, model artifacts, datasets, preprocessing, evaluation reports, and threshold `0.490850749562907`.

## Verified results

- Original ML tests: 29 passed; backend tests: 12 passed; frontend tests: 13 passed.
- Full Python suite: 41 passed. Production build and TypeScript checking passed.
- Browser verified desktop/tablet/phone layout, theme persistence, known-player prediction, unknown rejection, mixed batch, and performance chart.
- No artifact, dataset, or original evaluation-report paths are modified.

## Measured performance

- Ten-image batch median group time: 353.18ms versus 1,387.17ms for ten serial single requests, a measured 3.93× median throughput gain on the same local CPU workload.
- Initial JavaScript chunk: 346.02 kB versus the 763.28 kB monolith (54.7% smaller for initial load). Combined route JavaScript is 766.38 kB; total bundle size did not decrease.
- Warm single prediction median: 131.62ms wall / 115.04ms FaceNet embedding. Cold first-use remains seconds and was not optimized away.

## Failures and limitations

- Final automated suites had no failures. Python emitted three upstream deprecation warnings.
- Actual browser file-download event was not captured; CSV output/helper tests passed but do not prove a file was saved.
- Multi-face rendering and real live outage/model-not-ready browser states were not manually verified.
- Small local benchmark sample and CPU/environment variability limit generalization. FaceNet cold initialization remains high; unknown-person evaluation and identity accuracy remain constrained by the existing dataset.

## Fedora Linux start commands

From the repository root, use two terminals.

**Terminal 1 — backend**

```bash
cd backend
../.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8002
```

**Terminal 2 — frontend**

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. If using a different backend port, configure the frontend base URL accordingly. For example, to use port 8000:

```bash
cd frontend
VITE_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```

## Reports

- [Audit report](audit_report.md)
- [UI verification](ui_verification.md)
- [Performance benchmark](performance_benchmark.md)
- [Test report](test_report.md)
