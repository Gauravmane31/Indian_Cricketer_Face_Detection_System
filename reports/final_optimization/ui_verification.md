# UI verification

## Environment and browser evidence

The React app was exercised in the available Playwright browser at `http://127.0.0.1:5173` with the FastAPI app on port 8001. The browser reports CSS viewport widths scaled from the requested desktop/tablet/phone dimensions; the measured widths were 1152px, 614px, and 312px.

| Area | Result | Evidence / limitation |
|---|---|---|
| Desktop navigation and dashboard | Verified | Dashboard and navigation rendered; backend/model status and class cards populated. |
| Tablet/phone navigation | Verified | Mobile menu controls displayed at 614px and 312px; navigation drawer was exercised. |
| Responsive layout | Verified after fix | No document-width overflow at 1152px, 614px, or 312px CSS widths. |
| Theme and persistence | Verified | Switched theme and reloaded; saved theme remained active. |
| File picker, preview, known player | Verified | Selected a real held-out image; preview, detected face, overlay, and Virat Kohli result rendered. |
| Unknown rejection | Verified | `data/splits/unknown/test/Dinesh Karthik/Image_1.jpg` rendered as **Unknown Player**, **Rejected**, score **39.3%** (below the unchanged 49.085% threshold). |
| Batch with valid and invalid files | Verified | Real valid image remained processed while an unsupported README file was shown as an item error. |
| Performance page | Verified | Deferred route rendered and the chart used the report's actual `f1-score` values. |
| Invalid file type | Verified by automated tests | Unsupported type is rejected before an API request. |
| Corrupt image / no-face behavior | Verified by backend tests | API returns explicit errors; no prediction-shaped success fallback. |
| Upload-size limit | Verified by frontend validation tests | Oversized files are rejected before submission. |
| Backend unavailable / model not ready | Verified by frontend tests | The unavailable and not-ready status branches are covered with mocked API responses; not separately simulated by taking down the live browser backend. |
| Bounding-box scaling | Verified by focused unit tests and real preview | Covers contain-fit offsets and scale; known-image overlay rendered in the browser. |
| Multiple-face result rendering | Backend coverage only | Multiple-face inference is tested, but a multi-face image was not confirmed in the browser during this run. |
| Drag-and-drop | Frontend test coverage | Drop handler accepts a supported image in the component test; a physical drag gesture was not performed in the browser. |
| CSV values | Frontend test coverage | CSV construction and download-helper invocation tests pass. |
| Actual CSV file download | Not verified | The browser's Playwright download event timed out; do not treat helper/unit coverage as proof of a downloaded file. |

## Manual checks still pending

1. Confirm a CSV file is actually saved and inspect its contents in a browser/desktop environment that exposes download events.
2. Exercise a genuine multi-face photo in the browser and verify each overlay aligns with its result.
3. Perform physical drag-and-drop and validate corrupt/oversized files through the browser UI on a normal desktop and mobile device.
4. Simulate a live backend outage and model initialization failure in the browser, beyond the frontend tests that mock those responses.
