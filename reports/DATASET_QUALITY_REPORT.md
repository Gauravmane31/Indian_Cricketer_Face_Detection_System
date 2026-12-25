# DATASET QUALITY REPORT

**Date:** 2026-12-23  
**Full Manifest:** [data/metadata/large_scale_manifest.csv](../data/metadata/large_scale_manifest.csv)  
**Machine Summary:** [data/metadata/large_scale_quality_summary.json](../data/metadata/large_scale_quality_summary.json)  
**Scan Runtime:** `37.82 s` (read-only across all `324` local folders / `7,687` files; source downloads untouched)

---

## 1. Global Integrity & File Breakdown

| Metric | Men's (245 folders) | Women's (79 folders) | Total (324 folders) |
|---|---:|---:|---:|
| Total image files | 6,107 | 1,580 | **7,687** |
| **Globally unique valid** | **6,067** | **1,566** | **7,633** |
| Unsupported format (`.gif`) | 12 | 5 | **17** |
| Exact duplicate extra files | 15 | 9 | **24** (`22` groups) |
| Corrupt / decompression-bomb rejected | 13 | 0 | **13** |
| Width px (min / mean / max) | 66 / 741.5 / 5,376 | 100 / 739.2 / 7,360 | — |
| Height px (min / mean / max) | 72 / 593.2 / 6,720 | 87 / 692.1 / 5,760 | — |

**File extensions:** `.jpg` (`7,079`), `.jpeg` (`351`), `.png` (`236`), `.gif` (`17`), `.jfif` (`3`), `.bmp` (`1`).  
**Decompression-bomb protection triggered:** PIL warned on two oversized images (`30.1 MP` and `36.2 MP` exceeding the `25 MP` cap) plus two malformed EXIF headers.

> **Important distinction:** `data/registry/players.json` stores **per-folder** unique SHA-256 counts (sum: `6,103` men + `1,580` women = `7,683`), which counts a cross-identity duplicate once in each folder. Global deduplication across all folders yields **`7,633` valid unique images** (`6,067` men + `1,566` women).

## 2. Critical Finding: 19 Cross-Identity Exact Duplicate Groups

Our global SHA-256 scan caught **19 exact duplicate collisions across different player folders**—confirming why automated scraping folders must NEVER be trusted without deduplication and human review:

- **Cross-gender collision:** `Pochiah Krishnamurthy/Image_14.jpg` === `Veda Krishnamurthy/Image_6.jpg`
- **3-way cross-gender collision:** `Rashid Patel/Image_6.jpg` === `Vivek Razdan/Image_4.jpg` === `Yastika Bhatia/Image_15.jpg`
- **Surname collisions:** `Bindeshwari Goyal` / `Rajeshwari Goyal`, `Gundappa Viswanath` / `Sadanand Viswanath`, `Mohinder Amarnath` / `Surinder Amarnath`, `Surinder Amarnath` / `Surinder Khanna`
- **Multi-file overlap:** `Gagan Khoda` and `Jatin Paranjpe` share **4 identical image files**

All 19 examples are recorded in `large_scale_quality_summary.json` and surfaced in the React **Dataset Manager** UI.

## 3. Stratified Haar Cascade Face-Detection Audit (`n=240` real images)

Deterministic evenly-spaced sample (`120` men + `120` women valid images):

| Group | Sampled | Single Face | Multiple Faces | No Face | Mean Laplacian Blur |
|---|---:|---:|---:|---:|---:|
| Men's | 120 | **80 (66.7%)** | 30 (25.0%) | 10 (8.3%) | 683.66 |
| Women's | 120 | **68 (56.7%)** | 33 (27.5%) | 19 (15.8%) | 673.27 |

**Key bias & detector finding:** OpenCV Haar Cascade achieves a **10.0 percentage-point lower single-face detection rate** on women's cricket photos (`56.7%` vs `66.7%`) and nearly **double the no-face drop rate** (`15.8%` vs `8.3%`), highlighting why future dataset expansion should evaluate modern DNN/landmark detectors and retain manual crop review.

## 4. Class Balance

- **Men's:** 242 folders have `25` raw images, 2 have `24` (`Aavishkar Salvi`, `Abey Kuruvilla`), 1 has `9` (`Ravi Shastri` → flagged `insufficient_data`).
- **Women's:** all 79 folders have `20` raw images (`20%` fewer raw images per player than men's, plus lower single-face yield).
