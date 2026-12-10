# Project Resume Notes

## Resume bullets

- Built a CPU-friendly, five-class cricket-player face-classification demo using pretrained FaceNet embeddings and a class-balanced linear SVM, with MobileNetV2 as a validation-selected baseline.
- Implemented image validation, Haar Cascade face detection, face-crop preprocessing, identity-disjoint unknown calibration/test splits, and near-duplicate leakage checks.
- Developed a Streamlit upload-and-predict interface with explicit no-face/multiple-face handling, validation-threshold rejection, per-class scores, image-quality warnings, and inference timing.

## 30-second explanation

I built an educational computer-vision project that compares MobileNetV2 transfer learning with pretrained FaceNet embeddings plus a linear SVM for five Indian cricketer classes. It validates images, detects a single face, prevents near-duplicate and unknown-identity leakage across splits, and exposes the selected model through Streamlit. The dataset is small, so I present its perfect 13-image test result as exploratory rather than generalizable.

## 60-second explanation

The project starts with a Kaggle dataset whose uploader declares CC0; I document that this is not independent proof of rights to every photograph. I preserve the original download, validate and crop organized images with OpenCV Haar Cascade, and keep near-duplicates together when splitting. I compare an ImageNet-pretrained MobileNetV2 classifier with FaceNet embeddings and a class-balanced linear SVM, selecting by validation macro-F1 rather than test performance. Unknown rejection is calibrated on five non-target cricketer identities and tested on five different identities. The final known test set has only 13 images and unknowns come from the same cricket dataset, so the results do not prove general performance or arbitrary-person rejection. The Streamlit UI reports class scores, quality warnings, and rejection behavior without claiming certainty.

## Technologies

Python 3.12, TensorFlow/Keras, OpenCV, keras-facenet, scikit-learn, NumPy, pandas, Pillow, Streamlit, pytest, KaggleHub.

## Likely interviewer questions

1. **Why use FaceNet embeddings with an SVM?**  
   It is a lightweight CPU-friendly transfer approach for a very small labeled set. On the available validation split it outperformed the MobileNetV2 baseline by macro-F1, but that tiny validation set makes the choice exploratory.

2. **How did you avoid train/test leakage?**  
   Known near-duplicate crops are grouped across classes before splitting. Unknown identities are partitioned wholly between calibration and test; the current report shows no detected cross-partition near-duplicate groups.

3. **How does unknown rejection work?**  
   The system compares the highest five-class score with a threshold chosen from known validation and separate unknown calibration examples. The threshold is not universal; unknown tests use other cricketers from the same source.

4. **What does the 100% FaceNet-SVM test score mean?**  
   It means 13 of 13 held-out known images were classified correctly in this run. With only 2–3 images per player, it is highly uncertain and is not evidence of production-level accuracy.

5. **What would you improve next?**  
   Obtain a larger dataset with clearly documented image rights, complete the human label audit, group splits by match or photographic session, and evaluate on a larger independent set including non-cricketers.

## Limitations to disclose

- The known test set has only 13 images total (2–3 per class); reported metrics are unstable.
- Dataset labels and image rights have not been independently verified; human review is pending.
- The Kaggle license is the uploader's CC0 declaration, not independent proof of rights in third-party photographs.
- Unknown evaluation covers ten other cricketer identities only, not arbitrary people.
- Confidence scores are not independently calibrated, and unknown rejection is not guaranteed.
- Haar Cascade can miss faces, produce poor boxes, and does not align faces.
- The project is an educational demo, not a production or surveillance system.
