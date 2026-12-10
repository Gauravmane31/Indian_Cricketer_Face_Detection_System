import io

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.config import CLASS_NAMES, THRESHOLD_PATH, PLAYER_NAMES
from src.predict import get_model_status, predict_image

st.set_page_config(
    page_title="Indian Cricket Player Face Identification System",
    page_icon="🏏",
    layout="centered",
)
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #f3f8f6 0%, #ffffff 40%); }
    .block-container { max-width: 900px; padding-top: 2rem; }
    [data-testid="stMetric"] {
      background: #f2f7f5; border: 1px solid #dce8e2; padding: 1rem;
      border-radius: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Indian Cricket Player Face Identification System")
st.markdown(
    "An AI-powered computer vision application for identifying selected Indian "
    "cricket players from facial images."
)
selected_backend, selected_model_path = get_model_status()
st.caption("Supported players: " + " · ".join(PLAYER_NAMES[name] for name in CLASS_NAMES))

model_available = selected_model_path.is_file()
if model_available:
    st.success(f"Model ready: {selected_backend.replace('_', ' ').title()}")
    if not THRESHOLD_PATH.is_file():
        st.warning("Rejection threshold is unavailable. Run evaluation before predicting.")
else:
    st.warning(
        "No trained model is available. Prepare the dataset and train a model before predicting."
    )

st.subheader("Upload a face image")
uploaded = st.file_uploader(
    "Drag and drop or browse for a JPG, JPEG, or PNG image",
    type=["jpg", "jpeg", "png"],
    help="For this demo, upload one image containing one clearly visible face.",
)
if uploaded:
    image_bytes = uploaded.getvalue()
    try:
        with Image.open(io.BytesIO(image_bytes)) as preview:
            preview.load()
            st.image(preview, caption="Uploaded image", use_container_width=True)
    except (OSError, UnidentifiedImageError):
        st.error("The uploaded file is not a valid readable image.")
    else:
        if st.button("Identify player", type="primary", disabled=not model_available):
            with st.spinner("Detecting and classifying face..."):
                result = predict_image(image_bytes)
            if result["face_crop"] is not None:
                st.image(
                    result["face_crop"],
                    caption="Detected face crop",
                    width=224,
                )
            if result["error"]:
                st.error(result["error"])
            else:
                st.subheader(result["predicted_player"])
                if result["rejected"]:
                    st.warning(
                        "Unknown Player: the top-class score is below the "
                        "validation-derived rejection threshold."
                    )
                elif result["prediction_warning"]:
                    st.warning(result["prediction_warning"])
                else:
                    st.success("The model returned a class match; this is not proof of identity.")

                left, right = st.columns(2)
                left.metric("Top-class model score", f"{result['confidence']:.1%}")
                right.metric(
                    "Unknown rejection",
                    "Rejected" if result["rejected"] else "Accepted",
                )
                st.caption(result["score_semantics"])

                st.markdown("**Scores for all five classes**")
                st.bar_chart(
                    pd.Series(result["class_scores"], name="Model score"),
                    y_label="Model score (not independently calibrated)",
                )
                quality = result["face_quality"]
                if quality:
                    with st.expander("Image and face quality"):
                        st.write(
                            {
                                "Detected face size": (
                                    f"{quality['face_width']} × {quality['face_height']} px"
                                ),
                                "Face area fraction": quality["face_area_fraction"],
                                "Blur score (Laplacian variance)": quality[
                                    "blur_laplacian_variance"
                                ],
                                "Brightness mean (0–255)": quality["brightness_mean"],
                                "Contrast standard deviation": quality[
                                    "contrast_stddev"
                                ],
                            }
                        )
                        if quality["warnings"]:
                            for warning in quality["warnings"]:
                                st.warning(warning)
                        else:
                            st.success("No heuristic image-quality warning was triggered.")
                timing = result["timings_ms"]
                with st.expander("Prediction timing"):
                    st.write(
                        {
                            name.replace("_", " ").title(): (
                                None if value is None else round(value, 2)
                            )
                            for name, value in timing.items()
                        }
                    )

with st.expander("How it works, model information, and limitations"):
    st.markdown(
        f"""
        **Selected model:** `{selected_backend}`  
        **Supported identities:** {len(CLASS_NAMES)}  
        **Face detector:** OpenCV Haar Cascade frontal-face detector  
        **Model status:** {"Available" if model_available else "Missing"}  
        **Preprocessing:** one detected face is cropped and resized to 224 × 224 RGB.

        The application rejects images with no detected face and refuses to choose
        arbitrarily when it detects multiple faces. It reports face-quality heuristics
        and rejects a class result below the validation-derived threshold.

        The Kaggle source contains only 25 files per target class, and very few survive
        preprocessing. The held-out known-player test contains only 13 images, and
        unknown rejection was tested on other cricketers from the same dataset. These
        limits make both recognition and rejection results highly uncertain. Scores
        are not independently calibrated probabilities, and unknown-person rejection
        is not guaranteed. Predictions can be wrong and should not be used for
        consequential decisions or surveillance.
        """
    )
