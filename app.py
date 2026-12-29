"""
Main Streamlit Web Application for MultiCropDD (Phase 10).

Provides a responsive, bilingual (English & Hindi) 8-page web app:
1. Home
2. Register
3. Login
4. Dashboard
5. Disease Detection
6. Prediction History
7. About Project
8. Help
"""

import os
import uuid
from datetime import datetime
import pandas as pd
import streamlit as st
from PIL import Image

from src.database import authenticate_user, get_user_predictions, init_db, register_user, save_prediction
from src.disease_info import get_disease_info
from src.predict import DiseasePredictor
from src.translations import get_text

# Configure page settings (must be the first Streamlit call)
st.set_page_config(
    page_title="MultiCropDD | AI Crop Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure SQLite database and uploads directory exist at startup
init_db()
os.makedirs("uploads", exist_ok=True)


@st.cache_resource
def load_predictor():
    """Load and cache the DiseasePredictor so the model is loaded only once."""
    return DiseasePredictor()


def init_session_state():
    """Initialise session state variables for authentication and language."""
    if "user" not in st.session_state:
        st.session_state.user = None
    if "lang" not in st.session_state:
        st.session_state.lang = "en"


def t(key):
    """Shortcut helper to translate a key using the active session language."""
    return get_text(st.session_state.lang, key)


def render_home():
    """Page 1: Home."""
    st.title(f"🌿 {t('home_welcome')}")
    st.markdown(f"**{t('app_subtitle')}**")
    st.write(t("home_desc"))

    if st.session_state.user is None:
        st.info(t("home_cta"))

    st.subheader(t("home_features_title"))
    col1, col2 = st.columns(2)
    with col1:
        st.success(f"✅ {t('home_feat_1')}")
        st.success(f"✅ {t('home_feat_2')}")
    with col2:
        st.success(f"✅ {t('home_feat_3')}")
        st.success(f"✅ {t('home_feat_4')}")

    st.warning(t("detect_disclaimer"))


def render_register():
    """Page 2: Register."""
    st.title(f"📝 {t('reg_title')}")
    with st.form("register_form", clear_on_submit=False):
        username = st.text_input(t("reg_username"))
        email = st.text_input(t("reg_email"))
        password = st.text_input(t("reg_password"), type="password")
        confirm = st.text_input(t("reg_confirm"), type="password")
        submitted = st.form_submit_button(t("reg_btn"), use_container_width=True)

        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                ok, msg = register_user(username, email, password)
                if ok:
                    st.success(t("reg_success"))
                else:
                    st.error(msg)


def render_login():
    """Page 3: Login."""
    st.title(f"🔐 {t('login_title')}")
    if st.session_state.user is not None:
        st.success(f"{t('logged_in_as')}: **{st.session_state.user['username']}**")
        return

    with st.form("login_form"):
        identifier = st.text_input(t("login_username"))
        password = st.text_input(t("login_password"), type="password")
        submitted = st.form_submit_button(t("login_btn"), use_container_width=True)

        if submitted:
            ok, user_data, msg = authenticate_user(identifier, password)
            if ok:
                st.session_state.user = user_data
                st.success(t("login_success"))
                st.rerun()
            else:
                st.error(msg)


def render_dashboard():
    """Page 4: Dashboard."""
    st.title(f"📊 {t('dash_title')}")
    if st.session_state.user is None:
        st.warning(t("auth_required"))
        return

    history = get_user_predictions(st.session_state.user["user_id"], limit=50)
    total_scans = len(history)
    healthy_count = sum(1 for row in history if "healthy" in row["predicted_disease"].lower())
    diseased_count = total_scans - healthy_count

    col1, col2, col3 = st.columns(3)
    col1.metric(t("dash_total"), total_scans)
    col2.metric(t("dash_healthy"), healthy_count)
    col3.metric(t("dash_diseased"), diseased_count)

    st.subheader(t("dash_recent"))
    if not history:
        st.info(t("dash_no_data"))
    else:
        df = pd.DataFrame(history[:10])
        df["confidence_score"] = df["confidence_score"].map(lambda x: f"{x:.2f}%")
        st.dataframe(
            df[["prediction_timestamp", "crop_name", "predicted_disease", "confidence_score"]],
            use_container_width=True,
            hide_index=True,
        )


def render_disease_detection():
    """Page 5: Disease Detection."""
    st.title(f"🔬 {t('detect_title')}")
    if st.session_state.user is None:
        st.warning(t("auth_required"))
        return

    uploaded_file = st.file_uploader(
        t("detect_upload"),
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_file is None:
        st.info(t("detect_disclaimer"))
        return

    col_left, col_right = st.columns([1, 1.3])

    with col_left:
        st.subheader(t("detect_preview"))
        try:
            preview_img = Image.open(uploaded_file)
            st.image(preview_img, use_container_width=True)
            uploaded_file.seek(0)
        except Exception:
            st.error("Unable to preview this file. Please upload a valid image.")
            return

    with col_right:
        if st.button(f"🔍 {t('detect_btn')}", type="primary", use_container_width=True):
            try:
                predictor = load_predictor()
                with st.spinner("Analysing leaf image..."):
                    result = predictor.predict(uploaded_file, filename=uploaded_file.name)

                # Save uploaded image safely using a UUID filename (prevents path-traversal issues)
                _, ext = os.path.splitext(os.path.basename(uploaded_file.name))
                safe_ext = ext.lower() if ext.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"} else ".jpg"
                safe_name = f"{st.session_state.user['user_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{safe_ext}"
                saved_img_path = os.path.join("uploads", safe_name)
                uploaded_file.seek(0)
                with open(saved_img_path, "wb") as f:
                    f.write(uploaded_file.read())

                # Save prediction to SQLite database
                save_prediction(
                    user_id=st.session_state.user["user_id"],
                    image_ref=saved_img_path,
                    crop_name=result["crop"],
                    predicted_disease=result["condition"],
                    confidence_score=result["confidence"],
                )

                st.subheader(t("detect_result"))
                status_text = t("detect_healthy") if result["is_healthy"] else t("detect_diseased")
                if result["is_healthy"]:
                    st.success(f"**{t('detect_status')}:** {status_text}")
                else:
                    st.error(f"**{t('detect_status')}:** {status_text}")

                m1, m2 = st.columns(2)
                m1.metric(t("detect_crop"), result["crop"])
                m2.metric(t("detect_confidence"), f"{result['confidence']:.2f}%")
                st.write(f"**{t('detect_condition')}:** {result['condition']}")
                st.progress(min(int(result["confidence"]), 100))

                if result["low_confidence_warning"]:
                    st.warning(t("detect_low_conf"))

                # Top-3 predictions
                with st.expander(t("detect_top3")):
                    for idx, item in enumerate(result["top_predictions"], start=1):
                        st.write(f"{idx}. **{item['crop']} — {item['condition']}** ({item['confidence']:.2f}%)")

                # Bilingual disease information
                info = get_disease_info(result["class_name"], lang=st.session_state.lang)
                st.divider()
                st.markdown(f"**{t('info_desc')}:** {info['description']}")
                st.markdown(f"**{t('info_symptoms')}:** {info['symptoms']}")
                st.markdown(f"**{t('info_precautions')}:** {info['precautions']}")
                st.info(f"**{t('info_expert')}:** {info['expert']}")
                st.caption(t("detect_disclaimer"))

                # Allow user to download a text summary to their own device
                report_text = (
                    f"MultiCropDD - Prediction Report\n"
                    f"Model: {result['model_name']}\n"
                    f"Crop: {result['crop']}\n"
                    f"Condition: {result['condition']}\n"
                    f"Status: {status_text}\n"
                    f"Confidence: {result['confidence']:.2f}%\n"
                    f"Description: {info['description']}\n"
                    f"Symptoms: {info['symptoms']}\n"
                    f"Precautions: {info['precautions']}\n"
                    f"Expert Advice: {info['expert']}\n"
                )
                st.download_button(
                    label="📥 Download Report (.txt)",
                    data=report_text,
                    file_name=f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                )

            except ValueError as val_err:
                st.error(f"Invalid Image: {val_err}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")


def render_history():
    """Page 6: Prediction History."""
    st.title(f"📜 {t('history_title')}")
    if st.session_state.user is None:
        st.warning(t("auth_required"))
        return

    rows = get_user_predictions(st.session_state.user["user_id"], limit=100)
    if not rows:
        st.info(t("history_empty"))
        return

    df = pd.DataFrame(rows)
    df["confidence_score"] = df["confidence_score"].map(lambda x: f"{x:.2f}%")
    st.dataframe(
        df[["prediction_id", "prediction_timestamp", "crop_name", "predicted_disease", "confidence_score", "image_ref"]],
        use_container_width=True,
        hide_index=True,
    )


def render_about():
    """Page 7: About Project."""
    st.title(f"ℹ️ {t('about_title')}")
    st.markdown(
        """
        ### AI-Powered Multi-Crop Disease Detection and Classification Using Deep Learning
        - **Dataset:** PlantVillage (38 crop & disease classes)
        - **Models Compared on 8,146 Held-Out Test Images:**
          - **Custom CNN (from scratch):** 88.77% Accuracy, 86.09% Macro F1-Score
          - **MobileNetV2 (Transfer Learning + Fine-Tuning):** 96.91% Accuracy, 96.28% Macro F1-Score
        - **Technology Stack:** Python, TensorFlow/Keras, OpenCV, Pillow, Scikit-learn, Streamlit, SQLite
        """
    )


def render_help():
    """Page 8: Help."""
    st.title(f"❓ {t('help_title')}")
    st.markdown(
        """
        1. **Register / Login:** Create an account and log in from the sidebar.
        2. **Go to Disease Detection:** Upload a clear photo of a **single crop leaf** (`.jpg`, `.png`, `.webp`).
        3. **Best Photo Tips:** Use good natural lighting, keep the leaf in focus, and avoid cluttered backgrounds.
        4. **Review Results:** Check the predicted crop, condition, confidence score, and preventive practices.
        5. **Switch Language:** Use the sidebar selector anytime to switch between **English** and **हिंदी (Hindi)**.
        """
    )
    st.warning(t("detect_disclaimer"))


def main():
    """Main application entry point and sidebar router."""
    init_session_state()

    with st.sidebar:
        st.header("🌿 MultiCrop Doctor")

        # Bilingual toggle
        lang_choice = st.selectbox(
            t("language_label"),
            options=["en", "hi"],
            format_func=lambda code: "English" if code == "en" else "हिंदी (Hindi)",
            index=0 if st.session_state.lang == "en" else 1,
        )
        if lang_choice != st.session_state.lang:
            st.session_state.lang = lang_choice
            st.rerun()

        if st.session_state.user is not None:
            st.success(f"👤 {t('logged_in_as')}: **{st.session_state.user['username']}**")
            if st.button(t("logout_btn"), use_container_width=True):
                st.session_state.user = None
                st.rerun()

        st.divider()
        pages = {
            "home": t("nav_home"),
            "register": t("nav_register"),
            "login": t("nav_login"),
            "dashboard": t("nav_dashboard"),
            "detect": t("nav_detect"),
            "history": t("nav_history"),
            "about": t("nav_about"),
            "help": t("nav_help"),
        }
        selected_key = st.radio(
            t("nav_title"),
            options=list(pages.keys()),
            format_func=lambda k: pages[k],
        )

    if selected_key == "home":
        render_home()
    elif selected_key == "register":
        render_register()
    elif selected_key == "login":
        render_login()
    elif selected_key == "dashboard":
        render_dashboard()
    elif selected_key == "detect":
        render_disease_detection()
    elif selected_key == "history":
        render_history()
    elif selected_key == "about":
        render_about()
    elif selected_key == "help":
        render_help()


if __name__ == "__main__":
    main()
