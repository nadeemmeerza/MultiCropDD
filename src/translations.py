"""
Bilingual UI Translations (English & Hindi) for MultiCropDD.
"""

TRANSLATIONS = {
    "en": {
        "app_title": "MultiCropDD - AI Crop Disease Detection",
        "app_subtitle": "AI-Powered Multi-Crop Leaf Disease Detection & Classification",
        "language_label": "Language / भाषा",
        "nav_title": "Navigation",
        "logged_in_as": "Logged in as",
        "logout_btn": "Logout",
        "nav_home": "Home",
        "nav_register": "Register",
        "nav_login": "Login",
        "nav_dashboard": "Dashboard",
        "nav_detect": "Disease Detection",
        "nav_history": "Prediction History",
        "nav_about": "About Project",
        "nav_help": "Help",
        "home_welcome": "Welcome to MultiCropDD",
        "home_desc": (
            "An AI-powered web application that analyses crop leaf images using Deep Learning "
            "(MobileNetV2) to identify healthy and diseased leaves across 38 crop-disease classes."
        ),
        "home_cta": "Please Register or Login from the sidebar to start detecting leaf diseases and saving your history.",
        "home_features_title": "Key Capabilities",
        "home_feat_1": "38 Supported Crop & Disease Classes (PlantVillage)",
        "home_feat_2": "MobileNetV2 Transfer Learning (96.91% Test Accuracy)",
        "home_feat_3": "Confidence Scores, Symptoms & Preventive Practices",
        "home_feat_4": "Bilingual Interface (English & Hindi) + Saved History",
        "reg_title": "Create a New Account",
        "reg_username": "Username",
        "reg_email": "Email Address",
        "reg_password": "Password (min 6 characters)",
        "reg_confirm": "Confirm Password",
        "reg_btn": "Register",
        "reg_success": "Registration successful! You can now log in.",
        "login_title": "Login to Your Account",
        "login_username": "Username or Email",
        "login_password": "Password",
        "login_btn": "Login",
        "login_success": "Login successful!",
        "auth_required": "Please log in first to access this page.",
        "dash_title": "User Dashboard",
        "dash_total": "Total Scans",
        "dash_healthy": "Healthy Leaves",
        "dash_diseased": "Diseased Leaves",
        "dash_recent": "Recent Predictions",
        "dash_no_data": "No predictions yet. Go to 'Disease Detection' to scan your first leaf image!",
        "detect_title": "Crop Leaf Disease Detection",
        "detect_upload": "Upload a crop leaf image (JPG, JPEG, PNG, BMP, WEBP)",
        "detect_preview": "Uploaded Leaf Preview",
        "detect_btn": "Analyse Leaf",
        "detect_result": "Prediction Result",
        "detect_crop": "Detected Crop",
        "detect_condition": "Condition",
        "detect_status": "Health Status",
        "detect_healthy": "Healthy",
        "detect_diseased": "Diseased",
        "detect_confidence": "Confidence Score",
        "detect_top3": "Top-3 Model Predictions",
        "detect_low_conf": (
            "Low confidence (< 60%). The image may be blurry, taken in poor lighting, "
            "or belong to a crop outside the 38 supported classes."
        ),
        "detect_disclaimer": (
            "Disclaimer: AI predictions are for educational and decision-support purposes only "
            "and are NOT a substitute for professional agricultural diagnosis."
        ),
        "info_desc": "Description",
        "info_symptoms": "Common Symptoms",
        "info_precautions": "Preventive Practices",
        "info_expert": "When to Consult an Agricultural Expert",
        "history_title": "Prediction History",
        "history_empty": "You have no saved predictions yet.",
        "about_title": "About This Project",
        "help_title": "Help & User Guide",
    },
    "hi": {
        "app_title": "MultiCropDD - एआई फसल रोग पहचान प्रणाली",
        "app_subtitle": "डीप लर्निंग आधारित बहु-फसल पत्ती रोग पहचान और वर्गीकरण",
        "language_label": "भाषा / Language",
        "nav_title": "मेनू (Navigation)",
        "logged_in_as": "लॉग इन उपयोगकर्ता",
        "logout_btn": "लॉग आउट",
        "nav_home": "होम (Home)",
        "nav_register": "पंजीकरण (Register)",
        "nav_login": "लॉगिन (Login)",
        "nav_dashboard": "डैशबोर्ड (Dashboard)",
        "nav_detect": "रोग पहचान (Detection)",
        "nav_history": "पिछले परिणाम (History)",
        "nav_about": "परियोजना के बारे में (About)",
        "nav_help": "सहायता (Help)",
        "home_welcome": "MultiCropDD में आपका स्वागत है",
        "home_desc": (
            "यह एक एआई-आधारित वेब एप्लिकेशन है जो डीप लर्निंग (MobileNetV2) का उपयोग करके "
            "फसल की पत्तियों की तस्वीरों से 38 श्रेणियों में स्वस्थ और रोगग्रस्त पत्तियों की पहचान करता है।"
        ),
        "home_cta": "रोग पहचान शुरू करने और अपना इतिहास सहेजने के लिए कृपया साइडबार से पंजीकरण या लॉगिन करें।",
        "home_features_title": "मुख्य विशेषताएँ",
        "home_feat_1": "38 फसल एवं रोग श्रेणियाँ (PlantVillage डेटासेट)",
        "home_feat_2": "MobileNetV2 ट्रांसफर लर्निंग (96.91% टेस्ट सटीकता)",
        "home_feat_3": "विश्वास स्कोर, लक्षण और रोकथाम के सामान्य उपाय",
        "home_feat_4": "द्विभाषी इंटरफ़ेस (अंग्रेजी और हिंदी) + सहेजा गया इतिहास",
        "reg_title": "नया खाता बनाएँ",
        "reg_username": "उपयोगकर्ता नाम (Username)",
        "reg_email": "ईमेल पता (Email)",
        "reg_password": "पासवर्ड (कम से कम 6 अक्षर)",
        "reg_confirm": "पासवर्ड की पुष्टि करें",
        "reg_btn": "पंजीकरण करें",
        "reg_success": "पंजीकरण सफल रहा! अब आप लॉगिन कर सकते हैं।",
        "login_title": "अपने खाते में लॉगिन करें",
        "login_username": "उपयोगकर्ता नाम या ईमेल",
        "login_password": "पासवर्ड",
        "login_btn": "लॉगिन करें",
        "login_success": "लॉगिन सफल रहा!",
        "auth_required": "इस पृष्ठ को देखने के लिए कृपया पहले लॉगिन करें।",
        "dash_title": "उपयोगकर्ता डैशबोर्ड",
        "dash_total": "कुल जाँच",
        "dash_healthy": "स्वस्थ पत्तियाँ",
        "dash_diseased": "रोगग्रस्त पत्तियाँ",
        "dash_recent": "हाल की जाँचें",
        "dash_no_data": "अभी तक कोई जाँच नहीं हुई है। अपनी पहली पत्ती स्कैन करने के लिए 'रोग पहचान' पर जाएँ!",
        "detect_title": "फसल पत्ती रोग पहचान",
        "detect_upload": "फसल की पत्ती की तस्वीर अपलोड करें (JPG, JPEG, PNG, BMP, WEBP)",
        "detect_preview": "अपलोड की गई पत्ती का पूर्वावलोकन",
        "detect_btn": "पत्ती की जाँच करें",
        "detect_result": "पहचान परिणाम",
        "detect_crop": "पहचानी गई फसल",
        "detect_condition": "स्थिति / रोग",
        "detect_status": "स्वास्थ्य स्थिति",
        "detect_healthy": "स्वस्थ (Healthy)",
        "detect_diseased": "रोगग्रस्त (Diseased)",
        "detect_confidence": "विश्वास स्कोर (Confidence)",
        "detect_top3": "शीर्ष 3 मॉडल अनुमान",
        "detect_low_conf": (
            "कम विश्वास स्कोर (< 60%)। तस्वीर धुंधली हो सकती है, रोशनी कम हो सकती है, "
            "या यह फसल समर्थित 38 श्रेणियों से बाहर हो सकती है।"
        ),
        "detect_disclaimer": (
            "अस्वीकरण: एआई अनुमान केवल शैक्षणिक और प्रारंभिक सहायता के लिए हैं। "
            "यह किसी कृषि विशेषज्ञ की सलाह का विकल्प नहीं है।"
        ),
        "info_desc": "विवरण",
        "info_symptoms": "सामान्य लक्षण",
        "info_precautions": "रोकथाम के सामान्य उपाय",
        "info_expert": "कृषि विशेषज्ञ से कब सलाह लें",
        "history_title": "पिछली जाँचों का इतिहास",
        "history_empty": "आपके खाते में अभी तक कोई सहेजी गई जाँच नहीं है।",
        "about_title": "परियोजना के बारे में",
        "help_title": "सहायता एवं उपयोगकर्ता मार्गदर्शिका",
    },
}


def get_text(lang, key):
    """Fetch translated string for the active language ('en' or 'hi')."""
    return TRANSLATIONS.get(lang, TRANSLATIONS["en"]).get(key, key)
