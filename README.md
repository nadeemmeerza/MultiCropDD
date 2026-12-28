# AI-Powered Multi-Crop Disease Detection and Classification Using Deep Learning (MultiCropDD)

A B.Tech Final-Year Major Project built with **Python, TensorFlow/Keras, MobileNetV2, Streamlit, and SQLite**.

## Overview
MultiCropDD allows users to register, log in, upload crop leaf images, and receive AI-powered disease classification across **38 PlantVillage crop-disease classes**, complete with confidence scores, symptoms, preventive practices, prediction history, and **English / Hindi** language support.

## Model Performance (Held-Out Test Set: 8,146 Images)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (from scratch) | 88.77% | 84.79% | 89.45% | 86.09% | 88.88% |
| **MobileNetV2 (Transfer Learning + Fine-Tuning)** | **96.91%** | **96.56%** | **96.21%** | **96.28%** | **96.91%** |

**Selected Deployment Model:** `models/mobilenetv2_best.keras`

## Features
- Secure user registration and login (PBKDF2-HMAC-SHA256 salted password hashing + parameterised SQLite queries)
- Image validation (format, size, resolution, corruption checks)
- Top-3 disease predictions with confidence scores & low-confidence warning
- Bilingual UI (**English** & **Hindi**)
- Reliable disease descriptions, symptoms, preventive practices, and agricultural disclaimers
- User dashboard, prediction history, and downloadable `.txt` reports

## Local Setup (Windows)
```powershell
git clone <your-repo-url>
cd MultiCropDD
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests
```powershell
python -m unittest tests/test_suite.py -v
```

## Disclaimer
AI predictions are for educational and decision-support purposes only and are **not** a substitute for professional agricultural diagnosis.
