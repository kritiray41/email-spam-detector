# AI Email Spam & Phishing Detector

[![CI](https://github.com/kritiray41/email-spam-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/kritiray41/email-spam-detector/actions/workflows/ci.yml)

An offline-capable, context-aware machine learning application designed to detect modern spear-phishing and Business Email Compromise (BEC). This project has been upgraded from a basic TF-IDF/SVM baseline to a sophisticated hybrid neural network pipeline.

## Model Architecture

This application utilizes a **Hybrid ML Pipeline** to balance deep semantic understanding with extreme tabular efficiency:
- **Feature Extraction:** A frozen `distilbert-base-uncased` transformer processes the raw email text and outputs a 768-dimensional semantic embedding array.
- **Classification:** An XGBoost (Gradient Boosting) classifier evaluates the dense numerical representations to draw hard, non-linear decision boundaries, preventing majority features ("corporate speak") from washing out high-signal minority features (urgency, masked links).
- **Preprocessing:** Custom URL defanging (e.g., converting `[.]` to `.`) and masking (tokenizing as `<URL>`) is applied prior to inference to prevent feature collapse.

## Repository Structure

- `main.py`: FastAPI backend serving the spam detection API.
- `app.py`: The main Streamlit web application.
- `src/predict.py`: Handles model loading, embedding extraction, and inference.
- `src/preprocess.py`: Contains regex logic for URL masking and text defanging.
- `models/`: Directory for trained model artifacts (`spam_model.pkl`, `logistic_model.pkl`, etc.).
- `tests/test_api.py`: Automated pytest suite for the API.
- `.github/workflows/ci.yml`: GitHub Actions CI pipeline running `pytest` on every push and pull request.
- `requirements.txt`: Project dependencies.

*(Note: Heavy model training and dataset blending are handled externally via Google Colab to leverage GPU acceleration.)*

## Setup & Installation

**1. Clone the repository**
```bash
git clone [https://github.com/kritiray41/email-spam-detector.git](https://github.com/kritiray41/email-spam-detector.git)
cd email-spam-detector
```

**2. Create and activate a virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Download Offline Model Artifacts (for the hybrid DistilBERT + XGBoost pipeline)**
Because the `distilbert-base-uncased` safetensors exceed GitHub's standard file limits, those weights are not included in this repository.

- Extract your trained model zip file.
- Place the contents (`config.json`, `model.safetensors`, `tokenizer.json`, `xgboost_spam.json`, etc.) directly into `models/offline_hybrid_model/`.

**5. Run the Application**
```bash
streamlit run app.py
```

**6. Run Tests**
```bash
DATABASE_URL="sqlite:///:memory:" python -m pytest -v
```

## 👤 Author
**Kriti Ray**
