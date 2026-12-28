# CropAI: Crop Disease Detection with MLOps

Upload a photo of a leaf and get the plant, the disease, a confidence score and a suggested treatment. A FastAPI backend serves the model, with MongoDB, MLflow, Docker, Kubernetes and GitHub Actions around it.

Team project, Department of Information Science & Engineering, Atria Institute of Technology, Bengaluru.

![CropAI login page](.github/assets/login.png)

## Results

Two models were built. Both score very well on lab photos, so both were also tested on 236 real-world web photos covering 27 classes.

| Model | Classes | Lab test accuracy | Real-world top-1 | Real-world top-3 |
|---|---|---|---|---|
| v0: EfficientNetB0 (TensorFlow) | 38 | 97.76% | 9.7% | not measured |
| v1: ConvNeXt-Tiny (PyTorch) | 71 | 99.1% | 60.6% | 93.2% |

**What we learned:** lab photos show one leaf on a plain background. A model can score 97.76% there and still fail on ordinary photos. This gap is called domain shift, and closing it was the main goal of v1.

This repository includes the v0 weights, so a fresh clone runs v0. The v1 code is here, but its weights are not.

![v0 training curves](models/training_graphs.png)

## How it works

1. **Preprocess:** images are resized to 224 x 224 and split 80/10/10 into train, validation and test sets.
2. **Train:** transfer learning, tracked with MLflow. v0 first trains new top layers, then fine-tunes the later EfficientNetB0 layers.
3. **Predict:** FastAPI returns the plant, disease, confidence and a treatment suggestion.
4. **Check:** v1 also rejects photos that do not look like a leaf, marks uncertain results, and shows similar training images found with DINOv2 and FAISS.
5. **Store:** accounts and prediction history are kept in MongoDB.

## How AI is used

| Part | AI used | What it does | Code |
|---|---|---|---|
| Disease detection | EfficientNetB0 (v0), ConvNeXt-Tiny (v1) | Names the crop and disease from a leaf photo | [`src/train.py`](src/train.py), [`api/v1_model.py`](api/v1_model.py) |
| Similar cases (v1) | DINOv2 embeddings with FAISS search | Finds matching training photos and rejects photos that are not leaves | [`retrieval/search.py`](retrieval/search.py) |
| CropAI Assist chatbot | Google Gemini API (an LLM) | Answers farming questions in English and 7 Indian languages | [`api/main.py`](api/main.py), [`frontend/dashboard.html`](frontend/dashboard.html) |

How a chat message travels:

1. The dashboard adds a system prompt (role, reply language, measured model accuracy) and the last 10 messages, so follow-up questions work.
2. It sends them to `POST /api/chat`. The Gemini key stays on the server and never reaches the browser.
3. The server calls `gemini-2.5-flash-lite`. If that is unavailable for the key, rate-limited, down or too slow, it tries `gemini-flash-latest`.

In the app, Gemini replies are a Pro feature. Free accounts get keyword-based answers. The chatbot does not see the uploaded photo or the diagnosis.

## Tech stack

| Area | Tools |
|---|---|
| Models | TensorFlow (v0), PyTorch (v1), DINOv2, FAISS |
| Backend | Python, FastAPI, MongoDB Atlas, Gemini API for the chatbot |
| Frontend | HTML, CSS, JavaScript, 8 Indian languages |
| MLOps | MLflow, Docker, Kubernetes, GitHub Actions |

## Run it locally

You need Python 3.10. The repository contains the image dataset, so use a shallow clone.

```bash
git clone --depth 1 https://github.com/shreenidhibetageri-bot/crop-disease-mlops.git
cd crop-disease-mlops
python -m venv venv
venv\Scripts\activate            # Windows. On macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your own values. Never commit `.env`.

| Setting | Needed for |
|---|---|
| `MONGODB_URI` | sign up, log in, saved history, outbreak data |
| `GEMINI_API_KEY` | the AI chatbot |
| `GOOGLE_CLIENT_ID` | Google sign-in (optional) |

Without a `.env` file the server still starts and disease detection works.

Start the API, then the web pages in a second terminal with the virtual environment active:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open http://127.0.0.1:5500/login.html. The API docs are at http://127.0.0.1:8000/docs.

To run the tests:

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

## Project structure

```
api/          FastAPI backend, database, security, v1 model
src/          preprocessing, training, evaluation, dosage
retrieval/    similar-image search
frontend/     web pages
mlflow/       experiment tracking
k8s/          Kubernetes manifests
docker/       Dockerfile used by CI
models/       v0 weights, class names, metrics and charts
notebooks/    exploratory data analysis
data/         PlantVillage images, resized and split
```

## Dataset

[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset): 54,305 images, 38 classes, 14 crops. Used for v0.

## Disclaimer

Dosage suggestions are for demonstration. Check with an agricultural expert before treating a crop.
