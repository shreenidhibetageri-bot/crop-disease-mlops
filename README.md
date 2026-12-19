# Crop Disease Detection - MLOps on Kubernetes

## Project Title
A Kubernetes-Based MLOps Framework for Scalable Deep 
Learning-Driven Crop Disease Detection in Smart Agriculture

## Domain
Artificial Intelligence | Smart Agriculture | MLOps | Cloud Computing

## College
Atria Institute of Technology, Bengaluru
Department of Information Science & Engineering - 6ISE

## Objectives
1. Detect crop diseases from leaf images using Deep Learning
2. Build automated MLOps pipeline for training and deployment
3. Containerize the system using Docker
4. Scale using Kubernetes cluster
5. Expose REST API for real-time prediction
6. Monitor performance using Prometheus and Grafana

## Tech Stack
- Python, TensorFlow, EfficientNet
- MLflow, Docker, Kubernetes
- FastAPI, Prometheus, Grafana
- GitHub Actions (CI/CD)

## Dataset
PlantVillage Dataset - 54,000+ images, 38 disease classes

## Run it locally

You need **Python 3.10** and Git.

```bash
git clone https://github.com/shreenidhibetageri-bot/crop-disease-mlops.git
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

Start the API, then the web pages in a second terminal (with the virtual environment active):

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open http://127.0.0.1:5500/login.html. The model (`models/crop_disease_model.h5`) is part of the repository.

To run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```
