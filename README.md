# Churn Prediction

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.116-009688)
![Next.js](https://img.shields.io/badge/Next.js-14-black)

End-to-end churn prediction project:
- model training on public Telco data
- FastAPI inference service
- Next.js single-page UI
- model bundle packaging and Hugging Face publish/download

## Architecture

```text
Telco Dataset -> train.py -> artifacts/
                           |- churn_model.joblib
                           |- metrics.json
                           |- threshold.json
                           |- metadata.json
                           |- reference_profile.json
                           `- model_bundle.zip

Frontend (Next.js) -> FastAPI /predict, /metrics
Monitoring consumer -> downloads model bundle from HF
```

## Project Structure

```text
backend/
  app/
  requirements.txt
  environment.yml
  .env.example
frontend/
  app/
  package.json
assets/screenshots/
```

## Backend Setup

```bash
cd backend
conda env create -f environment.yml
conda activate churn-backend
python -m app.train
uvicorn app.main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs`

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

UI: `http://localhost:3000`  
Default API target: `http://localhost:8000`

## Model Registry Workflow

Build bundle:

```bash
cd backend
python -m app.package_model
```

Publish to Hugging Face:

```bash
cd backend
copy .env.example .env
# set HF_REPO_ID and HF_TOKEN (write token)
python -m app.publish_model
```

Download from Hugging Face:

```bash
cd backend
python -m app.download_model
```

## API Endpoints

- `GET /health`
- `POST /predict`
- `GET /metrics`
- `GET /metadata`
- `GET /reference-profile`

<!--
## Screenshots

Place screenshots in `assets/screenshots/` and link them here, for example:
- `assets/screenshots/ui-dashboard.png`
- `assets/screenshots/api-docs.png`
-->
