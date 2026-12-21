# NeuroEYE

Image-analysis web app for neurohistology. **Current focus: H&E module** (stain intensity, cell count,
morphology, region-specific analysis, pyknotic nuclei, neuronal density, group statistics, CSV export).
IHC and fluorescence (ROS, Janus Green, MitoSOX) modules are planned.

## Architecture (Vercel + GitHub)

```
neuroeye/
  frontend/   Next.js (TypeScript) -> deploy on Vercel
  backend/    FastAPI (Python)     -> deploy on Render / Railway / Fly.io / HF Spaces (Docker)
```

Vercel serverless functions have a ~250 MB size limit and short run times, so heavy image-analysis
libraries (Cellpose/PyTorch, scikit-image, OpenCV) run in the separate Python backend.
The frontend talks to it through `NEXT_PUBLIC_API_URL`.

## Run locally

```bash
# Terminal 1 - backend
cd backend
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Terminal 2 - frontend
cd frontend
cp .env.example .env.local
npm install
npm run dev                                          # http://localhost:3000
```

## Push to GitHub

```bash
git init && git add . && git commit -m "NeuroEYE step 1: scaffold"
git branch -M main
git remote add origin https://github.com/<your-username>/neuroeye.git
git push -u origin main
```

## Deploy

1. **Backend:** create a Web Service from the repo (Root directory `backend`, Dockerfile). Set env var
   `CORS_ORIGINS=https://<your-app>.vercel.app`. Note the service URL.
2. **Frontend:** import the repo in Vercel, set **Root Directory = `frontend`**, and add env var
   `NEXT_PUBLIC_API_URL=<backend URL>`. Deploy.

## Roadmap
Step 1 scaffold (this) -> 2 groups & upload -> 3 calibration -> 4 stain -> 5 segmentation -> 6 neurons ->
7 pyknosis -> 8 morphology -> 9 regions -> 10 pipeline -> 11 stats -> 12 graphs -> 13 export -> 14 validation.
