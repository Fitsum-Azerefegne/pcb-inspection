# PCB Inspection Review Dashboard

React + TypeScript frontend for inspecting PCB images and reviewing flagged anomalies.

## Prerequisites

- Node.js 18+
- FastAPI backend running on `http://localhost:8000` (from the repo root):

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn api.main:app --port 8000
```

## Run Locally

```powershell
cd web
npm install
npm run dev
```

Open `http://localhost:5173`. To point at a different API host, set `VITE_API_URL`:

```powershell
$env:VITE_API_URL="http://localhost:8000"
npm run dev
```

## Build

```powershell
npm run build
```
