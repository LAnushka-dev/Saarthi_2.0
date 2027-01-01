# Pure-Python AI/ML Engineer launcher (FastAPI + Streamlit — NO Node.js/Next.js)
$root = $PSScriptRoot
$mlDir = Join-Path $root "ML model"

Write-Host "Starting FastAPI ML Server (http://127.0.0.1:8000/docs)..." -ForegroundColor Green
Start-Process powershell -WorkingDirectory $mlDir -ArgumentList "-NoExit", "-Command", "python -m uvicorn api_server:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "Starting Streamlit AI/ML Dashboard (http://127.0.0.1:8501)..." -ForegroundColor Cyan
Start-Process powershell -WorkingDirectory $mlDir -ArgumentList "-NoExit", "-Command", "python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501"
