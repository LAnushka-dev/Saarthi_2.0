# One-command launcher for SAARTHI / AgriRoute (FastAPI ML + Next.js Frontend)
$root = $PSScriptRoot
$mlDir = Join-Path $root "ML model"

Write-Host "Starting SAARTHI ML API (FastAPI on http://127.0.0.1:8000/docs)..." -ForegroundColor Green
Start-Process powershell -WorkingDirectory $mlDir -ArgumentList "-NoExit", "-Command", "python -m uvicorn api_server:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "Starting SAARTHI Frontend (Next.js on http://localhost:3000)..." -ForegroundColor Cyan
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command", "npm.cmd run dev"

Write-Host "Waiting briefly, then opening http://localhost:3000/ml ..." -ForegroundColor Yellow
Start-Sleep -Seconds 6
Start-Process "http://localhost:3000/ml"
