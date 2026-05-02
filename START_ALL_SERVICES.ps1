# Quick startup script for the chatbot system (PowerShell)
# Starts Ollama, Backend, and Frontend in sequence

Write-Host ""
Write-Host "========================================"
Write-Host "   CHATBOT SYSTEM STARTUP SCRIPT"
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if .venv exists
if (-not (Test-Path "chatbot-backend\.venv")) {
    Write-Host "[ERROR] Virtual environment not found at chatbot-backend\.venv" -ForegroundColor Red
    Write-Host "Please run: python -m venv chatbot-backend\.venv" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Check if node_modules exists
if (-not (Test-Path "project\node_modules")) {
    Write-Host "[ERROR] Node modules not found at project\node_modules" -ForegroundColor Red
    Write-Host "Please run: cd project && npm install" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "[STEP 1] Checking Ollama..." -ForegroundColor Yellow
Start-Sleep -Seconds 1

$ollamaCheck = ollama --version 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[WARNING] Ollama might not be running" -ForegroundColor Yellow
    Write-Host "[INFO] You should start Ollama manually with: ollama serve" -ForegroundColor Cyan
    Write-Host "[INFO] Open a new PowerShell window and run that command" -ForegroundColor Cyan
    Write-Host ""
    $startOllama = Read-Host "Start Ollama now? (y/n)"
    if ($startOllama -eq 'y') {
        Start-Process pwsh -ArgumentList "-NoExit -Command ollama serve" -WindowStyle Normal
        Start-Sleep -Seconds 3
    }
} else {
    Write-Host "[OK] Ollama is available" -ForegroundColor Green
}

Write-Host ""
Write-Host "[STEP 2] Starting Backend (FastAPI)..." -ForegroundColor Yellow
Start-Sleep -Seconds 1

$backend = "
cd chatbot-backend
.\.venv\Scripts\Activate.ps1
Write-Host 'Backend starting...' -ForegroundColor Green
python main.py
"

Start-Process pwsh -ArgumentList "-NoExit -Command $backend" -WindowStyle Normal
Write-Host "[STARTED] Backend window opened" -ForegroundColor Green
Start-Sleep -Seconds 5

Write-Host ""
Write-Host "[STEP 3] Starting Frontend (Vite Dev Server)..." -ForegroundColor Yellow
Start-Sleep -Seconds 1

$frontend = "
cd project
Write-Host 'Frontend starting...' -ForegroundColor Green
npm run dev
"

Start-Process pwsh -ArgumentList "-NoExit -Command $frontend" -WindowStyle Normal
Write-Host "[STARTED] Frontend window opened" -ForegroundColor Green
Start-Sleep -Seconds 3

Write-Host ""
Write-Host "========================================"
Write-Host "    STARTUP COMPLETE!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Services should be starting:" -ForegroundColor White
Write-Host "  - Ollama:   http://localhost:11434" -ForegroundColor Cyan
Write-Host "  - Backend:  http://localhost:8000" -ForegroundColor Cyan
Write-Host "  - Frontend: http://localhost:5173" -ForegroundColor Cyan
Write-Host ""
Write-Host "Once all services are running, open your browser and visit:" -ForegroundColor White
Write-Host "  http://localhost:5173" -ForegroundColor Green
Write-Host ""
Write-Host "To test the connection, open browser developer tools (F12)" -ForegroundColor White
Write-Host "and check the console for messages." -ForegroundColor White
Write-Host ""
Write-Host "Press Ctrl+C to stop watching logs" -ForegroundColor Yellow
