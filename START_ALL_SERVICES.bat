@echo off
REM Quick startup script for the chatbot system
REM Starts Ollama, Backend, and Frontend in sequence

echo.
echo ========================================
echo     CHATBOT SYSTEM STARTUP SCRIPT
echo ========================================
echo.

REM Check if .venv exists
if not exist "chatbot-backend\.venv\" (
    echo [ERROR] Virtual environment not found at chatbot-backend\.venv\
    echo Please run: python -m venv chatbot-backend\.venv
    pause
    exit /b 1
)

REM Check if node_modules exists
if not exist "project\node_modules\" (
    echo [ERROR] Node modules not found at project\node_modules\
    echo Please run: cd project && npm install
    pause
    exit /b 1
)

echo.
echo [STEP 1] Checking Ollama...
timeout /t 1 /nobreak
wsl -d ollama ollama --version >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Ollama might not be installed or WSL integration not found
    echo [INFO] You can start Ollama manually with: ollama serve
    echo [INFO] Then continue with backend startup...
) else (
    echo [INFO] Ollama found. Starting in new terminal...
    start "Ollama Server" cmd /k "ollama serve"
    timeout /t 3 /nobreak
)

echo.
echo [STEP 2] Starting Backend (FastAPI)...
timeout /t 1 /nobreak
start "Chatbot Backend" cmd /k "cd chatbot-backend && .\.venv\Scripts\Activate.ps1 && python main.py"
timeout /t 5 /nobreak

echo.
echo [STEP 3] Starting Frontend (Vite Dev Server)...
timeout /t 1 /nobreak
start "Chatbot Frontend" cmd /k "cd project && npm run dev"
timeout /t 3 /nobreak

echo.
echo ========================================
echo     STARTUP COMPLETE!
echo ========================================
echo.
echo Services should be starting:
echo   - Ollama:   http://localhost:11434
echo   - Backend:  http://localhost:8000
echo   - Frontend: http://localhost:5173
echo.
echo Check the opened terminal windows for startup messages.
echo.
echo Once all services are running, open your browser and visit:
echo   http://localhost:5173
echo.
echo To test the connection, open browser developer tools (F12)
echo and check the console for messages.
echo.
pause
