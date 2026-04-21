@echo off
title Sentinel — Starting All Services
color 0A

echo.
echo  ========================================
echo   SENTINEL — Starting All Services
echo  ========================================
echo.

cd C:\Sentinel

echo  [1/7] Activating virtual environment...
call venv\Scripts\activate

echo  [2/7] Starting NLP Tagger (port 8001)...
start "NLP Tagger" cmd /k "cd C:\Sentinel\query && call C:\Sentinel\venv\Scripts\activate && uvicorn main:app --port 8001"
timeout /t 3 /nobreak >nul

echo  [3/7] Starting RL Router (port 8000)...
start "RL Router" cmd /k "cd C:\Sentinel\query && call C:\Sentinel\venv\Scripts\activate && uvicorn api:app --port 8000"
timeout /t 3 /nobreak >nul

echo  [4/7] Starting LoRA LLM (port 8002)...
start "LoRA LLM" cmd /k "cd C:\Sentinel\lora && call C:\Sentinel\venv\Scripts\activate && uvicorn Serve_lora:app --port 8002"
timeout /t 5 /nobreak >nul

echo  [5/7] Starting RAG Service (port 8003)...
start "RAG Service" cmd /k "cd C:\Sentinel\rag && call C:\Sentinel\venv\Scripts\activate && uvicorn rag_service:app --port 8003"
timeout /t 5 /nobreak >nul

echo  [6/7] Starting Sentinel Guard (port 8004)...
start "Sentinel Guard" cmd /k "cd C:\Sentinel && call venv\Scripts\activate && uvicorn sentinel_guard:app --port 8004"
timeout /t 3 /nobreak >nul

echo  [7/7] Starting Sentinel Explain (port 8005)...
start "Sentinel Explain" cmd /k "cd C:\Sentinel && call venv\Scripts\activate && uvicorn sentinel_explain:app --port 8005"
timeout /t 3 /nobreak >nul

echo  [8/8] Starting Sentinel Agent (port 8006)...
start "Sentinel Agent" cmd /k "cd C:\Sentinel && call venv\Scripts\activate && uvicorn sentinel_agent:app --port 8006"
timeout /t 5 /nobreak >nul

echo.
echo  ========================================
echo   All services started. Starting ngrok...
echo  ========================================
echo.

start "ngrok" cmd /k "ngrok http 8006"

echo.
echo  ----------------------------------------
echo   DONE. Check the ngrok window for your
echo   public URL and share it in the demo.
echo  ----------------------------------------
echo.
pause