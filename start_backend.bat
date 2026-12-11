@echo off
echo ==========================================
echo  Hybrid LLM Hallucination Detector
echo  Starting Backend (FastAPI) ...
echo ==========================================
cd /d "%~dp0"
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
