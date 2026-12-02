@echo off
setlocal
cd /d "%~dp0"
echo Menjalankan Gemini Web2API di background (http://127.0.0.1:8081)...
if exist .venv\Scripts\pythonw.exe (
  start "" /b .venv\Scripts\pythonw.exe gemini_web2api.py
) else if exist .venv\Scripts\python.exe (
  start "" /b .venv\Scripts\python.exe gemini_web2api.py >> gemini_web2api.log 2>&1
) else (
  where pythonw >nul 2>nul
  if %errorlevel%==0 (
    start "" /b pythonw gemini_web2api.py
  ) else (
    start "" /b python gemini_web2api.py >> gemini_web2api.log 2>&1
  )
)

