@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run: creating the Python environment. This takes a few minutes...
  py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || python -m venv .venv
  if not exist ".venv\Scripts\python.exe" goto nopython
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto nopython
)
set OPEN_BROWSER=1
echo Starting SignPath. The browser opens by itself at http://127.0.0.1:8001 ...
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
echo.
echo The server stopped. Read any error above, then close this window.
pause
exit /b
:nopython
echo.
echo Setup failed. SignPath needs Python 3.12 or 3.11 (MediaPipe does not work on 3.13).
echo Install Python 3.12 from python.org, delete the .venv folder here, and run start.bat again.
pause
