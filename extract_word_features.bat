@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto novenv
.venv\Scripts\python.exe extract_word_features.py
echo.
echo Finished. Read the messages above, then close this window.
pause
exit /b
:novenv
echo The Python environment is missing. Double-click start.bat once first, then try again.
pause
