@echo off
REM AURA setup for Windows. Works relative to this file, from any folder.
cd /d "%~dp0"

echo [1/3] Creating virtual environment in .venv ...
if not exist .venv python -m venv .venv || goto :error
call .venv\Scripts\activate.bat || goto :error

echo [2/3] Installing requirements ...
REM Optional (NVIDIA GPU): install CUDA PyTorch first, e.g.
REM   python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --upgrade pip || goto :error
python -m pip install -r requirements.txt || goto :error

echo [3/3] Creating data/results/videos folders ...
for %%d in (data\behavioral data\eye_images data\eye_tracking\csv results videos) do if not exist "%%d" mkdir "%%d"

echo.
echo Setup complete. Start the app with:
echo   .venv\Scripts\activate.bat
echo   python web\app.py
pause
exit /b 0

:error
echo Setup failed.
pause
exit /b 1
