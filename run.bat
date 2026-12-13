@echo off
rem Malicious URL Detection - one-click start (Windows).
rem First start: creates .venv, installs the packages and prepares the model (Ollama + Qwen3 8B, about 5 GB).
rem Later starts: opens the application directly at http://localhost:8501
setlocal
cd /d "%~dp0"
title Malicious URL Detection
if not defined PORT set "PORT=8501"

echo [1/4] Python
if exist ".venv\Scripts\python.exe" goto packages
set "PY="
py -3.13 -c "import sys" >nul 2>nul && set "PY=py -3.13"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && set "PY=python"
if not defined PY (
    echo Python 3.13 was not found. Install it from https://www.python.org/downloads/ and start run.bat again.
    goto fail
)
echo       Creating the virtual environment .venv
%PY% -m venv .venv || goto fail

:packages
echo [2/4] Packages
.venv\Scripts\python -c "import streamlit, smolagents, sklearn, pandas, plotly, pyarrow" >nul 2>nul && goto ollama
echo       Installing requirements.txt - the first start takes a few minutes
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt || goto fail

:ollama
echo [3/4] Language model - Ollama
curl -s -m 3 http://localhost:11434/api/tags >nul 2>nul && goto model
where ollama >nul 2>nul || goto no_ollama
echo       Starting Ollama
start "Ollama" /min ollama serve
for /l %%i in (1,1,20) do (
    timeout /t 1 /nobreak >nul
    curl -s -m 2 http://localhost:11434/api/tags >nul 2>nul && goto model
)
goto no_ollama

:model
curl -s http://localhost:11434/api/tags | findstr /c:"qwen3-agents" >nul && goto dataset
echo       Downloading Qwen3 8B - about 5 GB, only on the first start
.venv\Scripts\python scripts\setup_ollama.py || goto fail
goto dataset

:no_ollama
echo.
echo   WARNING: Ollama is not running. Install it from https://ollama.com and start run.bat again.
echo   The application opens, but the agents cannot answer without the language model.
echo.

:dataset
if exist "data\raw\malicious_phish.csv" goto start
echo.
echo   WARNING: data\raw\malicious_phish.csv is missing. Download it from
echo   https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset into data\raw\
echo.

:start
curl -s -m 2 http://localhost:%PORT%/_stcore/health >nul 2>nul || goto launch
echo.
echo   Port %PORT% is already in use - an older copy of the application is probably still running.
echo   Close that window or terminal first, then start run.bat again.
goto end

:launch
echo [4/4] Application: http://localhost:%PORT%   (close this window to stop it)
if not defined NO_BROWSER start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 90; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://localhost:%PORT%/_stcore/health | Out-Null; Start-Process http://localhost:%PORT%; break } catch { Start-Sleep 1 } }"
.venv\Scripts\python -m streamlit run app.py --server.headless true --server.port %PORT%
goto end

:fail
echo.
echo   Start failed. See the messages above.

:end
pause
