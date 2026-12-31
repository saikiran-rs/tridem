@echo off
rem Tridem in the terminal (Windows).   tridem.bat [--connect http://host:8080]
setlocal
cd /d "%~dp0"
set "PY="
for %%V in (3.13 3.12 3.14 3.11 3.10) do if not defined PY (py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V")
if not defined PY (python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "PY=python")
rem Python can be installed without being on the search path: ask the registry
for %%K in (HKCU HKLM) do for %%V in (3.13 3.12 3.14 3.11 3.10) do if not defined PY for /f "tokens=2,*" %%A in ('reg query %%K\SOFTWARE\Python\PythonCore\%%V\InstallPath /v ExecutablePath 2^>nul ^| find "REG_SZ"') do if exist "%%B" set PY="%%B"
if not defined PY (
  echo Tridem's app needs Python 3.10 or newer. To install it:  winget install Python.Python.3.13
  echo Then start this file again.
  pause
  exit /b 1
)
fc /b app\requirements.txt app\.venv\installed >nul 2>&1
if not errorlevel 1 goto start
echo Preparing the app (only the first time)...
if exist app\.venv rmdir /s /q app\.venv
%PY% -m venv app\.venv || goto failed
app\.venv\Scripts\python.exe -m pip install -q --disable-pip-version-check --require-hashes --only-binary :all: -r app\requirements.txt || goto failed
copy /y app\requirements.txt app\.venv\installed >nul
:start
set "PYTHONPATH=app"
set "PYTHONUTF8=1"
app\.venv\Scripts\python.exe -m tridem_app %*
if errorlevel 1 pause
exit /b %errorlevel%
:failed
echo The app could not be prepared. Check the internet connection and start this file again.
pause
exit /b 1
