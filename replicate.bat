@echo off
rem Double-click to rebuild the tables: a local Python environment, its packages, then replicate.py.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3.13 -m venv .venv 2>nul || python -m venv .venv || goto nopython
)
.venv\Scripts\python -m pip install --disable-pip-version-check -q -r requirements.txt || goto failed
.venv\Scripts\python replicate.py
set rc=%errorlevel%
goto done

:nopython
echo Python 3.13 was not found. Install it from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH"), then run this file again.
set rc=1
goto done

:failed
echo Installing the packages in requirements.txt failed; see the messages above.
set rc=1

:done
pause
exit /b %rc%
