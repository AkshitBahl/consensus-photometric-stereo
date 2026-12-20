@echo off
rem Reproduce every result on Windows:  run.bat   (or  run.bat --quick)
rem Same as "bash run.sh" on macOS/Linux; see README.md.
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
    py -3 run.py %*
    goto :end
)
where python >nul 2>nul
if not errorlevel 1 (
    python run.py %*
    goto :end
)
echo Python 3 was not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
exit /b 1
:end
exit /b %errorlevel%
