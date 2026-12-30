@echo off
cd /d "%~dp0"
if not exist .venv-demo (
  python -m venv .venv-demo || goto :fail
)
.venv-demo\Scripts\python -m pip install -q -r requirements-render.txt || goto :fail
set PYTHONPATH=src
.venv-demo\Scripts\python -m prism_memory.worklet2.mentor_demo
goto :eof
:fail
echo Setup failed. Check that Python 3.12 or newer is installed and you are online for the first run.
pause
