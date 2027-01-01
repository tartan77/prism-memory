@echo off
cd /d "%~dp0"
python -m pip install -r requirements-integration.txt || goto :end
set PYTHONPATH=src
python -m prism_memory.integration.run_demo
:end
pause
