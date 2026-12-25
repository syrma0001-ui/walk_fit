@echo off
rem Drop a .pmx / .pmd / .glb / .vrm file onto this file.
chcp 65001 >nul
set PYTHONUTF8=1
if "%~1"=="" (
  echo Drop a .pmx / .pmd / .glb / .vrm file onto this .bat file.
  pause
  exit /b
)
rem Use the Python that already has the packages. If none has them, use any Python.
set "PY="
for %%P in ("python" "py -3") do if not defined PY (%%~P -c "import numpy, scipy" >nul 2>nul && set "PY=%%~P")
for %%P in ("python" "py -3") do if not defined PY (%%~P --version >nul 2>nul && set "PY=%%~P")
if not defined PY (
  echo Python is not installed. Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b
)
%PY% "%~dp0walk.py" "%~1" --video
pause
