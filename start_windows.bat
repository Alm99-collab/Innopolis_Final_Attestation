@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
for %%v in (3.12 3.13 3.11 3.14) do if not defined PY py -%%v -c "import sys" >nul 2>nul && set "PY=py -%%v"
if not defined PY python -c "import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)" >nul 2>nul && set "PY=python"
if defined PY %PY% run.py %*
if not defined PY echo Не найден Python версии от 3.11 до 3.14.
if not defined PY echo Установите Python 3.12 с сайта python.org, при установке отметьте пункт Add python.exe to PATH.
if not defined PY start "" https://www.python.org/downloads/windows/
pause
