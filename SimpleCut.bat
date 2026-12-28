@echo off
rem Lance SimpleCut. Installe ses dependances dans .venv, la premiere fois et quand elles changent.
setlocal
cd /d "%~dp0"
fc /b pyproject.toml ".venv\installed" >nul 2>nul && goto run

rem "py" n'est pas toujours installe avec Python, donc on essaie d'abord "python".
set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul
if not errorlevel 1 goto install
set "PY=py -3"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul
if not errorlevel 1 goto install
echo Python 3.11 ou plus recent est introuvable : https://www.python.org/downloads/
echo Pendant l'installation, cocher "Add python.exe to PATH".
pause
exit /b 1

:install
if exist ".venv\installed" goto update
echo Installation de SimpleCut, cela prend une minute ou deux...
%PY% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip || goto failed
".venv\Scripts\python.exe" -m pip install --quiet -e . || goto failed
copy /y pyproject.toml ".venv\installed" >nul
goto run

:update
echo Mise a jour des modules...
rem Sans Internet, la version deja installee suffit pour demarrer.
".venv\Scripts\python.exe" -m pip install --quiet -e . && copy /y pyproject.toml ".venv\installed" >nul

:run
start "" ".venv\Scripts\pythonw.exe" -m simplecut %*
exit /b 0

:failed
echo L'installation a echoue. Le message ci-dessus indique pourquoi.
pause
exit /b 1
