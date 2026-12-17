@echo off
title Basketball Film Studio
cd /d "%~dp0"

echo ==========================================
echo   Basketball Film Studio - starting up
echo ==========================================

echo [1/4] Checking for updates from GitHub...
git pull --ff-only >nul 2>&1
if errorlevel 1 (
  echo       (not a git repo yet or no remote - skipping update)
) else (
  echo       updated.
)

echo [2/4] Installing / updating dependencies...
python -m pip install -q -r requirements.txt >nul 2>&1
if errorlevel 1 echo       WARNING: dependency install had issues - continuing anyway

echo [3/4] Processing new full-game footage in data\full_games ...
if not exist data\full_games mkdir data\full_games
python -m src.chunker --once data\full_games 2>nul
if errorlevel 1 echo       (chunker skipped - no new files or not ready yet)

echo [4/4] Launching the seeder / analysis app...
echo.
python seeder_app.py
pause
