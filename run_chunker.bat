@echo off
cd /d "%~dp0"
echo Watching data\full_games for new full-game videos...
echo Drop a large mp4 into data\full_games and it will be split into chunks automatically.
python -m src.chunker --watch data\full_games
pause
