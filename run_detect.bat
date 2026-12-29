@echo off
cd "C:\Users\RAMSHA\Desktop\sensebridge_AI"
C:\Users\RAMSHA\Desktop\.venv312\Scripts\python.exe scripts\detect_check.py > logs\detect_check.txt 2>&1
echo Done. Exit code: %errorlevel%
