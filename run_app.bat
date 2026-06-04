@echo off
title SteelJoint CBFEM Pro - Launcher
echo =========================================
echo  Starting SteelJoint CBFEM Pro Desktop App
echo =========================================
set PYTHONPATH=%~dp0src
start "" "C:\Users\vuhuynh\AppData\Local\Programs\Python\Python313\python.exe" -m steeljoint.app.main
echo App launched in background.
pause
