@echo off
chcp 65001 > nul
echo ================================================================================
echo ECE-9063 Project - Complete Pipeline Analysis
echo Healthcare Data Analysis Pipeline
echo ================================================================================
echo.

python run_all_analysis.py

echo.
echo ================================================================================
echo Execution complete! Press any key to exit...
echo ================================================================================
pause > nul
