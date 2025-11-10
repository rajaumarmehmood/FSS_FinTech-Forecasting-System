@echo off
echo ============================================================
echo Daily Continuous Learning System
echo ============================================================
echo.
echo Starting adaptive trainer...
echo Time: %date% %time%
echo.

cd /d D:\Documents\Semester 7\NLP\i222617_A_03_SE-B\A02\code\backend
call venv\Scripts\activate.bat
python adaptive_trainer.py

echo.
echo ============================================================
echo Completed at %date% %time%
echo ============================================================
echo.
pause

