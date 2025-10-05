@echo off
REM Launch Post-ACDF Infection Detection Web Interface (Windows)

echo ======================================================
echo Post-ACDF Infection Detection - Web Interface
echo ======================================================
echo.

REM Check if virtual environment exists
if not exist "venv\" (
    echo WARNING: Virtual environment not found. Creating one...
    python -m venv venv
    echo Virtual environment created
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

REM Check if dependencies are installed
python -c "import streamlit" 2>nul
if errorlevel 1 (
    echo Installing dependencies...
    pip install -q -r requirements.txt
    echo Dependencies installed
)

REM Check for model
if not exist "models\saved_models\best_model.pth" (
    echo.
    echo WARNING: Trained model not found!
    echo    Expected location: models\saved_models\best_model.pth
    echo.
    echo    Please train a model first:
    echo    python train.py --config configs\config.yaml
    echo.
    set /p continue="   Continue anyway? (y/n) "
    if /i not "%continue%"=="y" exit /b 1
)

REM Launch Streamlit
echo.
echo Launching web interface...
echo    URL: http://localhost:8501
echo.
echo    Press Ctrl+C to stop
echo.

streamlit run app.py
