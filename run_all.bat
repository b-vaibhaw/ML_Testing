@echo off
title Enterprise Forecasting Pipeline Runner
color 0B
cls

echo =========================================================================
echo       MYSORE & KARNATAKA COCONUT INDUSTRIES FORECASTING SYSTEM
echo =========================================================================
echo.
echo [STEP 1/3] Validating python libraries...
echo.

python -c "import torch, pandas, numpy, sklearn, streamlit, plotly, openpyxl; print('✓ Verification complete. All key dependencies are satisfied.')" 2>nul
if %errorlevel% neq 0 (
    echo [!] Missing standard dependencies. Running automatic installation...
    pip install torch pandas numpy scikit-learn streamlit plotly openpyxl transformers
) else (
    echo.
)

echo =========================================================================
echo [STEP 2/3] Running Backend Cross-Validation Pipeline...
echo            (Training baselines, TimesFM, Chronos, and Custom Transformer)
echo =========================================================================
echo.
python backend_ml_pipeline.py
if %errorlevel% neq 0 (
    echo.
    echo ❌ ERROR: Pipeline run failed. Please check backend_ml_pipeline.py errors.
    pause
    exit /b %errorlevel%
)

echo.
echo =========================================================================
echo [STEP 3/3] Launching Interactive Streamlit Dashboard...
echo            (Port: 8501, headless mode)
echo =========================================================================
echo.
echo App URL: http://localhost:8501
echo.
start "" "http://localhost:8501"
python -m streamlit run app.py --server.port 8501 --server.headless true

pause
