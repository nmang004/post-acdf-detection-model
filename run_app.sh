#!/bin/bash
# Launch Post-ACDF Infection Detection Web Interface

echo "======================================================"
echo "Post-ACDF Infection Detection - Web Interface"
echo "======================================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "⚠️  Virtual environment not found. Creating one..."
    python3 -m venv venv
    echo "✅ Virtual environment created"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Check if dependencies are installed
if ! python -c "import streamlit" 2>/dev/null; then
    echo "📦 Installing dependencies..."
    pip install -q -r requirements.txt
    echo "✅ Dependencies installed"
fi

# Check for model
if [ ! -f "models/saved_models/best_model.pth" ]; then
    echo ""
    echo "⚠️  WARNING: Trained model not found!"
    echo "   Expected location: models/saved_models/best_model.pth"
    echo ""
    echo "   Please train a model first:"
    echo "   python train.py --config configs/config.yaml"
    echo ""
    read -p "   Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Launch Streamlit
echo ""
echo "🚀 Launching web interface..."
echo "   URL: http://localhost:8501"
echo ""
echo "   Press Ctrl+C to stop"
echo ""

streamlit run app.py
