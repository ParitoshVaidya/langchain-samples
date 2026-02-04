#!/bin/bash

# --- 1. Project Setup ---
VENV_NAME="venv"

echo "🚀 Starting GST Agent Setup..."

# --- 2. Check for Ollama (The Engine) ---
if ! command -v ollama &> /dev/null; then
    echo "❌ Error: Ollama is not installed. Please install it from ollama.com"
    exit 1
fi

# --- 3. Virtual Environment Logic ---
if [ ! -d "$VENV_NAME" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv $VENV_NAME
else
    echo "✅ Virtual environment already exists."
fi

# Activate the environment
source $VENV_NAME/bin/activate

# --- 4. Install Dependencies ---
echo "📥 Installing/Updating requirements..."
pip install --upgrade pip
pip install -r requirements.txt

# --- 5. Pre-run Model Check ---
echo "🧠 Ensuring AI models are available locally..."
ollama pull qwen2.5:0.5b
ollama pull nomic-embed-text

# --- 6. Launch App ---
echo "🏁 Launching Streamlit..."
streamlit run app.py