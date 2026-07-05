#!/bin/bash

# ================================
# TextGuard AI - Setup Script
# ================================
# Automated setup for development and deployment

set -e  # Exit on error

echo "================================"
echo "🚀 TextGuard AI - Setup Script"
echo "================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Helper functions
info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

success() {
    echo -e "${GREEN}✅ $1${NC}"
}

warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

error() {
    echo -e "${RED}❌ $1${NC}"
}

# Check if Python is installed
info "Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    error "Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
success "Python $PYTHON_VERSION found"

# Check if pip is installed
info "Checking pip installation..."
if ! command -v pip3 &> /dev/null; then
    error "pip3 is not installed. Please install pip."
    exit 1
fi
success "pip found"

# Navigate to server directory
info "Navigating to server directory..."
cd server 2>/dev/null || {
    error "Server directory not found. Please run this script from project root."
    exit 1
}
success "In server directory"

# Create virtual environment
info "Creating virtual environment..."
if [ -d "venv" ]; then
    warning "Virtual environment already exists. Skipping creation."
else
    python3 -m venv venv
    success "Virtual environment created"
fi

# Activate virtual environment
info "Activating virtual environment..."
source venv/bin/activate || {
    # Windows activation
    source venv/Scripts/activate
}
success "Virtual environment activated"

# Upgrade pip
info "Upgrading pip..."
pip install --upgrade pip
success "pip upgraded"

# Install dependencies
info "Installing dependencies from requirements.txt..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    success "Dependencies installed"
else
    error "requirements.txt not found!"
    exit 1
fi

# Create .env file if it doesn't exist
info "Checking for .env file..."
if [ -f ".env" ]; then
    warning ".env file already exists. Skipping creation."
else
    if [ -f ".env.example" ]; then
        cp .env.example .env
        success ".env file created from .env.example"
        warning "⚠️  IMPORTANT: Edit .env file and add your MODEL_URL!"
        echo ""
        echo "📝 Steps to configure .env:"
        echo "1. Upload your model to Google Drive"
        echo "2. Get shareable link (Anyone with link can view)"
        echo "3. Convert to direct download link"
        echo "4. Update MODEL_URL in .env file"
        echo ""
    else
        error ".env.example not found!"
        exit 1
    fi
fi

# Create artifacts directory
info "Creating artifacts directory..."
mkdir -p artifacts
success "Artifacts directory ready"

# Download NLTK data
info "Downloading NLTK data..."
python3 << EOF
import nltk
import sys

try:
    print("📥 Downloading punkt tokenizer...")
    nltk.download('punkt', quiet=True)
    print("📥 Downloading stopwords...")
    nltk.download('stopwords', quiet=True)
    print("✅ NLTK data downloaded successfully")
except Exception as e:
    print(f"⚠️  Warning: Could not download NLTK data: {e}")
    print("   Application will use fallback methods")
    sys.exit(0)
EOF

# Check if model exists
info "Checking for trained model..."
if [ -f "artifacts/universal_text_system.pkl" ]; then
    success "Model found locally!"
    FILE_SIZE=$(du -h artifacts/universal_text_system.pkl | cut -f1)
    echo "   Model size: $FILE_SIZE"
else
    warning "Model not found locally."
    warning "Model will be downloaded from MODEL_URL on first run."
    echo ""
    echo "📝 Make sure to:"
    echo "1. Upload your model (universal_text_system.pkl) to cloud storage"
    echo "2. Set MODEL_URL in .env file"
    echo "3. Run the application - it will auto-download the model"
    echo ""
fi

# Test imports
info "Testing Python imports..."
python3 << EOF
import sys

packages = [
    'flask',
    'flask_cors',
    'numpy',
    'sklearn',
    'requests',
    'nltk'
]

failed = []
for package in packages:
    try:
        __import__(package)
        print(f"✅ {package}")
    except ImportError:
        print(f"❌ {package}")
        failed.append(package)

if failed:
    print(f"\n⚠️  Failed to import: {', '.join(failed)}")
    sys.exit(1)
else:
    print("\n✅ All packages imported successfully!")
EOF

# Create run script
info "Creating run script..."
cat > run.sh << 'EOF'
#!/bin/bash
cd server
source venv/bin/activate
python app.py
EOF
chmod +x run.sh
success "Run script created (run.sh)"

# Success message
echo ""
echo "================================"
success "Setup complete! 🎉"
echo "================================"
echo ""
echo "📋 Next steps:"
echo ""
echo "1. Configure .env file:"
echo "   cd server"
echo "   nano .env  # or use your favorite editor"
echo ""
echo "2. Add your MODEL_URL (Google Drive/S3/Hugging Face)"
echo ""
echo "3. Start the server:"
echo "   python app.py"
echo "   # Or use: ./run.sh"
echo ""
echo "4. Open client in browser:"
echo "   client/index.html"
echo ""
echo "5. Test the API:"
echo "   curl http://localhost:5000/api/health"
echo ""
echo "================================"
echo "📚 Documentation:"
echo "   - DEPLOYMENT-GUIDE.md"
echo "   - README.md"
echo "================================"
echo ""