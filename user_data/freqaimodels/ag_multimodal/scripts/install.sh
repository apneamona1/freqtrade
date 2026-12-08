#!/bin/bash
# Install AutoGluon Multimodal App dependencies
# Run from the autogluon_multimodal_app directory

set -e

echo "=============================================="
echo "AutoGluon Multimodal App - Dependency Installer"
echo "=============================================="

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
APP_DIR="$(dirname "$SCRIPT_DIR")"

echo ""
echo "Installing from: $APP_DIR"
echo ""

# Check if we should install cloud dependencies
INSTALL_CLOUD=false
if [ "$1" == "--cloud" ]; then
    INSTALL_CLOUD=true
    echo "Cloud mode: Will install AWS SageMaker dependencies"
fi

# Install core dependencies
echo ""
echo "Installing core dependencies..."
pip install autogluon.multimodal>=1.4.0
pip install torch>=2.2.0
pip install transformers>=4.30.0
pip install timm>=0.9.0
pip install pandas>=1.5.0
pip install numpy>=1.23.0
pip install pillow>=10.0.0
pip install scikit-learn>=1.3.0

if [ "$INSTALL_CLOUD" = true ]; then
    echo ""
    echo "Installing cloud dependencies..."
    pip install autogluon.cloud>=1.0.0
    pip install boto3>=1.28.0
fi

echo ""
echo "=============================================="
echo "Installation complete!"
echo ""
echo "To verify installation, run:"
echo "  python -c \"from autogluon.multimodal import MultiModalPredictor; print('OK')\""
echo ""
if [ "$INSTALL_CLOUD" = true ]; then
    echo "Cloud dependencies installed. Set these environment variables:"
    echo "  export AWS_ACCESS_KEY_ID=your_key"
    echo "  export AWS_SECRET_ACCESS_KEY=your_secret"
    echo "  export AWS_DEFAULT_REGION=us-east-1"
fi
echo "=============================================="
