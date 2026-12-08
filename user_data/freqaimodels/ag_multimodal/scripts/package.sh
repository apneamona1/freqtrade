#!/bin/bash
# Package AutoGluon Multimodal App for distribution
# Creates a zip file that can be extracted into Freqtrade's user_data/freqaimodels/

set -e

echo "=============================================="
echo "AutoGluon Multimodal App - Packager"
echo "=============================================="

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
APP_DIR="$(dirname "$SCRIPT_DIR")"
FREQAIMODELS_DIR="$(dirname "$APP_DIR")"
OUTPUT_DIR="${1:-$FREQAIMODELS_DIR}"
OUTPUT_FILE="autogluon_multimodal_app.zip"

echo ""
echo "Packaging from: $APP_DIR"
echo "Output to: $OUTPUT_DIR/$OUTPUT_FILE"
echo ""

# Create temporary directory for packaging
TEMP_DIR=$(mktemp -d)
PACKAGE_DIR="$TEMP_DIR/freqaimodels"
mkdir -p "$PACKAGE_DIR"

# Copy the app package
echo "Copying app package..."
cp -r "$APP_DIR" "$PACKAGE_DIR/"

# Copy entrypoint wrapper files
echo "Copying entrypoint wrappers..."
cp "$FREQAIMODELS_DIR/AutoGluonMultimodalRegressor.py" "$PACKAGE_DIR/"
cp "$FREQAIMODELS_DIR/AutoGluonMultimodalClassifier.py" "$PACKAGE_DIR/"
cp "$FREQAIMODELS_DIR/AutoGluonMultimodalCloudRegressor.py" "$PACKAGE_DIR/"
cp "$FREQAIMODELS_DIR/AutoGluonMultimodalCloudClassifier.py" "$PACKAGE_DIR/"

# Remove __pycache__ directories
echo "Cleaning up cache files..."
find "$PACKAGE_DIR" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "$PACKAGE_DIR" -type f -name "*.pyc" -delete 2>/dev/null || true

# Create the zip file
echo "Creating zip archive..."
cd "$TEMP_DIR"
zip -r "$OUTPUT_DIR/$OUTPUT_FILE" freqaimodels/

# Cleanup
rm -rf "$TEMP_DIR"

echo ""
echo "=============================================="
echo "Package created: $OUTPUT_DIR/$OUTPUT_FILE"
echo ""
echo "To install in Freqtrade:"
echo "  1. cd /path/to/freqtrade/user_data"
echo "  2. unzip autogluon_multimodal_app.zip"
echo "  3. cd freqaimodels/autogluon_multimodal_app/scripts"
echo "  4. ./install.sh  # or ./install.sh --cloud for AWS"
echo "=============================================="
