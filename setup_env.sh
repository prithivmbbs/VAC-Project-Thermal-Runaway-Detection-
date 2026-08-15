#!/usr/bin/env bash
# ==============================================================================
# Script: setup_env.sh
# Purpose: Automatically create Python virtual environment (.venv) and install
#          all dependencies for EV Thermal Runaway Detection & DTW ML project.
# ==============================================================================

set -e

VENV_DIR=".venv"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== EV Thermal Runaway Detection Environment Setup ==="
echo "Project Directory: ${PROJECT_DIR}"

# 1. Check Python installation
if command -v python3 &>/dev/null; then
    PYTHON_BIN="python3"
elif command -v python &>/dev/null; then
    PYTHON_BIN="python"
else
    echo "Error: Python 3 is not installed or not in PATH."
    exit 1
fi

echo "Using Python: $($PYTHON_BIN --version)"

# 2. Create virtual environment if it doesn't exist
if [ ! -d "${VENV_DIR}" ]; then
    echo "Creating virtual environment in ${VENV_DIR}..."
    $PYTHON_BIN -m venv "${VENV_DIR}"
else
    echo "Virtual environment ${VENV_DIR} already exists."
fi

# 3. Activate virtual environment
source "${VENV_DIR}/bin/activate"

# 4. Upgrade pip and setuptools
echo "Upgrading pip and setuptools..."
pip install --upgrade pip setuptools wheel

# 5. Install requirements
echo "Installing requirements from requirements.txt..."
pip install -r "${PROJECT_DIR}/requirements.txt"

echo "=== Virtual Environment Setup Complete! ==="
echo "To activate manually, run:"
echo "    source .venv/bin/activate"
