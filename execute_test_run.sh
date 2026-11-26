#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# ==========================================
# USER CONFIGURATION (Modify paths as needed)
# ==========================================
INPUT_TXT_FILEPATH="test_run/test_text.txt"
DOMAIN_NAME="test_domain"
PDDL_EXPORT="test_run/pddl"
STATS_EXPORT_PATH="test_run/stats/"
GRAPH_EXPORT_DIR="test_run/graphs/"
CCBM=True
COREF_RESOLUTION=False

# ==========================================
# PATH RESOLUTION & VALIDATION
# ==========================================
MAIN_SCRIPT="main.py"

if [ ! -f "$MAIN_SCRIPT" ]; then
    echo "Error: '${MAIN_SCRIPT}' not found in the root directory."
    exit 1
fi

# Check that the input file exists
if [ ! -f "$INPUT_TXT_FILEPATH" ]; then
    echo "Error: Input file '${INPUT_TXT_FILEPATH}' not found."
    exit 1
fi

# Convert paths to absolute paths cleanly
ABS_INPUT_PATH="$(realpath "$INPUT_TXT_FILEPATH")"
ABS_PDDL_EXPORT="$(realpath -m "$PDDL_EXPORT")"
ABS_STATS_EXPORT="$(realpath -m "$STATS_EXPORT_PATH")"
ABS_GRAPH_EXPORT="$(realpath -m "$GRAPH_EXPORT_DIR")"

# Create output directories if they don't exist
mkdir -p "$ABS_PDDL_EXPORT"
mkdir -p "$ABS_STATS_EXPORT"
mkdir -p "$ABS_GRAPH_EXPORT"

# ==========================================
# EXECUTION SUMMARY
# ==========================================
echo "=========================================="
echo " Starting Text2HBM Pipeline Execution"
echo "=========================================="
echo " Domain Name        : $DOMAIN_NAME"
echo " Input File         : $ABS_INPUT_PATH"
echo " PDDL Export Dir    : $ABS_PDDL_EXPORT"
echo " Stats Export Path  : $ABS_STATS_EXPORT"
echo " Graph Export Dir   : $ABS_GRAPH_EXPORT"
echo " CCBM               : $CCBM"
echo " Coref Resolution   : $COREF_RESOLUTION"
echo "=========================================="

# ==========================================
# RUNNING THE PIPELINE VIA ROOT main.py
# ==========================================
python3 "$MAIN_SCRIPT" \
    "$ABS_INPUT_PATH" \
    "$DOMAIN_NAME" \
    "$ABS_PDDL_EXPORT" \
    "$ABS_STATS_EXPORT" \
    "$ABS_GRAPH_EXPORT" \
    "$CCBM" \
    "$COREF_RESOLUTION"

echo "=========================================="
echo " Pipeline execution completed successfully!"
echo "=========================================="

