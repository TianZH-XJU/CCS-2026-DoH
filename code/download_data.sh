#!/bin/bash
# Download DoH datasets

set -e
DATA_DIR="data"
mkdir -p $DATA_DIR

echo "=== Downloading CIRA-CIC-DoHBrw-2020 combined dataset ==="
# Note: The actual ZIP needs to be downloaded from Hokkaido University
# https://eprints.lib.hokudai.ac.jp/dspace/handle/2115/88092

# Check if we already have extracted data
if [ -f "$DATA_DIR/l1-total-add.csv" ]; then
    echo "Data already exists, skipping download"
else
    echo "Downloading from Hokkaido University..."
    wget -O $DATA_DIR/DoHBrw.zip "https://eprints.lib.hokudai.ac.jp/dspace/bitstream/2115/88092/1/CIRA-CIC-DoHBrw-2020-and-DoH-Tunnel-Traffic-HKD.zip" || {
        echo "Direct download failed. Please download manually from:"
        echo "https://eprints.lib.hokudai.ac.jp/dspace/handle/2115/88092"
        exit 1
    }
    unzip -o $DATA_DIR/DoHBrw.zip -d $DATA_DIR/
fi

echo "=== Data download complete ==="
ls -la $DATA_DIR/
