#!/usr/bin/env bash
# Unpacks the DiLiGenT benchmark into data/DiLiGenT/pmsData/.
# The zip must be downloaded by hand (Google Sites link, no direct URL):
#   https://sites.google.com/site/photometricstereodata/single  ->  "DiLiGenT.zip"
# Put DiLiGenT.zip in this data/ folder, then run this script (run.sh calls it).
set -e
cd "$(dirname "$0")"
if [ -d DiLiGenT/pmsData ]; then echo "DiLiGenT already prepared."; exit 0; fi
if [ ! -f DiLiGenT.zip ]; then
  echo "data/DiLiGenT.zip not found. See data/README-data.txt."; exit 1
fi
python3 - <<'PY'
import zipfile
zipfile.ZipFile("DiLiGenT.zip").extractall(".")
PY
[ -d DiLiGenT/pmsData ] && echo "DiLiGenT ready in data/DiLiGenT/pmsData"
