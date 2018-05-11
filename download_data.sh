#!/bin/bash
set -e

mkdir -p data
echo "Downloading SNAP cit-HepTh (High Energy Physics Theory) dataset..."
curl -s https://snap.stanford.edu/data/cit-HepTh.txt.gz | gunzip > data/cit-HepTh.txt
echo "Downloaded cit-HepTh.txt"

echo "Downloading SNAP cit-HepPh (High Energy Physics Phenomenology) dataset..."
curl -s https://snap.stanford.edu/data/cit-HepPh.txt.gz | gunzip > data/cit-HepPh.txt
echo "Downloaded cit-HepPh.txt"
