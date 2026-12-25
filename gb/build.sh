#!/bin/bash
# usage: build.sh <intmodel.npz>   -> storyteller.gbc
set -e
cd "$(dirname "$0")"
python3 ../src/gen_rom.py "$1" ../data/bpe512.json build
rgbasm -Wall -o build/main.o main.asm
rgblink -m build/storyteller.map -n build/storyteller.sym -o build/storyteller.gbc build/main.o
rgbfix -C -v -m MBC5 -p 0xFF -t STORYTELLER -l 0x33 -k ST -i STLM build/storyteller.gbc
ls -la build/storyteller.gbc
