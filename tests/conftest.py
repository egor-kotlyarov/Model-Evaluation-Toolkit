import sys
from pathlib import Path

# MET imports sibling modules directly when run as src/main.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
