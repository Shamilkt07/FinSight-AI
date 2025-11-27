import os
import sys

# Insert project root (parent of tests) to sys.path so "import src.*" works.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
