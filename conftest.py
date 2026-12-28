"""Let the test suite be invoked from the workspace root as well as EBAIF/.

The tests import both ``src.ebaif...`` and ``ebaif...`` relative to the EBAIF
project root; several test modules additionally append ``$CWD/src`` themselves.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for entry in (ROOT, os.path.join(ROOT, "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)
