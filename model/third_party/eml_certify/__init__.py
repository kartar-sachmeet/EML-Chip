"""Vendored ExperimentEML v1.1.0 `eml-certify` (256-bit Arb verifier & synthesizer).

Source: ExperimentEML/EML-based Products/eml-certify/ (v1.1.0)
Files `eml_certify.py` and `fp_certification.py` are kept verbatim.
"""

from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import eml_certify  # noqa: E402,F401
import fp_certification  # noqa: E402,F401

__all__ = ["eml_certify", "fp_certification"]
