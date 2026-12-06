"""veriphy Trusted Certificate Kernel (pure Python 3.12 stdlib only).

Security boundary:
- Zero third-party dependencies.
- No eval(), exec(), or pickle.
- Intended to run as a separate OS process (`python -m veriphy_kernel.check`).
"""

from veriphy_kernel.canonical import canonical_hash, canonical_json

__all__ = ["canonical_hash", "canonical_json"]
