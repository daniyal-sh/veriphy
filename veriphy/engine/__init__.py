"""Untrusted Symbolic Search & Canonicalization Engines for veriphy.

All engines here live strictly OUTSIDE the trusted kernel boundary:
  - `egraph`: proof-producing equality saturation emitting checkable `phys-lite` certificates
  - `calculus`: symbolic differentiation, Euler-Lagrange variation, IBP, Taylor/Lagrange extraction
  - `tensors`: Einstein-summation index checker & Butler-Portugal symmetry canonicalizer
  - `operators`: non-commutative operator algebra, commutators, anticommutators, adjoints
"""
