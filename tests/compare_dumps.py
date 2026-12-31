#!/usr/bin/env python3
"""Compare two `cpu_check dump` files (e.g. the avx512 and avx2 builds on one machine)."""
import struct, sys, math
a, b = (open(p, 'rb').read() for p in sys.argv[1:3])
assert len(a) == len(b), 'different lengths'
n = len(a) // 4
x, y = struct.unpack(f'{n}f', a), struct.unpack(f'{n}f', b)
num = sum((p - q) ** 2 for p, q in zip(x, y)); den = sum(p * p for p in x)
same = sum(1 for p, q in zip(x, y) if p == q)
print(f'{n} values, {same} identical, rel L2 difference {math.sqrt(num / den) if den else 0:.2e}, max abs {max(abs(p - q) for p, q in zip(x, y)):.2e}')
