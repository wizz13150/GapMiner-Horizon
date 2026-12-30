# Third-party notices

This isolated benchmark is GPL-3.0-or-later project code. Its custom arithmetic
was independently written from the mathematical descriptions and implementation
ideas in these MIT-licensed primary sources:

- ICICLE v1.10.1, commit `a1dc0539ce25e4e361464a7dfeaf18255393a5c5`,
  `icicle/primitives/field.cuh` (`multiply_raw_device`,
  `multiply_msb_raw_device`, and `reduce`), from
  <https://github.com/ingonyama-zk/icicle/tree/a1dc0539ce25e4e361464a7dfeaf18255393a5c5>.
  Copyright (c) 2023 Ingonyama.
- Ingonyama `modular_multiplication`, commit
  `b6872e611961ef3a3e42f8903b0834a9c0b6f99c`, especially
  `domb_barrett_mp.py`, from
  <https://github.com/ingonyama-zk/modular_multiplication/tree/b6872e611961ef3a3e42f8903b0834a9c0b6f99c>.
  Copyright (c) 2022 ingonyama-zk.
- NVIDIA CGBN, repository commit
  `114601b07ae8c3e4d46b250208ea8d9def7a12f0`, used unchanged through its
  public headers for the control lane, from
  <https://github.com/NVlabs/CGBN/tree/114601b07ae8c3e4d46b250208ea8d9def7a12f0>.
  Copyright (c) 2015, NVIDIA CORPORATION.

The source licenses follow.

> MIT License
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

The benchmark links GMP from the separately installed project dependency. Its
LGPL/GPL notices and corresponding-source obligations remain authoritative for
that component; this project is GPL-3.0-or-later.
