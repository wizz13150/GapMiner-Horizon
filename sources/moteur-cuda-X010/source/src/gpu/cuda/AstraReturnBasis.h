#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define ASTRA_BASIS_HD __host__ __device__ __forceinline__
#else
#define ASTRA_BASIS_HD inline
#endif
// Lattice x = step*y (mod p), strip 0 <= x < width.
// Franke-Kleinjung, Continued Fractions and Lattice Sieving, Props.1-2.
// Vectors (-left,negative_rows),(right,positive_rows); no exponent arithmetic.
struct AstraReturnBasis {
  uint32_t step, left, right, negative_rows, positive_rows;
};
ASTRA_BASIS_HD AstraReturnBasis astra_return_basis(
    uint32_t p,uint32_t step,uint32_t width) {
  AstraReturnBasis z{};
  if(width<2u || p<=width || step==0u || step>=p) return z;
  uint64_t left=p,right=step,negative_rows=0,positive_rows=1;
  while(left>=width && right>=width) {
    if(left>right) {
      const uint64_t q=left/right;
      left-=q*right;negative_rows+=q*positive_rows;
    } else {
      const uint64_t q=right/left;
      right-=q*left;positive_rows+=q*negative_rows;
    }
    if(left==0 || right==0) return z;
  }
  if(left>=width) {
    const uint64_t q=(left-width)/right+1;
    left-=q*right;negative_rows+=q*positive_rows;
  } else if(right>=width) {
    const uint64_t q=(right-width)/left+1;
    right-=q*left;positive_rows+=q*negative_rows;
  }
  if(left==0 || right==0 || left>=width || right>=width ||
      left+right<width || negative_rows==0 || positive_rows==0 ||
      negative_rows>UINT32_MAX || positive_rows>UINT32_MAX ||
      left*positive_rows+right*negative_rows!=p ||
      (uint64_t(step)*negative_rows)%p!=p-left ||
      (uint64_t(step)*positive_rows)%p!=right) return z;
  z.step=step;z.left=uint32_t(left);z.right=uint32_t(right);
  z.negative_rows=uint32_t(negative_rows);
  z.positive_rows=uint32_t(positive_rows);
  return z;
}
ASTRA_BASIS_HD uint32_t astra_return_next(
    const AstraReturnBasis& b,uint32_t width,uint32_t& residue) {
  if(residue>=b.left){residue-=b.left;return b.negative_rows;}
  if(residue<width-b.right){residue+=b.right;return b.positive_rows;}
  residue=residue+b.right-b.left;
  return b.negative_rows+b.positive_rows;
}
#undef ASTRA_BASIS_HD
