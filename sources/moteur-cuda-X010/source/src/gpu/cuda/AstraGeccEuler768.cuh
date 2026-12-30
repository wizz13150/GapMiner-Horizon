#pragma once
#include "AstraGeccMont768.cuh"

namespace astra_gecc {
__device__ __forceinline__ uint32_t word768(const uint32_t* a, int word) {
  uint32_t result=0;
  #pragma unroll
  for(int i=0;i<24;++i) if(i==word) result=a[i];
  return result;
}

__device__ __forceinline__ void double768(uint32_t* a, const uint32_t* n) {
  uint32_t difference[24]; uint64_t carry=0,borrow=0;
  #pragma unroll
  for(int i=0;i<24;++i) { uint64_t v=uint64_t(a[i])*2+carry; a[i]=uint32_t(v); carry=v>>32; }
  #pragma unroll
  for(int i=0;i<24;++i) {
    uint64_t sub=uint64_t(n[i])+borrow;
    difference[i]=uint32_t(uint64_t(a[i])-sub);
    borrow=uint64_t(a[i])<sub;
  }
  bool subtract=carry!=0 || borrow==0;
  #pragma unroll
  for(int i=0;i<24;++i) if(subtract) a[i]=difference[i];
}

// First integration retains the full, differential-tested binary chain.
// It does not skip candidates, alter interval accounting, or defer work to CPU.
__device__ __forceinline__ void euler768(uint32_t* result,const uint32_t* n,uint32_t inv) {
  uint32_t one[24];
  uint64_t carry=1;
  #pragma unroll
  for(int i=0;i<24;++i) {
    uint64_t v=uint64_t(~n[i])+carry;
    result[i]=uint32_t(v);carry=v>>32;
    one[i]=(i==0?1u:0u);
  }
  // Caller selects the full-width Golden bucket, so R-n is canonical R mod n.
  #pragma nounroll
  for(int word=23;word>=0;--word) {
    uint32_t bits=word768(n,word);
    #pragma nounroll
    for(int bit=31;bit>=(word==0?1:0);--bit) {
      mont768(result,result,result,n,inv);
      if((bits>>bit)&1u) double768(result,n);
    }
  }
  mont768(result,result,one,n,inv);
}

__device__ __forceinline__ bool descriptor_euler768(const uint32_t* base,
    const uint32_t* step,uint32_t row,uint32_t offset) {
  uint32_t n[24],residue[24];uint64_t carry=offset;
  #pragma unroll
  for(int i=0;i<24;++i) {
    uint64_t v=uint64_t(step[i])*row+base[i]+carry;
    n[i]=uint32_t(v);carry=v>>32;
  }
  uint32_t inverse=1;
  #pragma unroll
  for(int i=0;i<5;++i) inverse*=2u-n[0]*inverse;
  euler768(residue,n,0u-inverse);
  const bool plus=(n[0]&7u)==1u || (n[0]&7u)==7u;
  uint32_t difference=0;
  #pragma unroll
  for(int i=0;i<24;++i) {
    const uint32_t expected=plus?(i==0?1u:0u):(i==0?n[0]-1u:n[i]);
    difference|=residue[i]^expected;
  }
  return difference==0;
}
}
