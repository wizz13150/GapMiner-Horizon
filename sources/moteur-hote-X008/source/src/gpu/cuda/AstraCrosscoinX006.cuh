#pragma once
// X006: exact Riecoin SoS/window operators, adapted to Gapcoin Euler-Jacobi.
// Default runtime stays reference. No change to descriptor order or coverage.
#define COMMON_PADDED_SOS 1
#include "CommonMontgomery.cuh"
#undef COMMON_PADDED_SOS
namespace astra_x006 {
__device__ unsigned fault=0;
__device__ __forceinline__ unsigned euler_normal(const unsigned* input,unsigned* output){
    constexpr unsigned N=26;unsigned n[N]={},r[N]={};int top=-1;
    #pragma unroll
    for(unsigned j=0;j<24;++j){n[j]=input[j];if(n[j])top=32*j+31-__clz(n[j]);}
    if(top<1||!(n[0]&1u)){return 2;}
    using namespace CommonPrimeEngine;
    const unsigned width=base2_window_width(832-unsigned(top+1));
    if(!width){return 2;}
    unsigned inverse=1;
    #pragma unroll
    for(unsigned k=0;k<5;++k)inverse*=2u-n[0]*inverse;
    inverse=0u-inverse;
    #pragma unroll
    for(unsigned j=0;j<N;++j)r[j]=j==unsigned(top)/32?1u<<(top%32):0;
    for(unsigned bit=top;bit<832;++bit)double_mod<N>(r,n);
    // For odd n, (n-1)/2 equals n>>1. Read those bits, not Fermat n-1.
    unsigned remaining=unsigned(top);bool first=true;
    while(remaining){
        unsigned take=remaining<width?remaining:width;
        if(!first)for(unsigned k=0;k<take;++k)square<N>(r,n,inverse);
        const unsigned low=remaining-take+1,offset=low&31u;
        unsigned digit=select_register_limb<N>(n,low/32)>>offset;
        if(offset+take>32)digit|=select_register_limb<N>(n,low/32+1)<<(32-offset);
        digit&=(1u<<take)-1u;bounded_left_shift<N>(r,digit);
        remaining-=take;first=false;
    }
    unsigned one[N]={};one[0]=1;multiply<N>(r,one,n,inverse);canonicalize<N>(r,n);
    // Complete normal residue is required even for composites.
    if(r[24]||r[25]){return 2;}
    const bool positive=(n[0]&7u)==1u||(n[0]&7u)==7u;unsigned diff=0;
    #pragma unroll
    for(unsigned j=0;j<24;++j){output[j]=r[j];const unsigned expected=positive?(j==0?1u:0u):(j==0?n[j]-1u:n[j]);diff|=r[j]^expected;}
    return diff?0:1;
}

__device__ __forceinline__ bool descriptor_euler768(const unsigned* base,const unsigned* step,unsigned row,unsigned offset){
 unsigned n[24],normal[24];unsigned long long carry=offset;
 #pragma unroll
 for(unsigned i=0;i<24;++i){unsigned long long v=static_cast<unsigned long long>(step[i])*row+base[i]+carry;n[i]=unsigned(v);carry=v>>32;}
 // Match the qualified full-width S512 route. An invalid domain is a batch
 // failure, never a composite verdict that could fabricate an empty gap.
 if(carry||!(n[23]&0x80000000u)||!(n[0]&1u)){atomicExch(&fault,1u);return false;}
 const unsigned status=euler_normal(n,normal);if(status==2u)atomicExch(&fault,1u);
 return status==1u;
}
}
