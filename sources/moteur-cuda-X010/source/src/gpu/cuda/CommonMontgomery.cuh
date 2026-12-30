#pragma once
#include <stdint.h>
#ifdef COMMON_PADDED_SOS
#include "CrosscoinSosSquare.cuh"
#endif

// Shared exact arithmetic. No coin, sieve, chain type, target, job, or network
// semantics enter this layer. Qualified specialized backends stay available.
namespace CommonPrimeEngine {
__device__ __forceinline__ void add_product96(uint32_t& lo, uint32_t& mid,
    uint32_t& hi, uint32_t x, uint32_t y) {
    // Consume all inputs before assigning outputs, including aliased x/y.
    asm("{ .reg .u32 t0,t1,t2;\n\t"
        "mad.lo.cc.u32 t0, %3, %4, %0;\n\t"
        "madc.hi.cc.u32 t1, %3, %4, %1;\n\t"
        "addc.u32 t2, %2, 0;\n\t"
        "mov.u32 %0,t0; mov.u32 %1,t1; mov.u32 %2,t2;\n\t}"
        : "+r"(lo), "+r"(mid), "+r"(hi) : "r"(x), "r"(y));
}

template<unsigned N>
__device__ __forceinline__ void subtract(uint32_t* a,const uint32_t* n) {
    uint32_t borrow=0;
    #pragma unroll
    for(unsigned i=0;i<N;++i){
        const uint32_t previous=a[i], low=previous-n[i];
        a[i]=low-borrow;borrow=(previous<n[i])|(low<borrow);
    }
}

// Exact352-bit row-oriented REDC. Each even/odd pass adds adjacent64-bit
// Scalar outputs are early-clobber because later products still read a/b.
__device__ __forceinline__ void row_accumulate11_0(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %23, %29, %0;\n\t"
        "madc.hi.cc.u32 %1, %23, %29, %1;\n\t"
        "madc.lo.cc.u32 %2, %24, %29, %2;\n\t"
        "madc.hi.cc.u32 %3, %24, %29, %3;\n\t"
        "madc.lo.cc.u32 %4, %25, %29, %4;\n\t"
        "madc.hi.cc.u32 %5, %25, %29, %5;\n\t"
        "madc.lo.cc.u32 %6, %26, %29, %6;\n\t"
        "madc.hi.cc.u32 %7, %26, %29, %7;\n\t"
        "madc.lo.cc.u32 %8, %27, %29, %8;\n\t"
        "madc.hi.cc.u32 %9, %27, %29, %9;\n\t"
        "madc.lo.cc.u32 %10, %28, %29, %10;\n\t"
        "madc.hi.cc.u32 %11, %28, %29, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.cc.u32 %18, %18, 0;\n\t"
        "addc.cc.u32 %19, %19, 0;\n\t"
        "addc.cc.u32 %20, %20, 0;\n\t"
        "addc.cc.u32 %21, %21, 0;\n\t"
        "addc.u32 %22, %22, 0;\n\t"
        "}"
        : "+&r"(t[0]),"+&r"(t[1]),"+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %22, %27, %0;\n\t"
        "madc.hi.cc.u32 %1, %22, %27, %1;\n\t"
        "madc.lo.cc.u32 %2, %23, %27, %2;\n\t"
        "madc.hi.cc.u32 %3, %23, %27, %3;\n\t"
        "madc.lo.cc.u32 %4, %24, %27, %4;\n\t"
        "madc.hi.cc.u32 %5, %24, %27, %5;\n\t"
        "madc.lo.cc.u32 %6, %25, %27, %6;\n\t"
        "madc.hi.cc.u32 %7, %25, %27, %7;\n\t"
        "madc.lo.cc.u32 %8, %26, %27, %8;\n\t"
        "madc.hi.cc.u32 %9, %26, %27, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.cc.u32 %18, %18, 0;\n\t"
        "addc.cc.u32 %19, %19, 0;\n\t"
        "addc.cc.u32 %20, %20, 0;\n\t"
        "addc.u32 %21, %21, 0;\n\t"
        "}"
        : "+&r"(t[1]),"+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_1(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %22, %28, %0;\n\t"
        "madc.hi.cc.u32 %1, %22, %28, %1;\n\t"
        "madc.lo.cc.u32 %2, %23, %28, %2;\n\t"
        "madc.hi.cc.u32 %3, %23, %28, %3;\n\t"
        "madc.lo.cc.u32 %4, %24, %28, %4;\n\t"
        "madc.hi.cc.u32 %5, %24, %28, %5;\n\t"
        "madc.lo.cc.u32 %6, %25, %28, %6;\n\t"
        "madc.hi.cc.u32 %7, %25, %28, %7;\n\t"
        "madc.lo.cc.u32 %8, %26, %28, %8;\n\t"
        "madc.hi.cc.u32 %9, %26, %28, %9;\n\t"
        "madc.lo.cc.u32 %10, %27, %28, %10;\n\t"
        "madc.hi.cc.u32 %11, %27, %28, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.cc.u32 %18, %18, 0;\n\t"
        "addc.cc.u32 %19, %19, 0;\n\t"
        "addc.cc.u32 %20, %20, 0;\n\t"
        "addc.u32 %21, %21, 0;\n\t"
        "}"
        : "+&r"(t[1]),"+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %21, %26, %0;\n\t"
        "madc.hi.cc.u32 %1, %21, %26, %1;\n\t"
        "madc.lo.cc.u32 %2, %22, %26, %2;\n\t"
        "madc.hi.cc.u32 %3, %22, %26, %3;\n\t"
        "madc.lo.cc.u32 %4, %23, %26, %4;\n\t"
        "madc.hi.cc.u32 %5, %23, %26, %5;\n\t"
        "madc.lo.cc.u32 %6, %24, %26, %6;\n\t"
        "madc.hi.cc.u32 %7, %24, %26, %7;\n\t"
        "madc.lo.cc.u32 %8, %25, %26, %8;\n\t"
        "madc.hi.cc.u32 %9, %25, %26, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.cc.u32 %18, %18, 0;\n\t"
        "addc.cc.u32 %19, %19, 0;\n\t"
        "addc.u32 %20, %20, 0;\n\t"
        "}"
        : "+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_2(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %21, %27, %0;\n\t"
        "madc.hi.cc.u32 %1, %21, %27, %1;\n\t"
        "madc.lo.cc.u32 %2, %22, %27, %2;\n\t"
        "madc.hi.cc.u32 %3, %22, %27, %3;\n\t"
        "madc.lo.cc.u32 %4, %23, %27, %4;\n\t"
        "madc.hi.cc.u32 %5, %23, %27, %5;\n\t"
        "madc.lo.cc.u32 %6, %24, %27, %6;\n\t"
        "madc.hi.cc.u32 %7, %24, %27, %7;\n\t"
        "madc.lo.cc.u32 %8, %25, %27, %8;\n\t"
        "madc.hi.cc.u32 %9, %25, %27, %9;\n\t"
        "madc.lo.cc.u32 %10, %26, %27, %10;\n\t"
        "madc.hi.cc.u32 %11, %26, %27, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.cc.u32 %18, %18, 0;\n\t"
        "addc.cc.u32 %19, %19, 0;\n\t"
        "addc.u32 %20, %20, 0;\n\t"
        "}"
        : "+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %20, %25, %0;\n\t"
        "madc.hi.cc.u32 %1, %20, %25, %1;\n\t"
        "madc.lo.cc.u32 %2, %21, %25, %2;\n\t"
        "madc.hi.cc.u32 %3, %21, %25, %3;\n\t"
        "madc.lo.cc.u32 %4, %22, %25, %4;\n\t"
        "madc.hi.cc.u32 %5, %22, %25, %5;\n\t"
        "madc.lo.cc.u32 %6, %23, %25, %6;\n\t"
        "madc.hi.cc.u32 %7, %23, %25, %7;\n\t"
        "madc.lo.cc.u32 %8, %24, %25, %8;\n\t"
        "madc.hi.cc.u32 %9, %24, %25, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.cc.u32 %18, %18, 0;\n\t"
        "addc.u32 %19, %19, 0;\n\t"
        "}"
        : "+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_3(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %20, %26, %0;\n\t"
        "madc.hi.cc.u32 %1, %20, %26, %1;\n\t"
        "madc.lo.cc.u32 %2, %21, %26, %2;\n\t"
        "madc.hi.cc.u32 %3, %21, %26, %3;\n\t"
        "madc.lo.cc.u32 %4, %22, %26, %4;\n\t"
        "madc.hi.cc.u32 %5, %22, %26, %5;\n\t"
        "madc.lo.cc.u32 %6, %23, %26, %6;\n\t"
        "madc.hi.cc.u32 %7, %23, %26, %7;\n\t"
        "madc.lo.cc.u32 %8, %24, %26, %8;\n\t"
        "madc.hi.cc.u32 %9, %24, %26, %9;\n\t"
        "madc.lo.cc.u32 %10, %25, %26, %10;\n\t"
        "madc.hi.cc.u32 %11, %25, %26, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.cc.u32 %18, %18, 0;\n\t"
        "addc.u32 %19, %19, 0;\n\t"
        "}"
        : "+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %19, %24, %0;\n\t"
        "madc.hi.cc.u32 %1, %19, %24, %1;\n\t"
        "madc.lo.cc.u32 %2, %20, %24, %2;\n\t"
        "madc.hi.cc.u32 %3, %20, %24, %3;\n\t"
        "madc.lo.cc.u32 %4, %21, %24, %4;\n\t"
        "madc.hi.cc.u32 %5, %21, %24, %5;\n\t"
        "madc.lo.cc.u32 %6, %22, %24, %6;\n\t"
        "madc.hi.cc.u32 %7, %22, %24, %7;\n\t"
        "madc.lo.cc.u32 %8, %23, %24, %8;\n\t"
        "madc.hi.cc.u32 %9, %23, %24, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.u32 %18, %18, 0;\n\t"
        "}"
        : "+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_4(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %19, %25, %0;\n\t"
        "madc.hi.cc.u32 %1, %19, %25, %1;\n\t"
        "madc.lo.cc.u32 %2, %20, %25, %2;\n\t"
        "madc.hi.cc.u32 %3, %20, %25, %3;\n\t"
        "madc.lo.cc.u32 %4, %21, %25, %4;\n\t"
        "madc.hi.cc.u32 %5, %21, %25, %5;\n\t"
        "madc.lo.cc.u32 %6, %22, %25, %6;\n\t"
        "madc.hi.cc.u32 %7, %22, %25, %7;\n\t"
        "madc.lo.cc.u32 %8, %23, %25, %8;\n\t"
        "madc.hi.cc.u32 %9, %23, %25, %9;\n\t"
        "madc.lo.cc.u32 %10, %24, %25, %10;\n\t"
        "madc.hi.cc.u32 %11, %24, %25, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.cc.u32 %17, %17, 0;\n\t"
        "addc.u32 %18, %18, 0;\n\t"
        "}"
        : "+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %18, %23, %0;\n\t"
        "madc.hi.cc.u32 %1, %18, %23, %1;\n\t"
        "madc.lo.cc.u32 %2, %19, %23, %2;\n\t"
        "madc.hi.cc.u32 %3, %19, %23, %3;\n\t"
        "madc.lo.cc.u32 %4, %20, %23, %4;\n\t"
        "madc.hi.cc.u32 %5, %20, %23, %5;\n\t"
        "madc.lo.cc.u32 %6, %21, %23, %6;\n\t"
        "madc.hi.cc.u32 %7, %21, %23, %7;\n\t"
        "madc.lo.cc.u32 %8, %22, %23, %8;\n\t"
        "madc.hi.cc.u32 %9, %22, %23, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.u32 %17, %17, 0;\n\t"
        "}"
        : "+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_5(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %18, %24, %0;\n\t"
        "madc.hi.cc.u32 %1, %18, %24, %1;\n\t"
        "madc.lo.cc.u32 %2, %19, %24, %2;\n\t"
        "madc.hi.cc.u32 %3, %19, %24, %3;\n\t"
        "madc.lo.cc.u32 %4, %20, %24, %4;\n\t"
        "madc.hi.cc.u32 %5, %20, %24, %5;\n\t"
        "madc.lo.cc.u32 %6, %21, %24, %6;\n\t"
        "madc.hi.cc.u32 %7, %21, %24, %7;\n\t"
        "madc.lo.cc.u32 %8, %22, %24, %8;\n\t"
        "madc.hi.cc.u32 %9, %22, %24, %9;\n\t"
        "madc.lo.cc.u32 %10, %23, %24, %10;\n\t"
        "madc.hi.cc.u32 %11, %23, %24, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.cc.u32 %16, %16, 0;\n\t"
        "addc.u32 %17, %17, 0;\n\t"
        "}"
        : "+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %17, %22, %0;\n\t"
        "madc.hi.cc.u32 %1, %17, %22, %1;\n\t"
        "madc.lo.cc.u32 %2, %18, %22, %2;\n\t"
        "madc.hi.cc.u32 %3, %18, %22, %3;\n\t"
        "madc.lo.cc.u32 %4, %19, %22, %4;\n\t"
        "madc.hi.cc.u32 %5, %19, %22, %5;\n\t"
        "madc.lo.cc.u32 %6, %20, %22, %6;\n\t"
        "madc.hi.cc.u32 %7, %20, %22, %7;\n\t"
        "madc.lo.cc.u32 %8, %21, %22, %8;\n\t"
        "madc.hi.cc.u32 %9, %21, %22, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.u32 %16, %16, 0;\n\t"
        "}"
        : "+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_6(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %17, %23, %0;\n\t"
        "madc.hi.cc.u32 %1, %17, %23, %1;\n\t"
        "madc.lo.cc.u32 %2, %18, %23, %2;\n\t"
        "madc.hi.cc.u32 %3, %18, %23, %3;\n\t"
        "madc.lo.cc.u32 %4, %19, %23, %4;\n\t"
        "madc.hi.cc.u32 %5, %19, %23, %5;\n\t"
        "madc.lo.cc.u32 %6, %20, %23, %6;\n\t"
        "madc.hi.cc.u32 %7, %20, %23, %7;\n\t"
        "madc.lo.cc.u32 %8, %21, %23, %8;\n\t"
        "madc.hi.cc.u32 %9, %21, %23, %9;\n\t"
        "madc.lo.cc.u32 %10, %22, %23, %10;\n\t"
        "madc.hi.cc.u32 %11, %22, %23, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.cc.u32 %15, %15, 0;\n\t"
        "addc.u32 %16, %16, 0;\n\t"
        "}"
        : "+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %16, %21, %0;\n\t"
        "madc.hi.cc.u32 %1, %16, %21, %1;\n\t"
        "madc.lo.cc.u32 %2, %17, %21, %2;\n\t"
        "madc.hi.cc.u32 %3, %17, %21, %3;\n\t"
        "madc.lo.cc.u32 %4, %18, %21, %4;\n\t"
        "madc.hi.cc.u32 %5, %18, %21, %5;\n\t"
        "madc.lo.cc.u32 %6, %19, %21, %6;\n\t"
        "madc.hi.cc.u32 %7, %19, %21, %7;\n\t"
        "madc.lo.cc.u32 %8, %20, %21, %8;\n\t"
        "madc.hi.cc.u32 %9, %20, %21, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.u32 %15, %15, 0;\n\t"
        "}"
        : "+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_7(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %16, %22, %0;\n\t"
        "madc.hi.cc.u32 %1, %16, %22, %1;\n\t"
        "madc.lo.cc.u32 %2, %17, %22, %2;\n\t"
        "madc.hi.cc.u32 %3, %17, %22, %3;\n\t"
        "madc.lo.cc.u32 %4, %18, %22, %4;\n\t"
        "madc.hi.cc.u32 %5, %18, %22, %5;\n\t"
        "madc.lo.cc.u32 %6, %19, %22, %6;\n\t"
        "madc.hi.cc.u32 %7, %19, %22, %7;\n\t"
        "madc.lo.cc.u32 %8, %20, %22, %8;\n\t"
        "madc.hi.cc.u32 %9, %20, %22, %9;\n\t"
        "madc.lo.cc.u32 %10, %21, %22, %10;\n\t"
        "madc.hi.cc.u32 %11, %21, %22, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.cc.u32 %14, %14, 0;\n\t"
        "addc.u32 %15, %15, 0;\n\t"
        "}"
        : "+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %15, %20, %0;\n\t"
        "madc.hi.cc.u32 %1, %15, %20, %1;\n\t"
        "madc.lo.cc.u32 %2, %16, %20, %2;\n\t"
        "madc.hi.cc.u32 %3, %16, %20, %3;\n\t"
        "madc.lo.cc.u32 %4, %17, %20, %4;\n\t"
        "madc.hi.cc.u32 %5, %17, %20, %5;\n\t"
        "madc.lo.cc.u32 %6, %18, %20, %6;\n\t"
        "madc.hi.cc.u32 %7, %18, %20, %7;\n\t"
        "madc.lo.cc.u32 %8, %19, %20, %8;\n\t"
        "madc.hi.cc.u32 %9, %19, %20, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.u32 %14, %14, 0;\n\t"
        "}"
        : "+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_8(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %15, %21, %0;\n\t"
        "madc.hi.cc.u32 %1, %15, %21, %1;\n\t"
        "madc.lo.cc.u32 %2, %16, %21, %2;\n\t"
        "madc.hi.cc.u32 %3, %16, %21, %3;\n\t"
        "madc.lo.cc.u32 %4, %17, %21, %4;\n\t"
        "madc.hi.cc.u32 %5, %17, %21, %5;\n\t"
        "madc.lo.cc.u32 %6, %18, %21, %6;\n\t"
        "madc.hi.cc.u32 %7, %18, %21, %7;\n\t"
        "madc.lo.cc.u32 %8, %19, %21, %8;\n\t"
        "madc.hi.cc.u32 %9, %19, %21, %9;\n\t"
        "madc.lo.cc.u32 %10, %20, %21, %10;\n\t"
        "madc.hi.cc.u32 %11, %20, %21, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.u32 %14, %14, 0;\n\t"
        "}"
        : "+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %14, %19, %0;\n\t"
        "madc.hi.cc.u32 %1, %14, %19, %1;\n\t"
        "madc.lo.cc.u32 %2, %15, %19, %2;\n\t"
        "madc.hi.cc.u32 %3, %15, %19, %3;\n\t"
        "madc.lo.cc.u32 %4, %16, %19, %4;\n\t"
        "madc.hi.cc.u32 %5, %16, %19, %5;\n\t"
        "madc.lo.cc.u32 %6, %17, %19, %6;\n\t"
        "madc.hi.cc.u32 %7, %17, %19, %7;\n\t"
        "madc.lo.cc.u32 %8, %18, %19, %8;\n\t"
        "madc.hi.cc.u32 %9, %18, %19, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.u32 %13, %13, 0;\n\t"
        "}"
        : "+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_9(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %14, %20, %0;\n\t"
        "madc.hi.cc.u32 %1, %14, %20, %1;\n\t"
        "madc.lo.cc.u32 %2, %15, %20, %2;\n\t"
        "madc.hi.cc.u32 %3, %15, %20, %3;\n\t"
        "madc.lo.cc.u32 %4, %16, %20, %4;\n\t"
        "madc.hi.cc.u32 %5, %16, %20, %5;\n\t"
        "madc.lo.cc.u32 %6, %17, %20, %6;\n\t"
        "madc.hi.cc.u32 %7, %17, %20, %7;\n\t"
        "madc.lo.cc.u32 %8, %18, %20, %8;\n\t"
        "madc.hi.cc.u32 %9, %18, %20, %9;\n\t"
        "madc.lo.cc.u32 %10, %19, %20, %10;\n\t"
        "madc.hi.cc.u32 %11, %19, %20, %11;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.u32 %13, %13, 0;\n\t"
        "}"
        : "+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %13, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %13, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %14, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %14, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %15, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %15, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %16, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %16, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %17, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %17, %18, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.u32 %12, %12, 0;\n\t"
        "}"
        : "+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_accumulate11_10(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %13, %19, %0;\n\t"
        "madc.hi.cc.u32 %1, %13, %19, %1;\n\t"
        "madc.lo.cc.u32 %2, %14, %19, %2;\n\t"
        "madc.hi.cc.u32 %3, %14, %19, %3;\n\t"
        "madc.lo.cc.u32 %4, %15, %19, %4;\n\t"
        "madc.hi.cc.u32 %5, %15, %19, %5;\n\t"
        "madc.lo.cc.u32 %6, %16, %19, %6;\n\t"
        "madc.hi.cc.u32 %7, %16, %19, %7;\n\t"
        "madc.lo.cc.u32 %8, %17, %19, %8;\n\t"
        "madc.hi.cc.u32 %9, %17, %19, %9;\n\t"
        "madc.lo.cc.u32 %10, %18, %19, %10;\n\t"
        "madc.hi.cc.u32 %11, %18, %19, %11;\n\t"
        "addc.u32 %12, %12, 0;\n\t"
        "}"
        : "+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %17, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %17, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %17, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %17, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %17, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %17, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %17, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %17, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %17, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %17, %9;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.u32 %11, %11, 0;\n\t"
        "}"
        : "+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21]),"+&r"(t[22])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
// Product row I obeys T=A*(B mod 2^(32*(I+1))) < R*2^(32*(I+1)).
// Each nonnegative parity pass is below that bound; carry beyond limb I+11
// is ZERO. Reduction retains its full carry propagation.
__device__ __forceinline__ void row_product11_0(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[0]),"+&r"(t[1]),"+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[1]),"+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_1(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[1]),"+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_2(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[2]),"+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_3(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[3]),"+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_4(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[4]),"+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_5(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[5]),"+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_6(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[6]),"+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_7(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[7]),"+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_8(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[8]),"+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_9(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[9]),"+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void row_product11_10(uint32_t* t,const uint32_t* a,uint32_t b){
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %12, %18, %0;\n\t"
        "madc.hi.cc.u32 %1, %12, %18, %1;\n\t"
        "madc.lo.cc.u32 %2, %13, %18, %2;\n\t"
        "madc.hi.cc.u32 %3, %13, %18, %3;\n\t"
        "madc.lo.cc.u32 %4, %14, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %14, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %16, %18, %8;\n\t"
        "madc.hi.cc.u32 %9, %16, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %18, %10;\n\t"
        "madc.hi.u32 %11, %17, %18, %11;\n\t"
        "}"
        : "+&r"(t[10]),"+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21])
        : "r"(a[0]),"r"(a[2]),"r"(a[4]),"r"(a[6]),"r"(a[8]),"r"(a[10]),"r"(b));
    asm("{\n\t"
        "mad.lo.cc.u32 %0, %11, %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %11, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %12, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %14, %16, %7;\n\t"
        "madc.lo.cc.u32 %8, %15, %16, %8;\n\t"
        "madc.hi.cc.u32 %9, %15, %16, %9;\n\t"
        "addc.u32 %10, %10, 0;\n\t"
        "}"
        : "+&r"(t[11]),"+&r"(t[12]),"+&r"(t[13]),"+&r"(t[14]),"+&r"(t[15]),"+&r"(t[16]),"+&r"(t[17]),"+&r"(t[18]),"+&r"(t[19]),"+&r"(t[20]),"+&r"(t[21])
        : "r"(a[1]),"r"(a[3]),"r"(a[5]),"r"(a[7]),"r"(a[9]),"r"(b));
}
__device__ __forceinline__ void square_row32_11(uint32_t* a,const uint32_t* n,uint32_t inverse){
    uint32_t t[23]={0};
#if COMMON_ROW_SQUARE == 2
    row_product11_0(t,a,a[0]);
    row_product11_1(t,a,a[1]);
    row_product11_2(t,a,a[2]);
    row_product11_3(t,a,a[3]);
    row_product11_4(t,a,a[4]);
    row_product11_5(t,a,a[5]);
    row_product11_6(t,a,a[6]);
    row_product11_7(t,a,a[7]);
    row_product11_8(t,a,a[8]);
    row_product11_9(t,a,a[9]);
    row_product11_10(t,a,a[10]);
#else
    row_accumulate11_0(t,a,a[0]);
    row_accumulate11_1(t,a,a[1]);
    row_accumulate11_2(t,a,a[2]);
    row_accumulate11_3(t,a,a[3]);
    row_accumulate11_4(t,a,a[4]);
    row_accumulate11_5(t,a,a[5]);
    row_accumulate11_6(t,a,a[6]);
    row_accumulate11_7(t,a,a[7]);
    row_accumulate11_8(t,a,a[8]);
    row_accumulate11_9(t,a,a[9]);
    row_accumulate11_10(t,a,a[10]);
#endif
    {const uint32_t q=t[0]*inverse;row_accumulate11_0(t,n,q);}
    {const uint32_t q=t[1]*inverse;row_accumulate11_1(t,n,q);}
    {const uint32_t q=t[2]*inverse;row_accumulate11_2(t,n,q);}
    {const uint32_t q=t[3]*inverse;row_accumulate11_3(t,n,q);}
    {const uint32_t q=t[4]*inverse;row_accumulate11_4(t,n,q);}
    {const uint32_t q=t[5]*inverse;row_accumulate11_5(t,n,q);}
    {const uint32_t q=t[6]*inverse;row_accumulate11_6(t,n,q);}
    {const uint32_t q=t[7]*inverse;row_accumulate11_7(t,n,q);}
    {const uint32_t q=t[8]*inverse;row_accumulate11_8(t,n,q);}
    {const uint32_t q=t[9]*inverse;row_accumulate11_9(t,n,q);}
    {const uint32_t q=t[10]*inverse;row_accumulate11_10(t,n,q);}
    #pragma unroll
    for(unsigned i=0;i<11;++i)a[i]=t[11+i];
    if(t[22])subtract<11>(a,n);
}

// R=2^(32N), odd modulus 1<n<R, inverse=-n[0]^-1 modulo2^32.
// Accepts every 0<=a<R. Preserves the reference's redundant representation:
// REDC(a²) with one n subtracted iff its extra radix limb is nonzero.
// Each column has at most 2N+1 products; N<=64 => accumulator <2^72.
template<unsigned N>
__device__ __forceinline__ void square(uint32_t* a,const uint32_t* n,uint32_t inverse) {
#ifdef COMMON_PADDED_SOS
    if constexpr(N==12||N==26){CrosscoinSos::SymmetricSos<N>::square(a,a,n,inverse);return;}
#endif
#ifdef COMMON_ROW_SQUARE
    if constexpr(N==11){square_row32_11(a,n,inverse);return;}
#endif
    static_assert(N>0&&N<=64,"Exact accumulator bound");
    uint32_t q[N],lo=0,mid=0,hi=0;
    #pragma unroll
    for(unsigned column=0;column<2*N;++column){
        #pragma unroll
        for(unsigned i=0;i<N;++i){
            if(column>=i&&column-i<N)add_product96(lo,mid,hi,a[i],a[column-i]);
        }
        #pragma unroll
        for(unsigned i=0;i<N;++i){
            if(i<column&&column>=i&&column-i<N)add_product96(lo,mid,hi,q[i],n[column-i]);
        }
        if(column<N){q[column]=lo*inverse;add_product96(lo,mid,hi,q[column],n[0]);}
        else a[column-N]=lo;
        // The overwritten a[column-N] cannot appear in any later product.
        lo=mid;mid=hi;hi=0;
    }
    if(lo)subtract<N>(a,n);
}

template<unsigned N>
__device__ __forceinline__ bool greater_equal(const uint32_t* a,const uint32_t* b) {
    #pragma unroll
    for(int i=N-1;i>=0;--i){if(a[i]!=b[i])return a[i]>b[i];}
    return true;
}

template<unsigned N>
__device__ __forceinline__ void canonicalize(uint32_t* a,const uint32_t* n) {
    // Valid only for a<2n. This holds after REDC of canonical operands.
    if(greater_equal<N>(a,n))subtract<N>(a,n);
}

template<unsigned N>
__device__ __forceinline__ void double_mod(uint32_t* a,const uint32_t* n) {
    // a<n is required; an overflowed radix carry implies 2a>=n.
    uint32_t carry=0;
    #pragma unroll
    for(unsigned i=0;i<N;++i){uint32_t v=a[i];a[i]=(v<<1)|carry;carry=v>>31;}
    if(carry||greater_equal<N>(a,n))subtract<N>(a,n);
}

template<unsigned N>
__device__ __forceinline__ void multiply(uint32_t* a,const uint32_t* b,const uint32_t* n,uint32_t inverse) {
    uint32_t q[N],lo=0,mid=0,hi=0;
    #pragma unroll
    for(unsigned column=0;column<2*N;++column){
        #pragma unroll
        for(unsigned i=0;i<N;++i){
            if(column>=i&&column-i<N)add_product96(lo,mid,hi,a[i],b[column-i]);
        }
        #pragma unroll
        for(unsigned i=0;i<N;++i){
            if(i<column&&column>=i&&column-i<N)add_product96(lo,mid,hi,q[i],n[column-i]);
        }
        if(column<N){q[column]=lo*inverse;add_product96(lo,mid,hi,q[column],n[0]);}
        else a[column-N]=lo;
        lo=mid;mid=hi;hi=0;
    }
    if(lo)subtract<N>(a,n);
}

enum class FermatStatus : uint32_t { Composite=0, Probable=1, Unsupported=2 };

template<unsigned N>
__device__ __forceinline__ uint32_t select_register_limb(const uint32_t* n,unsigned index){
    uint32_t selected=0;
    #pragma unroll
    for(unsigned i=0;i<N;++i){
        // Explicit scalar selection prevents reconstruction as an addressable
        // limb array. Called only once per32 exponent bits, not per square.
        asm("{ .reg .pred p; setp.eq.u32 p,%2,%3; selp.b32 %0,%1,%0,p; }"
            : "+r"(selected) : "r"(n[i]),"r"(index),"r"(i));
    }
    return selected;
}

// Generic, independent correctness-first base-2 backend. No coin-specific
// modulus construction or sieve assumption. Unsupported never means composite.
// The residue is returned for independent exact differential verification.
// Cross-coin X001: transfer R294's exact bounded-window exponent schedule.
// This is opt-in; unchanged callers retain the original complete path. Unlike
// Riecoin's Euler exponent, this shared function evaluates the full n-1.
// If h=radix_bits-bit_length(n) and 2^(w+1)<=h, a shifted accumulator
// stays below 2^(2^w)*n. Its next REDC square is <2*n, with no truncation.
// No primality or coin-specific exclusion is assumed by this invariant.
__device__ __forceinline__ unsigned base2_window_width(unsigned headroom) {
    unsigned width=0;
    for(unsigned w=1;w<=6;++w)if(headroom>=(1u<<(w+1)))width=w;
    return width;
}

template<unsigned N>
__device__ __forceinline__ void bounded_left_shift(uint32_t* a,unsigned shift) {
    // width<=6 implies shift<=63. Descending stores preserve aliasing.
    const unsigned low=shift&31u;
    if(shift<32){
        #pragma unroll
        for(int i=N-1;i>=1;--i)a[i]=__funnelshift_l(a[i-1],a[i],low);
        a[0]<<=low;
    }else{
        #pragma unroll
        for(int i=N-1;i>=2;--i)a[i]=__funnelshift_l(a[i-2],a[i-1],low);
        if constexpr(N>1)a[1]=a[0]<<low;
        a[0]=0;
    }
}

template<unsigned N>
__device__ __forceinline__ FermatStatus windowed_base2(
    const uint32_t* n,uint32_t* residue,unsigned top,unsigned width) {
    uint32_t inverse=1;
    #pragma unroll
    for(unsigned i=0;i<5;++i)inverse*=2u-n[0]*inverse;
    inverse=0u-inverse;
    // Exact Montgomery one; skip only powers already known to be below n.
    #pragma unroll
    for(unsigned i=0;i<N;++i)residue[i]=i==top/32?(1u<<(top%32)):0;
    for(unsigned bit=top;bit<32*N;++bit)double_mod<N>(residue,n);
    unsigned remaining=top+1;
    bool first=true;
    while(remaining){
        const unsigned take=remaining<width?remaining:width;
        if(!first)for(unsigned i=0;i<take;++i)square<N>(residue,n,inverse);
        const unsigned low=remaining-take,offset=low&31u;
        unsigned value=select_register_limb<N>(n,low/32)>>offset;
        if(offset+take>32)value|=select_register_limb<N>(n,low/32+1)<<(32-offset);
        value&=(1u<<take)-1u;
        if(low==0)value&=~1u; // Odd n: n-1 differs only in its lowest bit.
        bounded_left_shift<N>(residue,value);
        remaining-=take;first=false;
    }
    uint32_t one[N];
    #pragma unroll
    for(unsigned i=0;i<N;++i)one[i]=i==0;
    multiply<N>(residue,one,n,inverse);canonicalize<N>(residue,n);
    uint32_t difference=residue[0]^1u;
    #pragma unroll
    for(unsigned i=1;i<N;++i)difference|=residue[i];
    return difference?FermatStatus::Composite:FermatStatus::Probable;
}

#ifdef COMMON_WINDOWED_BASE2
static constexpr bool kWindowedBase2Default=true;
#else
static constexpr bool kWindowedBase2Default=false;
#endif

template<unsigned N, bool LeadingPowerInit=false, bool RedundantRange=false, bool UnreducedDouble=false, bool StaticModulusSelection=false, bool RegisterExponent=false, bool WindowedPower=kWindowedBase2Default>
__device__ __forceinline__ FermatStatus fermat_base2(const uint32_t* n,uint32_t* residue) {
#ifdef COMMON_PADDED_SOS
    if constexpr(N==11||N==24){
        // New radix is a complete arithmetic-domain change, not extra zero
        // storage around an old-radix REDC. Initialization/conversion use Pad.
        constexpr unsigned Pad=N==11?12:26;
        uint32_t extended[Pad]={},normal[Pad]={};
        #pragma unroll
        for(unsigned i=0;i<N;++i)extended[i]=n[i];
        const auto status=fermat_base2<Pad,LeadingPowerInit,RedundantRange,
            UnreducedDouble,StaticModulusSelection,RegisterExponent,WindowedPower>(extended,normal);
        #pragma unroll
        for(unsigned i=N;i<Pad;++i)if(status!=FermatStatus::Unsupported&&normal[i])return FermatStatus::Unsupported;
        #pragma unroll
        for(unsigned i=0;i<N;++i)residue[i]=normal[i];
        return status;
    }
#endif
    int high=N-1,top=-1;
    if constexpr(RegisterExponent){
        high=-1;
        #pragma unroll
        for(unsigned i=0;i<N;++i){if(n[i]){high=i;top=32*i+31-__clz(n[i]);}}
    }else {
        while(high>=0&&!n[high])--high;
        if(high>=0)top=32*high+31-__clz(n[high]);
    }
    if(high<0||!(n[0]&1u)||(high==0&&n[0]<=1))return FermatStatus::Unsupported;
    if constexpr(WindowedPower){
        const unsigned width=base2_window_width(32*N-unsigned(top+1));
        if(width)return windowed_base2<N>(n,residue,unsigned(top),width);
    }
    uint32_t inverse=1;
    #pragma unroll
    for(unsigned i=0;i<5;++i)inverse*=2u-n[0]*inverse;
    inverse=0u-inverse;
    uint32_t one[N];
    #pragma unroll
    for(unsigned i=0;i<N;++i){residue[i]=i==0;one[i]=i==0;}
    // With n<R/4 and a<2n, REDC(a*a)<a*a/R+n<2n. Thus an
    // intermediate canonicalization is unnecessary. Doubling modulo 2n
    // preserves both the residue modulo n and the invariant a<2n.
    // Shapes without two slack bits retain the complete canonical path.
    const bool redundant=RedundantRange && !(n[N-1]&0xc0000000u);
    // Stronger slack: n<R/16 allows the intervening doubling to remain
    // unreduced (<4n). The following REDC square repairs its magnitude for
    // free: (4n)^2/R+n<2n. No additional modular reduction is required.
    const bool delayed=UnreducedDouble && redundant && !(n[N-1]&0xf0000000u);
    uint32_t twice[N];uint32_t carry=0;
    if(redundant){
        #pragma unroll
        for(unsigned i=0;i<N;++i){const uint32_t v=n[i];twice[i]=(v<<1)|carry;carry=v>>31;}
    }
    // Exact skipped prefix: every doubling up to 2^floor(log2(n)) is
    // unreduced because that power is < odd n. Construct it directly.
    // The baseline stays selectable; qualification must compare both paths.
    if constexpr(LeadingPowerInit) {
        #pragma unroll
        for(unsigned i=0;i<N;++i)residue[i]=(i==unsigned(top/32))?(1u<<(top%32)):0;
        for(unsigned i=unsigned(top);i<32*N;++i)double_mod<N>(residue,n);
    } else {
        for(unsigned i=0;i<32*N;++i)double_mod<N>(residue,n);
    }
    // A conditional pointer can force both otherwise static limb arrays into
    // local memory. Partial evaluation keeps their identities explicit without
    // changing the dynamic range guard or the arithmetic operation selected.
    if constexpr(StaticModulusSelection){
        if(redundant)double_mod<N>(residue,twice);else double_mod<N>(residue,n);
    }else double_mod<N>(residue,redundant?twice:n);
    uint32_t exponent_word=0;
    if constexpr(RegisterExponent)exponent_word=select_register_limb<N>(n,unsigned(top)/32);
    for(int bit=top-1;bit>=0;--bit){
        square<N>(residue,n,inverse);
        if(!redundant)canonicalize<N>(residue,n);
        // n is odd, so n-1 only clears its low bit.
        bool exponent_bit;
        if constexpr(RegisterExponent){
            if((bit&31)==31)exponent_word=select_register_limb<N>(n,unsigned(bit)/32);
            exponent_bit=(exponent_word>>(bit&31))&1u;
        }else exponent_bit=(n[bit/32]>>(bit%32))&1u;
        if(bit>0&&exponent_bit){
            if(delayed){
                uint32_t c=0;
                #pragma unroll
                for(unsigned i=0;i<N;++i){const uint32_t v=residue[i];residue[i]=(v<<1)|c;c=v>>31;}
            }else {
                if constexpr(StaticModulusSelection){
                    if(redundant)double_mod<N>(residue,twice);else double_mod<N>(residue,n);
                }else double_mod<N>(residue,redundant?twice:n);
            }
        }
    }
    multiply<N>(residue,one,n,inverse);canonicalize<N>(residue,n);
    uint32_t difference=residue[0]^1u;
    #pragma unroll
    for(unsigned i=1;i<N;++i)difference|=residue[i];
    return difference?FermatStatus::Composite:FermatStatus::Probable;
}
}
