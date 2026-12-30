// X049: exact inverse progression sieve plus X048 GPU-native admission.
// A discarded row is Skipped, never Empty.
// X053: optional deeper exact marking AFTER the unchanged 50k admission score.
inline bool mithril_selected_deep_sieve_enabled(){
 static const bool enabled=[](){
  const char* p=std::getenv("GAPMINER_MITHRIL_SELECTED_DEEP_SIEVE");
  if(!p||!*p||std::strcmp(p,"0")==0)return false;
  if(std::strcmp(p,"1")==0)return true;
  throw std::runtime_error("Selected deep sieve must be 0 or 1");
 }();return enabled;
}
__global__ void mithril_prepare_prime_inverses(const uint32_t* primes,
 const uint32_t* steps,uint32_t first,uint32_t end,uint32_t* inverses){
 const uint32_t i=first+blockIdx.x*blockDim.x+threadIdx.x;if(i>=end)return;
 const uint32_t p=primes[i];uint32_t r=p,nr=steps[i];int64_t t=0,nt=1;
 while(nr){const uint32_t q=r/nr;const uint32_t rest=r-q*nr;r=nr;nr=rest;
  const int64_t next=t-int64_t(q)*nt;t=nt;nt=next;}
 // Qualified P73 domain excludes its dividing primes; all remaining inverses
 // exist. A zero is not treated as an inverse by the marker below.
 inverses[i]=r==1u?static_cast<uint32_t>(t<0?t+p:t):0u;
}
__global__ void mithril_mark_inverse_frontier(const uint32_t* primes,
 const uint32_t* bases,const uint32_t* inverse,uint32_t first,uint32_t end,
 const uint32_t* offsets,uint32_t ranks,uint32_t rows,uint32_t words,uint32_t* bitmap){
 const uint32_t tid=blockIdx.x*blockDim.x+threadIdx.x;
 if(tid>=(end-first)*ranks)return;
 const uint32_t pi=first+tid/ranks,rank=tid%ranks,p=primes[pi],inv=inverse[pi];
 if(!inv){asm("trap;");return;} // Invalid arithmetic domain must never emit gaps.
 const uint32_t value=(bases[pi]+offsets[rank])%p;
 const uint32_t initial=static_cast<uint32_t>(uint64_t(p-value)*inv%p);
 for(uint32_t row=initial;row<rows;row+=p)
  atomicOr(bitmap+size_t(row)*words+rank/32u,1u<<(rank%32u));
}
__global__ void mithril_mark_selected_deep(const uint32_t* primes,
 const uint32_t* bases,const uint32_t* inverse,uint32_t first,uint32_t end,
 const uint32_t* offsets,uint32_t ranks,uint32_t rows,uint32_t words,
 const uint32_t* admitted,uint32_t* bitmap){
 const uint32_t tid=blockIdx.x*blockDim.x+threadIdx.x;
 if(tid>=(end-first)*ranks)return;
 const uint32_t pi=first+tid/ranks,rank=tid%ranks,p=primes[pi],inv=inverse[pi];
 if(!inv){asm("trap;");return;}
 const uint32_t value=static_cast<uint32_t>((uint64_t(bases[pi])+offsets[rank])%p);
 const uint32_t initial=static_cast<uint32_t>(uint64_t(p-value)*inv%p);
 // Wide progression avoids overflow even if a future prime approaches UINT32_MAX.
 for(uint64_t row=initial;row<rows;row+=p)
  if(admitted[row])atomicOr(bitmap+size_t(row)*words+rank/32u,1u<<(rank%32u));
}
__global__ void mithril_refresh_selected_deep_states(const uint32_t* bitmap,
 uint32_t rows,uint32_t ranks,uint32_t words,const uint32_t* admitted,
 uint32_t* remaining,uint32_t* dispositions){
 const uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=rows||!admitted[row])return; // Never resurrect a deliberately skipped row.
 uint32_t count=0u;
 for(uint32_t w=0;w<words;++w){
  const uint32_t valid=(w+1u==words&&(ranks&31u))?((1u<<(ranks&31u))-1u):0xffffffffu;
  count+=__popc((~bitmap[size_t(row)*words+w])&valid);
 }
 remaining[row]=count;
 dispositions[row]=count?kSparseCrtRowActive:kSparseCrtRowEmpty;
}
inline uint32_t mithril_informed_percent(){
 static const uint32_t value=[](){
  const char* p=std::getenv("GAPMINER_MITHRIL_INFORMED_PERCENT");
  if(!p||!*p)return 0u;
  if(std::strcmp(p,"0")==0)return 0u;
  if(std::strcmp(p,"5")==0)return 5u;
  if(std::strcmp(p,"10")==0)return 10u;
  if(std::strcmp(p,"20")==0)return 20u;
  throw std::runtime_error("Mithril informed admission must be 0,5,10,20");
 }();return value;
}
// Isolated X088 audit only. Unset preserves the productive top-percent path.
inline int mithril_audit_slice(){
 static const int value=[](){
  const char* p=std::getenv("GAPMINER_X088_AUDIT_SLICE");
  if(!p||!*p)return -1;
  if(p[0]>='0'&&p[0]<='4'&&p[1]=='\0')return int(p[0]-'0');
  throw std::runtime_error("X088 audit slice must be unset or 0..4");
 }();return value;
}
__device__ __forceinline__ uint32_t mithril_admission_mix(uint32_t x){
 x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;
}
__global__ void mithril_admission_keys(const uint32_t* counts,uint32_t n,
 const uint32_t* first_base,const uint32_t* first_prime,uint64_t* keys,uint32_t* ids){
 const uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;
 // Executor base is wire B+scan_begin (1). Oracle salt is wire B mod p.
 // Preserve the frozen CPU/GPU ranking under this coordinate translation.
 const uint32_t salt=*first_base?*first_base-1u:*first_prime-1u;
 keys[row]=(uint64_t(counts[row])<<32)|mithril_admission_mix(row^salt);ids[row]=row;
}
__global__ void mithril_admission_apply(const uint32_t* order,uint32_t n,uint32_t begin,uint32_t end,
 uint32_t* admitted,uint32_t* remaining,uint32_t* dispositions){
 const uint32_t ticket=blockIdx.x*blockDim.x+threadIdx.x;if(ticket>=n)return;
 const uint32_t row=order[ticket];
 // Device radix sort is a permutation; qualification checks every identity.
 const bool selected=ticket>=begin&&ticket<end;
 admitted[row]=selected?1u:0u;
 if(!selected){remaining[row]=0u;dispositions[row]=kSparseCrtRowSkipped;}
}
#include "MithrilFactorLattice.cuh"
struct MithrilInformedScratch {
 uint64_t *keys_in=nullptr,*keys_out=nullptr;
 uint32_t *ids_in=nullptr,*ids_out=nullptr,*mask=nullptr;
 void* temporary=nullptr;size_t temporary_bytes=0;uint32_t capacity=0;
 uint32_t selected_begin=0;
 uint32_t* inverse=nullptr;uint32_t inverse_capacity=0;
 int4* lattice_basis=nullptr;int32_t* lattice_lookup=nullptr;uint2* lattice_bounds=nullptr;
 uint32_t lattice_capacity=0,lattice_window=0;
 ~MithrilInformedScratch(){cudaFree(keys_in);cudaFree(keys_out);cudaFree(ids_in);cudaFree(ids_out);cudaFree(mask);cudaFree(temporary);cudaFree(inverse);cudaFree(lattice_basis);cudaFree(lattice_lookup);cudaFree(lattice_bounds);}
 void ensure_lattice(uint32_t n,uint32_t window){
  if(n>lattice_capacity){CUDA_CHECK(cudaFree(lattice_basis));lattice_basis=nullptr;
   CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&lattice_basis),size_t(n)*sizeof(int4)));lattice_capacity=n;}
  if(window>lattice_window){CUDA_CHECK(cudaFree(lattice_lookup));lattice_lookup=nullptr;
   CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&lattice_lookup),size_t(window)*sizeof(int32_t)));lattice_window=window;}
  if(!lattice_bounds)CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&lattice_bounds),sizeof(uint2)));
 }
 void ensure_inverse(uint32_t n){if(n<=inverse_capacity)return;
  CUDA_CHECK(cudaFree(inverse));inverse=nullptr;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&inverse),size_t(n)*sizeof(uint32_t)));inverse_capacity=n;}
 void ensure(uint32_t n){
  if(n<=capacity)return;
  CUDA_CHECK(cudaFree(keys_in));keys_in=nullptr;CUDA_CHECK(cudaFree(keys_out));keys_out=nullptr;
  CUDA_CHECK(cudaFree(ids_in));ids_in=nullptr;CUDA_CHECK(cudaFree(ids_out));ids_out=nullptr;
  CUDA_CHECK(cudaFree(mask));mask=nullptr;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&keys_in),size_t(n)*sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&keys_out),size_t(n)*sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ids_in),size_t(n)*sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ids_out),size_t(n)*sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&mask),size_t(n)*sizeof(uint32_t)));
  size_t need=0;CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr,need,keys_in,keys_out,ids_in,ids_out,n));
  if(need>temporary_bytes){CUDA_CHECK(cudaFree(temporary));temporary=nullptr;CUDA_CHECK(cudaMalloc(&temporary,need));temporary_bytes=need;}
  capacity=n;
 }
 uint32_t run(uint32_t n,uint32_t percent,int audit_slice,const uint32_t* first_base,const uint32_t* first_prime,
              uint32_t* remaining,uint32_t* dispositions){
  if(!n||!percent||percent>100u)throw std::runtime_error("Informed admission nonempty domain required");
  ensure(n);const uint32_t limit=static_cast<uint32_t>((uint64_t(n)*percent+99u)/100u);
  selected_begin=audit_slice<0?0u:static_cast<uint32_t>(audit_slice)*limit;
  const uint32_t selected_end=audit_slice<0?limit:std::min(n,selected_begin+limit);
  if(selected_begin>=selected_end)throw std::runtime_error("X088 audit slice is empty");
  mithril_admission_keys<<<(n+127u)/128u,128u>>>(remaining,n,first_base,first_prime,keys_in,ids_in);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temporary,temporary_bytes,keys_in,keys_out,ids_in,ids_out,n));
  mithril_admission_apply<<<(n+127u)/128u,128u>>>(ids_out,n,selected_begin,selected_end,mask,remaining,dispositions);
  CUDA_CHECK(cudaGetLastError());return selected_end-selected_begin;
 }
};
inline MithrilInformedScratch& mithril_informed_scratch(){
 static thread_local MithrilInformedScratch scratch;return scratch;
}
