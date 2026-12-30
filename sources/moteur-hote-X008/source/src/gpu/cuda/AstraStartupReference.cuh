#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace astra_startup_reference {
inline void checked(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("startup oracle: ") + cudaGetErrorString(e));
}
template<class T> struct Buffer {
  T* data = nullptr;
  explicit Buffer(size_t n) { checked(cudaMalloc(reinterpret_cast<void**>(&data), n*sizeof(T))); }
  ~Buffer() { if(data) cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

// Independent of the production reciprocal-reduction kernels. Exact integer
// long division in radix2^32: r<p, so concatenating r and a word fits uint64.
// The reference inputs are uploaded from the CPU-owned integers and prime
// table, not taken from the producer's device base/step/prime buffers.
__device__ uint32_t word_mod(const uint32_t* words, uint32_t n, uint32_t p) {
  uint64_t r = 0u;
  for (uint32_t i=n; i != 0u; --i) r = ((r << 32u) | words[i-1u]) % p;
  return static_cast<uint32_t>(r);
}
__global__ void reference_kernel(
    const uint32_t* primes, uint32_t count, const uint32_t* base,
    const uint32_t* step, uint32_t words, uint64_t origin,
    const uint32_t* actual_base, const uint32_t* actual_step,
    const uint32_t* actual_batch, uint32_t rows, uint32_t width,
    uint32_t bitmap_words, uint32_t* bitmap, uint32_t* faults,
    uint32_t* audit_base, uint32_t* audit_step, uint32_t* audit_batch) {
  for (uint32_t i=blockIdx.x*blockDim.x+threadIdx.x; i<count;
       i += gridDim.x*blockDim.x) {
    const uint32_t p=primes[i];
    if (p<2u) { atomicAdd(faults, 1u); continue; }
    const uint32_t b=word_mod(base,words,p), s=word_mod(step,words,p);
    const uint32_t rb=static_cast<uint32_t>((b+(origin%p)*s)%p);
    if(b!=actual_base[i] || s!=actual_step[i]) atomicAdd(faults,1u);
    if(rb!=actual_batch[i]) atomicAdd(faults+1,1u);
    if(audit_base) { audit_base[i]=b; audit_step[i]=s; audit_batch[i]=rb; }
    uint32_t r=rb;
    for(uint32_t row=0u;row<rows;++row) {
      for(uint64_t x=(r==0u?0u:p-r); x<width; x+=p)
        atomicOr(bitmap+static_cast<size_t>(row)*bitmap_words+(x>>5u),1u<<(x&31u));
      const uint64_t next=static_cast<uint64_t>(r)+s;
      r=static_cast<uint32_t>(next>=p?next-p:next);
    }
  }
}
struct Result {
  std::vector<uint32_t> bitmap,base,step,batch;
  uint32_t static_faults=0u,batch_faults=0u;
};
inline Result run(const std::vector<uint32_t>& primes,
                  const std::vector<uint32_t>& base,
                  const std::vector<uint32_t>& step, uint64_t origin,
                  const uint32_t* actual_base,const uint32_t* actual_step,
                  const uint32_t* actual_batch, uint32_t rows,uint32_t width,
                  uint32_t bitmap_words,bool audit) {
  if(primes.empty()||base.empty()||base.size()!=step.size()||!rows||!bitmap_words)
    throw std::invalid_argument("invalid startup oracle domain");
  Result result;
  result.bitmap.resize(static_cast<size_t>(rows)*bitmap_words);
  Buffer<uint32_t> dp(primes.size()),db(base.size()),ds(step.size()),
      bitmap(result.bitmap.size()),faults(2u),
      ab(audit?primes.size():1u),as(audit?primes.size():1u),aq(audit?primes.size():1u);
  checked(cudaMemcpy(dp.data,primes.data(),primes.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
  checked(cudaMemcpy(db.data,base.data(),base.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
  checked(cudaMemcpy(ds.data,step.data(),step.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
  checked(cudaMemset(bitmap.data,0,result.bitmap.size()*sizeof(uint32_t)));
  checked(cudaMemset(faults.data,0,2u*sizeof(uint32_t)));
  const uint32_t blocks=std::min<uint32_t>(4096u,(static_cast<uint32_t>(primes.size())+127u)/128u);
  reference_kernel<<<blocks,128u>>>(dp.data,static_cast<uint32_t>(primes.size()),
      db.data,ds.data,static_cast<uint32_t>(base.size()),origin,actual_base,
      actual_step,actual_batch,rows,width,bitmap_words,bitmap.data,faults.data,
      audit?ab.data:nullptr,audit?as.data:nullptr,audit?aq.data:nullptr);
  checked(cudaGetLastError());
  uint32_t counts[2]{};
  checked(cudaMemcpy(counts,faults.data,sizeof(counts),cudaMemcpyDeviceToHost));
  result.static_faults=counts[0];result.batch_faults=counts[1];
  checked(cudaMemcpy(result.bitmap.data(),bitmap.data,result.bitmap.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
  if(audit) {
    result.base.resize(primes.size());result.step.resize(primes.size());result.batch.resize(primes.size());
    checked(cudaMemcpy(result.base.data(),ab.data,primes.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(result.step.data(),as.data,primes.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(result.batch.data(),aq.data,primes.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
  }
  return result;
}
}
