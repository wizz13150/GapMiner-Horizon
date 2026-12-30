// Included after the incumbent resident row kernel, inside its CUDA namespace.
// Same full-width W5 arithmetic as Golden; scheduling changes, never primality.
struct AstraG2Domain {
  cgbn_error_report_t* report;
  cgbn_mem_t<768u>* base;
  cgbn_mem_t<768u>* step;
  const CandidateDescriptor* descriptors;
  const uint32_t* offsets;
  const uint32_t* counts;
  uint32_t rows;
  const uint32_t* ranks;
  uint32_t rank_count, window, bitmap_words;
  uint64_t generation;
  SparseCrtQueueState* queue;
  const uint64_t* generations;
  uint32_t *cursors, *remaining, *dispositions, *bitmaps;
  uint32_t *tests, *positives, *stale, *errors;
};

inline void launch_astra_group_refill_g4(const AstraG2Domain& d);
#include "AstraGroupRefillG4.cuh"

inline void astra_g2_fault(AstraG2Control* control, const char* message) {
#if defined(_WIN32)
  if(control)InterlockedExchange(&control->fault,1);
#endif
  throw std::runtime_error(message);
}

inline int astra_g2_mode(AstraG2Control* control) {
#if defined(_WIN32)
  if(control) {
    if(InterlockedCompareExchange(&control->fault,0,0))
      throw std::runtime_error("G2 fault latched; no batch publication");
    const LONG mode=InterlockedCompareExchange(&control->mode,0,0);
    return mode>=0 && mode<=3 ? static_cast<int>(mode) : 0;
  }
#endif
  return 0;
}

inline void launch_astra_resident_g2(const AstraG2Domain& d) {
  if(d.rows==0u)return;
  int current=0;
  CUDA_CHECK(cudaGetDevice(&current));
  static thread_local int cached_device=-1, sms=0, resident=0;
  if(current!=cached_device) {
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props,current));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident,fermat_dense_sparse_crt_row_queue_windowed<768u,4u,5u,true,false,true>,kBlockThreads,0u));
    if(resident<=0 || props.multiProcessorCount<=0)
      throw std::runtime_error("G2 no legal resident launch geometry");
    sms=props.multiProcessorCount;cached_device=current;
    std::fprintf(stderr,"[astra-g2] SM=%d resident_blocks_per_SM=%d threads=%u\n",sms,resident,kBlockThreads);
  }
  const uint32_t blocks=std::min<uint32_t>((d.rows+3u)/4u,static_cast<uint32_t>(sms*resident));
  initialize_sparse_crt_queue<<<1u,1u>>>(d.queue,d.generation,d.rows);
  CUDA_CHECK(cudaGetLastError());
  fermat_dense_sparse_crt_row_queue_windowed<768u,4u,5u,true,false,true>
      <<<blocks,kBlockThreads>>>(d.report,d.base,d.step,d.descriptors,d.offsets,d.counts,d.rows,
          d.ranks,d.rank_count,d.window,d.bitmap_words,d.generation,d.queue,d.generations,
          d.cursors,d.remaining,d.dispositions,d.bitmaps,d.tests,d.positives,d.stale,d.errors);
  CUDA_CHECK(cudaGetLastError());
}

// Retain the entire shadow until Golden finishes: a matching terminal state
// alone cannot rule out a wrong intermediate Euler result in a nonempty row.
struct AstraG2Shadow {
  AstraG2Domain domain{};
  uint32_t* stats=nullptr;
  std::vector<void*> pointers;
  void* get(size_t bytes) {void* p=nullptr;CUDA_CHECK(cudaMalloc(&p,bytes));pointers.push_back(p);return p;}
  ~AstraG2Shadow(){for(void* p:pointers)cudaFree(p);}
};

inline std::unique_ptr<AstraG2Shadow> astra_g2_shadow(const AstraG2Domain& original,AstraG2Control* control) {
  auto shadow=std::make_unique<AstraG2Shadow>();
  AstraG2Domain& d=shadow->domain;
  d=original;
  const size_t row_bytes=static_cast<size_t>(d.rows)*sizeof(uint32_t);
  d.cursors=static_cast<uint32_t*>(shadow->get(row_bytes));
  d.remaining=static_cast<uint32_t*>(shadow->get(row_bytes));
  d.dispositions=static_cast<uint32_t*>(shadow->get(row_bytes));
  const size_t bitmap_bytes=row_bytes*d.bitmap_words;
  d.bitmaps=static_cast<uint32_t*>(shadow->get(bitmap_bytes));
  d.queue=static_cast<SparseCrtQueueState*>(shadow->get(sizeof(SparseCrtQueueState)));
  uint32_t* stats=static_cast<uint32_t*>(shadow->get(8u*sizeof(uint32_t)));
  shadow->stats=stats;
  d.tests=stats;d.positives=stats+1;d.stale=stats+2;d.errors=stats+3;
  CUDA_CHECK(cudaMemset(d.cursors,0,row_bytes));
  CUDA_CHECK(cudaMemcpy(d.remaining,original.remaining,row_bytes,cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(d.dispositions,original.dispositions,row_bytes,cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemset(d.bitmaps,0,bitmap_bytes));
  CUDA_CHECK(cudaMemset(stats,0,8u*sizeof(uint32_t)));
  launch_astra_group_refill_g4(d);
  return shadow;
}

__global__ void compare_astra_g2_complete_tested_prefix(AstraG2Domain candidate,
    AstraG2Domain golden,unsigned long long* verified) {
  const uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=candidate.rows)return;
  const uint32_t count=candidate.counts[row];
  const uint32_t cc=candidate.cursors[row],gc=golden.cursors[row];
  const uint32_t disposition=candidate.dispositions[row];
  // G4 consumes the SAME descriptor order one by one, Golden in groups16.
  // The first positive therefore ends the G4 prefix no later than Golden's.
  if(cc>gc || gc>count || candidate.remaining[row]!=count-cc ||
     disposition!=golden.dispositions[row] ||
     (disposition!=kSparseCrtRowEmpty && disposition!=kSparseCrtRowNonempty) ||
     (disposition==kSparseCrtRowEmpty && cc!=count)) {
    atomicAdd(candidate.errors,1u);return;
  }
  for(uint32_t i=0u;i<cc;++i) {
    const CandidateDescriptor descriptor=candidate.descriptors[candidate.offsets[row]+i];
    if(descriptor.reserved!=row || descriptor.offset>=candidate.window) {
      atomicAdd(candidate.errors,1u);continue;
    }
    const uint32_t rank=candidate.ranks[descriptor.offset];
    if(rank>=candidate.rank_count) {atomicAdd(candidate.errors,1u);continue;}
    const size_t word=static_cast<size_t>(row)*candidate.bitmap_words+(rank>>5u);
    if(((candidate.bitmaps[word]^golden.bitmaps[word])>>(rank&31u))&1u)
      atomicAdd(candidate.errors,1u);
  }
  atomicAdd(verified,static_cast<unsigned long long>(cc));
}

inline void verify_astra_g2_shadow(const std::unique_ptr<AstraG2Shadow>& shadow,
    const AstraG2Domain& reference,AstraG2Control* control) {
  if(!shadow)return;
  compare_astra_g2_complete_tested_prefix<<<(reference.rows+127u)/128u,128u>>>(
      shadow->domain,reference,reinterpret_cast<unsigned long long*>(shadow->stats+4u));
  CUDA_CHECK(cudaGetLastError());
  uint32_t measured[8]{};
  CUDA_CHECK(cudaMemcpy(measured,shadow->stats,sizeof(measured),cudaMemcpyDeviceToHost));
  const uint64_t verified=static_cast<uint64_t>(measured[4])|(static_cast<uint64_t>(measured[5])<<32u);
  if(measured[2] || measured[3] || verified!=measured[0])
    astra_g2_fault(control,"G2Q tested-prefix/count/generation mismatch; no publication");
#if defined(_WIN32)
  if(control) {
    InterlockedExchangeAdd64(&control->shadow_tests,reference.rows);
    InterlockedExchangeAdd64(&control->shadow_prp,static_cast<LONG64>(verified));
  }
#endif
}

#include "AstraScalarX010.cuh"
