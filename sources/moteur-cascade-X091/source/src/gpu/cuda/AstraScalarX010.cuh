// X010: move the proven scalar SoS/window arithmetic into S6's real row engine.
// Four scalar lanes per row; stop after the first positive 4-slot chunk.
// Exact tested prefix is a subset of the qualified 8-wide G2 reference.
// Included after AstraG2Domain and its complete-tested-prefix verifier.
struct alignas(8) AstraX010Control {
  volatile LONG mode, fault;
  volatile LONG64 shadow_rows, shadow_prp, candidate_calls, reference_calls;
};
inline AstraX010Control* astra_x010_control() {
  struct Owner {
    HANDLE handle=nullptr;AstraX010Control* view=nullptr;
    Owner(){wchar_t name[96];swprintf_s(name,L"Local\\GapMiner.CrosscoinX010.%lu",GetCurrentProcessId());
      handle=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,sizeof(AstraX010Control),name);
      if(handle)view=static_cast<AstraX010Control*>(MapViewOfFile(handle,FILE_MAP_ALL_ACCESS,0,0,sizeof(AstraX010Control)));}
    ~Owner(){if(view)UnmapViewOfFile(view);if(handle)CloseHandle(handle);}
  };
  static Owner owner;return owner.view;
}
inline void astra_x010_fault(AstraX010Control* c,const char* why){if(c)InterlockedExchange(&c->fault,1);throw std::runtime_error(why);}

__device__ __forceinline__ bool astra_x010_euler(const AstraG2Domain& d,const CandidateDescriptor& descriptor) {
  const unsigned* base=reinterpret_cast<const unsigned*>(d.base);
  const unsigned* step=reinterpret_cast<const unsigned*>(d.step);
  unsigned n[24],normal[24];unsigned long long carry=descriptor.offset;
  #pragma unroll
  for(unsigned i=0;i<24;++i){const unsigned long long v=static_cast<unsigned long long>(step[i])*descriptor.reserved+base[i]+carry;n[i]=unsigned(v);carry=v>>32;}
  if(carry || !(n[23]&0x80000000u) || !(n[0]&1u)){atomicAdd(d.errors,1u);return false;}
  const unsigned result=astra_x006::euler_normal(n,normal);
  if(result==2u)atomicAdd(d.errors,1u);
  return result==1u;
}
// X010: four scalar arithmetic lanes share each ordered row; eight rows/warp.
// Unlike X009's 32 private rows, a surviving long row retains four useful lanes.
// The tested prefix is a subset of the independently qualified 8-wide G2 path.
__global__ void astra_scalar_teams_x010(AstraG2Domain d) {
  const unsigned lane=threadIdx.x&31u,part=lane&3u,leader=lane&~3u;
  if(d.queue->generation!=d.generation){if(lane==0u)atomicAdd(d.stale,1u);return;}
  unsigned row=kInvalidCandidateLocalRow,cursor=0,count=0;bool exhausted=false;
  while(true){
    const bool needs=part==0u&&row==kInvalidCandidateLocalRow&&!exhausted;
    const unsigned claims=__ballot_sync(0xffffffffu,needs);
    unsigned long long first=0;
    if(lane==0u&&claims)first=atomicAdd(&d.queue->next_ticket,static_cast<unsigned long long>(__popc(claims)));
    first=__shfl_sync(0xffffffffu,first,0);
    if(needs){
      const unsigned before=lane==0u?0u:__popc(claims&((1u<<lane)-1u));
      const unsigned long long ticket=first+before;
      if(ticket>=d.rows){exhausted=true;row=kInvalidCandidateLocalRow;}
      else{
        row=static_cast<unsigned>(ticket);cursor=0;count=d.counts[row];
        if(d.generations[row]!=d.generation){atomicAdd(d.stale,1u);row=kInvalidCandidateLocalRow;}
        else if(count==0u){d.cursors[row]=0;d.remaining[row]=0;d.dispositions[row]=kSparseCrtRowEmpty;row=kInvalidCandidateLocalRow;}
        else if(d.dispositions[row]!=kSparseCrtRowActive){atomicAdd(d.errors,1u);row=kInvalidCandidateLocalRow;}
        else d.cursors[row]=0;
      }
    }
    row=__shfl_sync(0xffffffffu,row,leader);cursor=__shfl_sync(0xffffffffu,cursor,leader);
    count=__shfl_sync(0xffffffffu,count,leader);exhausted=__shfl_sync(0xffffffffu,unsigned(exhausted),leader)!=0;
    if(__all_sync(0xffffffffu,exhausted&&row==kInvalidCandidateLocalRow))return;
    const unsigned take=row==kInvalidCandidateLocalRow?0u:min(4u,count-cursor);
    bool tested=false,probable=false;
    if(part<take){
      const CandidateDescriptor descriptor=d.descriptors[d.offsets[row]+cursor+part];
      if(descriptor.reserved!=row||descriptor.offset>=d.window)atomicAdd(d.errors,1u);
      else{
        probable=astra_x010_euler(d,descriptor);tested=true;
        if(probable){const unsigned rank=d.ranks[descriptor.offset];
          if(rank>=d.rank_count)atomicAdd(d.errors,1u);
          else{atomicAdd(d.positives,1u);atomicOr(d.bitmaps+static_cast<size_t>(row)*d.bitmap_words+(rank>>5u),1u<<(rank&31u));}}
      }
    }
    const unsigned positive=__ballot_sync(0xffffffffu,probable);
    const unsigned done=__ballot_sync(0xffffffffu,tested);
    if(lane==0u&&done)atomicAdd(d.tests,__popc(done));
    if(part==0u&&row!=kInvalidCandidateLocalRow){
      cursor+=take;d.cursors[row]=cursor;d.remaining[row]=count-cursor;
      if(positive&(15u<<leader)){d.dispositions[row]=kSparseCrtRowNonempty;row=kInvalidCandidateLocalRow;}
      else if(cursor==count){d.dispositions[row]=kSparseCrtRowEmpty;row=kInvalidCandidateLocalRow;}
    }
  }
}

// X011: one exact PRP lane owns one row until its first positive.  A single
// global ticket is paid per row, never per PRP, and no speculative terminal
// wave or cross-lane barrier is required.  Each row has exactly one writer.
__global__ void astra_scalar_private_rows_x011(AstraG2Domain d) {
  if(d.queue->generation!=d.generation){atomicAdd(d.stale,1u);return;}
  uint32_t local_tests=0u,local_positives=0u;
  while(true) {
    const unsigned long long ticket=atomicAdd(&d.queue->next_ticket,1ull);
    if(ticket>=d.rows)break;
    const uint32_t row=static_cast<uint32_t>(ticket);
    if(d.generations[row]!=d.generation){atomicAdd(d.stale,1u);continue;}
    if(d.dispositions[row]!=kSparseCrtRowActive){atomicAdd(d.errors,1u);continue;}
    const uint32_t count=d.counts[row];
    uint32_t cursor=0u;
    bool hit=false;
    while(cursor<count) {
      const CandidateDescriptor descriptor=d.descriptors[d.offsets[row]+cursor];
      if(descriptor.reserved!=row||descriptor.offset>=d.window){
        atomicAdd(d.errors,1u);break;
      }
      const bool probable=astra_x010_euler(d,descriptor);
      ++local_tests;
      ++cursor;
      if(probable){
        const uint32_t rank=d.ranks[descriptor.offset];
        if(rank>=d.rank_count){atomicAdd(d.errors,1u);break;}
        atomicOr(d.bitmaps+static_cast<size_t>(row)*d.bitmap_words+
            (rank>>5u),1u<<(rank&31u));
        ++local_positives;hit=true;break;
      }
    }
    d.cursors[row]=cursor;
    d.remaining[row]=count-cursor;
    d.dispositions[row]=hit?kSparseCrtRowNonempty:kSparseCrtRowEmpty;
  }
  if(local_tests)atomicAdd(d.tests,local_tests);
  if(local_positives)atomicAdd(d.positives,local_positives);
}

inline void launch_astra_scalar_x010(const AstraG2Domain& d){
  if(!d.rows)return;
  int current=0;CUDA_CHECK(cudaGetDevice(&current));static thread_local int cached=-1,sms=0,resident=0;
  if(current!=cached){cudaDeviceProp props{};CUDA_CHECK(cudaGetDeviceProperties(&props,current));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,astra_scalar_private_rows_x011,kBlockThreads,0));
    if(resident<=0||props.multiProcessorCount<=0)throw std::runtime_error("X010 residency invalid");
    cached=current;sms=props.multiProcessorCount;
    std::fprintf(stderr,"[crosscoin-x011] scalar-private-row SM=%d resident=%d block=%u\n",sms,resident,kBlockThreads);}
  const unsigned blocks=std::min<unsigned>((d.rows+kBlockThreads-1u)/kBlockThreads,unsigned(sms*resident));
  initialize_sparse_crt_queue<<<1,1>>>(d.queue,d.generation,d.rows);CUDA_CHECK(cudaGetLastError());
  astra_scalar_private_rows_x011<<<blocks,kBlockThreads>>>(d);CUDA_CHECK(cudaGetLastError());
}
inline std::unique_ptr<AstraG2Shadow> astra_x010_shadow(const AstraG2Domain& original){
  auto s=std::make_unique<AstraG2Shadow>();s->domain=original;auto& d=s->domain;
  const size_t bytes=static_cast<size_t>(d.rows)*sizeof(unsigned);
  d.cursors=static_cast<unsigned*>(s->get(bytes));d.remaining=static_cast<unsigned*>(s->get(bytes));d.dispositions=static_cast<unsigned*>(s->get(bytes));
  d.bitmaps=static_cast<unsigned*>(s->get(bytes*d.bitmap_words));d.queue=static_cast<SparseCrtQueueState*>(s->get(sizeof(SparseCrtQueueState)));
  s->stats=static_cast<unsigned*>(s->get(8*sizeof(unsigned)));d.tests=s->stats;d.positives=s->stats+1;d.stale=s->stats+2;d.errors=s->stats+3;
  CUDA_CHECK(cudaMemset(d.cursors,0,bytes));CUDA_CHECK(cudaMemcpy(d.remaining,original.remaining,bytes,cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(d.dispositions,original.dispositions,bytes,cudaMemcpyDeviceToDevice));CUDA_CHECK(cudaMemset(d.bitmaps,0,bytes*d.bitmap_words));CUDA_CHECK(cudaMemset(s->stats,0,8*sizeof(unsigned)));
  launch_astra_group_refill_g4_reference(d);return s;
}
inline void launch_astra_group_refill_g4(const AstraG2Domain& d){
  AstraX010Control* control=astra_x010_control();
  if(!control)throw std::runtime_error("X010 control unavailable; no silent unmeasured candidate");
  if(InterlockedCompareExchange(&control->fault,0,0))throw std::runtime_error("X010 fault latched; no publication");
  const LONG mode=InterlockedCompareExchange(&control->mode,0,0);
  if(mode<0||mode>2)astra_x010_fault(control,"X010 invalid mode");
  if(d.minimal_witness_owners && mode==2)
    astra_x010_fault(control,"X039 decision contract cannot bypass its guards through X010 shadow mode");
  if(mode==0){InterlockedIncrement64(&control->reference_calls);launch_astra_group_refill_g4_reference(d);return;}
  InterlockedIncrement64(&control->candidate_calls);
  if(mode==1){launch_astra_group_refill_g4_reference(d);return;}
  auto shadow=astra_x010_shadow(d);
  // Shadow only: exact 8-wide reference contains every 4-wide tested prefix.
  // Measured mode0 still uses productive G4, not this wider proof path.
  launch_astra_resident_g2(d);
  compare_astra_g2_complete_tested_prefix<<<(d.rows+127)/128,128>>>(shadow->domain,d,reinterpret_cast<unsigned long long*>(shadow->stats+4));
  CUDA_CHECK(cudaGetLastError());unsigned measured[8]{};
  CUDA_CHECK(cudaMemcpy(measured,shadow->stats,sizeof(measured),cudaMemcpyDeviceToHost));
  const unsigned long long verified=measured[4]|(static_cast<unsigned long long>(measured[5])<<32);
  if(measured[2]||measured[3]||verified!=measured[0])astra_x010_fault(control,"X010 complete prefix/row/count/generation mismatch");
  InterlockedExchangeAdd64(&control->shadow_rows,d.rows);InterlockedExchangeAdd64(&control->shadow_prp,verified);
}
