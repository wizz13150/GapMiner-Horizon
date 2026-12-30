// One TPI4 group owns one complete row, advancing ONE descriptor at a time.
// Finished groups refill independently; never speculate eight PRPs on one row.
// All warp lanes reach every full-warp collective, including exhausted groups.
__global__ void astra_group_refill_g3(AstraG2Domain d) {
  const uint32_t lane=threadIdx.x&31u;
  const uint32_t group_lane=lane&3u, first_lane=lane&~3u;
  const uint32_t group_mask=0xfu<<first_lane;
  const uint32_t instance=(blockIdx.x*kBlockThreads+threadIdx.x)/4u;
  if(d.queue->generation!=d.generation){if(lane==0u)atomicAdd(d.stale,1u);return;}
  uint32_t row=kInvalidCandidateLocalRow,cursor=0u,count=0u;
  bool exhausted=false;
  while(true) {
    const bool needs_row=row==kInvalidCandidateLocalRow && !exhausted;
    const uint32_t claims=__ballot_sync(0xffffffffu,needs_row && group_lane==0u);
    unsigned long long first=0ull;
    if(lane==0u && claims)first=atomicAdd(&d.queue->next_ticket,static_cast<unsigned long long>(__popc(claims)));
    first=__shfl_sync(0xffffffffu,first,0);
    if(needs_row) {
      const uint32_t preceding=first_lane==0u?0u:__popc(claims&((1u<<first_lane)-1u));
      const unsigned long long ticket=first+preceding;
      if(ticket>=d.rows){exhausted=true;row=kInvalidCandidateLocalRow;}
      else {
        row=static_cast<uint32_t>(ticket);cursor=0u;count=d.counts[row];
        if(d.generations[row]!=d.generation) {
          if(group_lane==0u)atomicAdd(d.stale,1u);
          row=kInvalidCandidateLocalRow;
        } else if(count==0u) {
          if(group_lane==0u){d.cursors[row]=0u;d.remaining[row]=0u;d.dispositions[row]=kSparseCrtRowEmpty;}
          row=kInvalidCandidateLocalRow;
        } else if(d.dispositions[row]!=kSparseCrtRowActive) {
          if(group_lane==0u)atomicAdd(d.errors,1u);
          row=kInvalidCandidateLocalRow;
        } else if(group_lane==0u) {
          d.cursors[row]=0u;
        }
      }
    }
    if(__all_sync(0xffffffffu,exhausted))return;
    bool tested=false;
    if(row!=kInvalidCandidateLocalRow) {
      const CandidateDescriptor descriptor=d.descriptors[d.offsets[row]+cursor];
      bool valid=descriptor.reserved==row && descriptor.offset<d.window;
      valid=__shfl_sync(group_mask,valid?1u:0u,first_lane)!=0u;
      if(!valid) {
        if(group_lane==0u)atomicAdd(d.errors,1u);
        row=kInvalidCandidateLocalRow;
      } else {
        bool probable=evaluate_base_two_windowed<768u,4u,5u,true,false,false,false,true,true>(
            d.report,d.base,d.step,descriptor,instance,nullptr);
        probable=__shfl_sync(group_mask,probable?1u:0u,first_lane)!=0u;
        tested=true;++cursor;
        if(group_lane==0u) {
          d.cursors[row]=cursor;d.remaining[row]=count-cursor;
          if(probable) {
            const uint32_t rank=d.ranks[descriptor.offset];
            if(rank>=d.rank_count)atomicAdd(d.errors,1u);
            else {
              atomicAdd(d.positives,1u);
              atomicOr(d.bitmaps+static_cast<size_t>(row)*d.bitmap_words+(rank>>5u),1u<<(rank&31u));
            }
            d.dispositions[row]=kSparseCrtRowNonempty;
          } else if(cursor==count)d.dispositions[row]=kSparseCrtRowEmpty;
        }
        if(probable || cursor==count)row=kInvalidCandidateLocalRow;
      }
    }
    const uint32_t executed=__ballot_sync(0xffffffffu,tested && group_lane==0u);
    if(lane==0u && executed)atomicAdd(d.tests,__popc(executed));
  }
}

inline void launch_astra_group_refill_g3(const AstraG2Domain& d) {
  if(!d.rows)return;
  int current=0;CUDA_CHECK(cudaGetDevice(&current));
  static thread_local int cached=-1,sms=0,resident=0;
  if(current!=cached){
    cudaDeviceProp props{};CUDA_CHECK(cudaGetDeviceProperties(&props,current));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,astra_group_refill_g3,kBlockThreads,0u));
    if(resident<=0 || props.multiProcessorCount<=0)throw std::runtime_error("G3 invalid residency");
    sms=props.multiProcessorCount;cached=current;
    std::fprintf(stderr,"[astra-g3] SM=%d resident_blocks_per_SM=%d threads=%u rows_per_block=%u\n",sms,resident,kBlockThreads,kBlockThreads/4u);
  }
  const uint32_t groups=kBlockThreads/4u;
  const uint32_t blocks=std::min<uint32_t>((d.rows+groups-1u)/groups,static_cast<uint32_t>(sms*resident));
  initialize_sparse_crt_queue<<<1u,1u>>>(d.queue,d.generation,d.rows);
  CUDA_CHECK(cudaGetLastError());
  astra_group_refill_g3<<<blocks,kBlockThreads>>>(d);
  CUDA_CHECK(cudaGetLastError());
}
