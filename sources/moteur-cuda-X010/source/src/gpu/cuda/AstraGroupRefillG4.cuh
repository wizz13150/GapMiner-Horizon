// Eight private row owners per warp; idle arithmetic groups help live owners.
// Owner identity and compute-group assignment are distinct, joined each wave.
__global__ void astra_group_refill_g4(AstraG2Domain d) {
  const uint32_t lane=threadIdx.x&31u, group=lane>>2u;
  const uint32_t gl=lane&3u, leader=lane&~3u, mask=0xfu<<leader;
  const uint32_t instance=(blockIdx.x*kBlockThreads+threadIdx.x)/4u;
  if(d.queue->generation!=d.generation){if(lane==0u)atomicAdd(d.stale,1u);return;}
  uint32_t row=kInvalidCandidateLocalRow,cursor=0u,count=0u;
  bool exhausted=false;
  while(true) {
    const bool needs=row==kInvalidCandidateLocalRow && !exhausted;
    const uint32_t claims=__ballot_sync(0xffffffffu,needs && gl==0u);
    unsigned long long first=0ull;
    if(lane==0u && claims)first=atomicAdd(&d.queue->next_ticket,static_cast<unsigned long long>(__popc(claims)));
    first=__shfl_sync(0xffffffffu,first,0);
    if(needs) {
      const uint32_t before=leader==0u?0u:__popc(claims&((1u<<leader)-1u));
      const unsigned long long ticket=first+before;
      if(ticket>=d.rows){exhausted=true;row=kInvalidCandidateLocalRow;}
      else {
        row=static_cast<uint32_t>(ticket);cursor=0u;count=d.counts[row];
        if(d.generations[row]!=d.generation){if(gl==0u)atomicAdd(d.stale,1u);row=kInvalidCandidateLocalRow;}
        else if(count==0u){if(gl==0u){d.cursors[row]=0u;d.remaining[row]=0u;d.dispositions[row]=kSparseCrtRowEmpty;}row=kInvalidCandidateLocalRow;}
        else if(d.dispositions[row]!=kSparseCrtRowActive){if(gl==0u)atomicAdd(d.errors,1u);row=kInvalidCandidateLocalRow;}
        else if(gl==0u)d.cursors[row]=0u;
      }
    }
    if(__all_sync(0xffffffffu,exhausted && row==kInvalidCandidateLocalRow))return;
    const uint32_t owners=__ballot_sync(0xffffffffu,row!=kInvalidCandidateLocalRow && gl==0u);
    if(!owners)continue;
    const uint32_t active=__popc(owners),owner_index=group%active,slot=group/active;
    uint32_t selected=owners;
    for(uint32_t i=0;i<owner_index;++i)selected&=selected-1u;
    const uint32_t source_lane=static_cast<uint32_t>(__ffs(selected)-1);
    const uint32_t erow=__shfl_sync(0xffffffffu,row,source_lane);
    const uint32_t ecursor=__shfl_sync(0xffffffffu,cursor,source_lane);
    const uint32_t ecount=__shfl_sync(0xffffffffu,count,source_lane);
    const uint32_t width=1u+(7u-owner_index)/active;
    // Keep candidate prefixes contained in Golden's complete16-wide prefix.
    const uint32_t take=min(width,min(ecount-ecursor,16u-(ecursor&15u)));
    bool tested=false,probable=false;
    if(slot<take) {
      const CandidateDescriptor descriptor=d.descriptors[d.offsets[erow]+ecursor+slot];
      bool valid=descriptor.reserved==erow && descriptor.offset<d.window;
      valid=__shfl_sync(mask,valid?1u:0u,leader)!=0u;
      if(!valid){if(gl==0u)atomicAdd(d.errors,1u);}
      else {
        probable=evaluate_base_two_windowed<768u,4u,5u,true,false,false,false,true,true>(d.report,d.base,d.step,descriptor,instance,nullptr);
        probable=__shfl_sync(mask,probable?1u:0u,leader)!=0u;
        tested=true;
        if(gl==0u && probable){
          const uint32_t rank=d.ranks[descriptor.offset];
          if(rank>=d.rank_count)atomicAdd(d.errors,1u);
          else{atomicAdd(d.positives,1u);atomicOr(d.bitmaps+static_cast<size_t>(erow)*d.bitmap_words+(rank>>5u),1u<<(rank&31u));}
        }
      }
    }
    const uint32_t positives=__ballot_sync(0xffffffffu,probable && gl==0u);
    const uint32_t executed=__ballot_sync(0xffffffffu,tested && gl==0u);
    if(lane==0u && executed)atomicAdd(d.tests,__popc(executed));
    if(row!=kInvalidCandidateLocalRow) {
      const uint32_t own_index=leader==0u?0u:__popc(owners&((1u<<leader)-1u));
      uint32_t assigned=0u;
      for(uint32_t g=own_index;g<8u;g+=active)assigned|=1u<<(g*4u);
      const uint32_t own_width=1u+(7u-own_index)/active;
      const uint32_t advanced=min(own_width,min(count-cursor,16u-(cursor&15u)));
      cursor+=advanced;
      const bool hit=(positives&assigned)!=0u;
      if(gl==0u){
        d.cursors[row]=cursor;d.remaining[row]=count-cursor;
        if(hit)d.dispositions[row]=kSparseCrtRowNonempty;
        else if(cursor==count)d.dispositions[row]=kSparseCrtRowEmpty;
      }
      if(hit || cursor==count)row=kInvalidCandidateLocalRow;
    }
  }
}

inline void launch_astra_group_refill_g4_reference(const AstraG2Domain& d) {
  if(!d.rows)return;
  int current=0;CUDA_CHECK(cudaGetDevice(&current));
  static thread_local int cached=-1,sms=0,resident=0;
  if(current!=cached){
    cudaDeviceProp props{};CUDA_CHECK(cudaGetDeviceProperties(&props,current));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,astra_group_refill_g4,kBlockThreads,0u));
    if(resident<=0 || props.multiProcessorCount<=0)throw std::runtime_error("G4 invalid residency");
    sms=props.multiProcessorCount;cached=current;
    std::fprintf(stderr,"[astra-g4] SM=%d resident_blocks_per_SM=%d threads=%u rows_per_block=%u\n",sms,resident,kBlockThreads,kBlockThreads/4u);
  }
  const uint32_t blocks=std::min<uint32_t>((d.rows+31u)/32u,static_cast<uint32_t>(sms*resident));
  initialize_sparse_crt_queue<<<1u,1u>>>(d.queue,d.generation,d.rows);CUDA_CHECK(cudaGetLastError());
  astra_group_refill_g4<<<blocks,kBlockThreads>>>(d);CUDA_CHECK(cudaGetLastError());
}
