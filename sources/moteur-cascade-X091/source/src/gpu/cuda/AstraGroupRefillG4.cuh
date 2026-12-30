// Eight private row owners per warp; idle arithmetic groups help live owners.
// Owner identity and compute-group assignment are distinct, joined each wave.
__device__ __forceinline__ void astra_group_refill_g4_body(AstraG2Domain d,
    const uint32_t* tail_rows,const uint32_t* tail_count,uint32_t local_block) {
  const uint32_t lane=threadIdx.x&31u, group=lane>>2u;
  const uint32_t gl=lane&3u, leader=lane&~3u, mask=0xfu<<leader;
  const uint32_t instance=(local_block*kBlockThreads+threadIdx.x)/4u;
  const bool sampled=d.budget==UINT32_MAX;
  const uint32_t phase=static_cast<uint32_t>(d.generation%d.sample_stride);
  const uint32_t ticket_count=tail_count?*tail_count:sampled?
      mithril_domain_selected_count(d):d.rows;
  if(d.queue->generation!=d.generation){if(lane==0u)atomicAdd(d.stale,1u);return;}
  uint32_t row=kInvalidCandidateLocalRow,cursor=0u,count=0u;
  // The sampled queue has only ~2.5k rows.  Claim one row per warp so the
  // grid spreads those rows across resident blocks; the other seven groups
  // remain arithmetic helpers rather than claiming a second owner.
  const uint32_t owner_limit=d.minimal_witness_owners?d.minimal_witness_owners:1u;
  bool exhausted=sampled && group>=owner_limit;
  while(true) {
    const bool needs=row==kInvalidCandidateLocalRow && !exhausted;
    const uint32_t claims=__ballot_sync(0xffffffffu,needs && gl==0u);
    unsigned long long first=0ull;
    if(lane==0u && claims)first=atomicAdd(&d.queue->next_ticket,static_cast<unsigned long long>(__popc(claims)));
    first=__shfl_sync(0xffffffffu,first,0);
    if(needs) {
      const uint32_t before=leader==0u?0u:__popc(claims&((1u<<leader)-1u));
      const unsigned long long ticket=first+before;
      if(ticket>=ticket_count){exhausted=true;row=kInvalidCandidateLocalRow;}
      else {
        row=tail_rows?tail_rows[ticket]:sampled?mithril_domain_ticket_row(d,static_cast<uint32_t>(ticket)):
            static_cast<uint32_t>(ticket);
        cursor=tail_rows?d.cursors[row]:0u;count=d.counts[row];
        if(d.generations[row]!=d.generation){if(gl==0u)atomicAdd(d.stale,1u);row=kInvalidCandidateLocalRow;}
        else if(count==0u){if(gl==0u){d.cursors[row]=0u;d.remaining[row]=0u;d.dispositions[row]=kSparseCrtRowEmpty;}row=kInvalidCandidateLocalRow;}
        else if(d.dispositions[row]!=kSparseCrtRowActive){if(gl==0u)atomicAdd(d.errors,1u);row=kInvalidCandidateLocalRow;}
        else if(tail_rows && (cursor!=4u || cursor>=count)){
          if(gl==0u)atomicAdd(d.errors,1u);row=kInvalidCandidateLocalRow;
        }else if(gl==0u)d.cursors[row]=cursor;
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
    // Avoid speculative sibling PRPs in the high-yield opening prefix;
    // restore all helper teams for long-lived rows after four candidates.
    const uint32_t width=ecursor<4u?1u:1u+(7u-owner_index)/active;
    // The shadow oracle advances in 8-wide groups. A wave may not cross that
    // boundary: otherwise its cursor can pass the oracle's first-hit prefix.
    const uint32_t budget_left=d.budget==0u?UINT32_MAX:
        (ecursor<d.budget?d.budget-ecursor:0u);
    const uint32_t take=min(width,min(ecount-ecursor,
        min(8u-(ecursor&7u),budget_left)));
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
      const uint32_t own_width=cursor<4u?1u:1u+(7u-own_index)/active;
      const uint32_t own_budget_left=d.budget==0u?UINT32_MAX:
          (cursor<d.budget?d.budget-cursor:0u);
      const uint32_t advanced=min(own_width,min(count-cursor,
          min(8u-(cursor&7u),own_budget_left)));
      cursor+=advanced;
      const bool hit=(positives&assigned)!=0u;
      const bool skipped=!hit && d.budget!=0u && cursor>=d.budget && cursor<count;
      if(gl==0u){
        d.cursors[row]=cursor;d.remaining[row]=skipped?0u:count-cursor;
        if(hit)d.dispositions[row]=kSparseCrtRowNonempty;
        else if(skipped)d.dispositions[row]=kSparseCrtRowSkipped;
        else if(cursor==count)d.dispositions[row]=kSparseCrtRowEmpty;
      }
      if(hit || cursor==count || skipped)row=kInvalidCandidateLocalRow;
    }
  }
}

__global__ void astra_group_refill_g4(AstraG2Domain d,
    const uint32_t* tail_rows=nullptr,const uint32_t* tail_count=nullptr) {
  astra_group_refill_g4_body(d,tail_rows,tail_count,blockIdx.x);
}

// A disjoint union: block ownership never diverges within a warp. Local block
// indices preserve each job's CGBN report-instance numbering.
__global__ void mithril_disjoint_g4(AstraG2Domain a,const uint32_t* a_rows,
    const uint32_t* a_count,uint32_t a_blocks,AstraG2Domain b,
    const uint32_t* b_rows,const uint32_t* b_count) {
  if(blockIdx.x<a_blocks)
    astra_group_refill_g4_body(a,a_rows,a_count,blockIdx.x);
  else astra_group_refill_g4_body(b,b_rows,b_count,blockIdx.x-a_blocks);
}


__global__ void mark_unselected_as_skipped(AstraG2Domain d) {
  const uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=d.rows || mithril_domain_selected(d,row)) return;
  if(d.generations[row]!=d.generation ||
     d.dispositions[row]!=kSparseCrtRowActive) return;
  d.cursors[row]=0u;
  d.remaining[row]=0u;
  d.dispositions[row]=kSparseCrtRowSkipped;
}

// Two-PRP admission uses one fixed four-lane team per row.  The generic G4
// refiller pays a global ticket, ballot and owner remap for every short row;
// this grid maps rows directly and charges only the two actual PRPs.
__global__ void astra_budget_two_rows(AstraG2Domain d) {
  const uint32_t lane=threadIdx.x&31u,gl=lane&3u,leader=lane&~3u;
  const uint32_t mask=0xfu<<leader;
  const uint32_t instance=(blockIdx.x*kBlockThreads+threadIdx.x)/4u;
  const uint32_t row=instance;
  if(d.queue->generation!=d.generation){
    if(lane==0u)atomicAdd(d.stale,1u);
    return;
  }
  bool eligible=row<d.rows;
  uint32_t count=eligible?d.counts[row]:0u;
  if(eligible){
    if(d.generations[row]!=d.generation){
      if(gl==0u)atomicAdd(d.stale,1u);
      eligible=false;
    }else if(d.dispositions[row]!=kSparseCrtRowActive){
      if(gl==0u)atomicAdd(d.errors,1u);
      eligible=false;
    }
  }
  // Keep candidate admission identical to X017 while isolating arithmetic.
  const uint32_t first_index=0u,second_index=1u;
  eligible=__shfl_sync(mask,eligible?1u:0u,leader)!=0u;
  bool first_test=false,second_test=false,hit=false;
  for(uint32_t cursor=0u;cursor<2u;++cursor){
    if(!eligible || hit || cursor>=count)continue;
    const uint32_t picked=cursor==0u?first_index:second_index;
    const CandidateDescriptor descriptor=d.descriptors[d.offsets[row]+picked];
    const bool valid=descriptor.reserved==row && descriptor.offset<d.window;
    if(!valid){
      if(gl==0u)atomicAdd(d.errors,1u);
      eligible=false;
      continue;
    }
    bool probable=evaluate_base_two_windowed<768u,4u,5u,true,false,false,false,true,false>(
        d.report,d.base,d.step,descriptor,instance,nullptr);
    probable=__shfl_sync(mask,probable?1u:0u,leader)!=0u;
    if(cursor==0u)first_test=true;
    else second_test=true;
    if(probable){
      const uint32_t rank=d.ranks[descriptor.offset];
      if(rank>=d.rank_count){
        if(gl==0u)atomicAdd(d.errors,1u);
        eligible=false;
      }else{
        hit=true;
        if(gl==0u){
          atomicAdd(d.positives,1u);
          atomicOr(d.bitmaps+static_cast<size_t>(row)*d.bitmap_words+(rank>>5u),1u<<(rank&31u));
        }
      }
    }
  }
  const uint32_t first=__ballot_sync(0xffffffffu,first_test&&gl==0u);
  const uint32_t second=__ballot_sync(0xffffffffu,second_test&&gl==0u);
  if(lane==0u && (first||second))atomicAdd(d.tests,__popc(first)+__popc(second));
  if(eligible && gl==0u){
    const uint32_t tested=first_test+second_test;
    d.cursors[row]=tested;
    d.remaining[row]=0u;
    d.dispositions[row]=hit?kSparseCrtRowNonempty:
        (tested==count?kSparseCrtRowEmpty:kSparseCrtRowSkipped);
  }
}

#include "MithrilSplitOpening.cuh"
#include "MithrilFusedGrid.cuh"

// Diagnostic-only sampling. Default is zero/off; enabled cost belongs to the
// measured run. No per-PRP atomics, scheduling changes, or outcome mutations.
inline void mithril_observe_rows(const AstraG2Domain& d) {
  static const uint32_t every=[](){
    const char* p=std::getenv("GAPMINER_MITHRIL_OBSERVE_EVERY");
    if(!p || !*p)return 0u;
    char* end=nullptr;const unsigned long n=std::strtoul(p,&end,10);
    if(!end || *end || n>100000u)throw std::runtime_error("Invalid Mithril observation cadence");
    return static_cast<uint32_t>(n);
  }();
  if(!every || d.budget!=2u || !d.rows)return;
  static thread_local uint64_t calls=0u;
  if((calls++%every)!=0u)return;
  std::vector<uint32_t> cursors(d.rows),states(d.rows),counts(d.rows),selected;
  CUDA_CHECK(cudaMemcpy(cursors.data(),d.cursors,d.rows*sizeof(uint32_t),cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(states.data(),d.dispositions,d.rows*sizeof(uint32_t),cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(counts.data(),d.counts,d.rows*sizeof(uint32_t),cudaMemcpyDeviceToHost));
  std::vector<uint32_t> admitted;
  if(d.admission_mask){admitted.resize(d.rows);CUDA_CHECK(cudaMemcpy(admitted.data(),d.admission_mask,d.rows*sizeof(uint32_t),cudaMemcpyDeviceToHost));}
  const uint32_t phase=static_cast<uint32_t>(d.generation%d.sample_stride);
  uint32_t empty=0u,nonempty=0u,skipped=0u,active=0u,invalid=0u,hist[7]={};
  uint64_t tests=0u,survivors=0u;
  for(uint32_t row=0u;row<d.rows;++row){
    if(d.admission_mask?!admitted[row]:row%d.sample_stride!=phase){
      if(states[row]==kSparseCrtRowSkipped)++skipped;else ++invalid;
      continue;
    }
    selected.push_back(cursors[row]);tests+=cursors[row];survivors+=counts[row];
    if(cursors[row]>counts[row])++invalid;
    if(states[row]==kSparseCrtRowEmpty)++empty;
    else if(states[row]==kSparseCrtRowNonempty)++nonempty;
    else if(states[row]==kSparseCrtRowActive)++active;
    else ++invalid;
    const uint32_t n=cursors[row];
    ++hist[n<=4u?0u:n<=8u?1u:n<=16u?2u:n<=32u?3u:n<=64u?4u:n<=128u?5u:6u];
  }
  std::sort(selected.begin(),selected.end());
  const size_t n=selected.size();
  std::fprintf(stderr,"[mithril-row-observe] gen=%llu rows=%u stride=%u selected=%zu empty=%u nonempty=%u skipped=%u active=%u invalid=%u cursor_prp=%llu survivors=%llu p50=%u p95=%u max=%u hist_0_4_8_16_32_64_128_plus=%u,%u,%u,%u,%u,%u,%u\n",
      static_cast<unsigned long long>(d.generation),d.rows,d.sample_stride,n,empty,nonempty,skipped,active,invalid,
      static_cast<unsigned long long>(tests),static_cast<unsigned long long>(survivors),
      n?selected[(n-1u)/2u]:0u,n?selected[(n-1u)*95u/100u]:0u,n?selected.back():0u,
      hist[0],hist[1],hist[2],hist[3],hist[4],hist[5],hist[6]);
  if(invalid || active)throw std::runtime_error("Mithril sampled row accounting invariant failed");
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
  const uint32_t phase=static_cast<uint32_t>(d.generation%d.sample_stride);
  const uint32_t sampled_rows=mithril_domain_selected_count(d);
  const uint32_t queued_rows=d.budget==2u?sampled_rows:d.rows;
  // One sampled owner per warp means four claims per 128-thread block, rather
  // than 32.  Use enough blocks to hide PRP latency on all 82 SMs.
  const uint32_t claims_per_block=d.budget==2u?4u:32u;
  const uint32_t blocks=std::min<uint32_t>((queued_rows+claims_per_block-1u)/claims_per_block,
      static_cast<uint32_t>(sms*resident));
  initialize_sparse_crt_queue<<<1u,1u>>>(d.queue,d.generation,queued_rows);CUDA_CHECK(cudaGetLastError());
  if(d.budget==2u){
    // Private X021: unbiased one-in-ten terminal-row sample.  The other
    // rows are explicitly Skipped; they must never be published as Empty.
    AstraG2Domain sampled=d;
    sampled.budget=UINT32_MAX;
    mark_unselected_as_skipped<<<(d.rows+255u)/256u,256u>>>(sampled);
    CUDA_CHECK(cudaGetLastError());
    static thread_local MithrilSplitScratch split;
    split.ensure(std::max<uint32_t>(1u,sampled_rows));
    if(!sampled_rows){
      if(sampled.minimal_witness_owners){
        CUDA_CHECK(cudaMemset(split.conservation,0,2u*sizeof(uint32_t)));
        mithril_guard_decision_rows<<<(d.rows+127u)/128u,128u>>>(sampled,split.conservation);
        CUDA_CHECK(cudaGetLastError());
        mithril_guard_decision_totals<<<1u,1u>>>(sampled,split.conservation);
        CUDA_CHECK(cudaGetLastError());
      }
      return;
    }
    std::unique_ptr<MithrilSplitShadow> golden;
    if(!split.verified){
      golden=std::make_unique<MithrilSplitShadow>(sampled);
      golden->d.minimal_witness_owners=0u; // Keep the incumbent independent schedule.
      astra_group_refill_g4<<<blocks,kBlockThreads>>>(golden->d);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaMemset(split.count,0,sizeof(uint32_t)));
    if(!golden && mithril_fused_grid_active() && mithril_paired_prefix_active()) {
      // Both prefix and tail are owned by one rendezvous. The kernel boundary
      // orders compacted tail counts without a grid-wide in-kernel barrier.
      mithril_launch_fused_grid(sampled,split.rows,split.count,blocks,sampled_rows);
    }else{
      mithril_prefix_four<<<(sampled_rows+31u)/32u,kBlockThreads>>>(
          sampled,sampled_rows,split.rows,split.count);
      CUDA_CHECK(cudaGetLastError());
      if(golden || !mithril_fused_grid_active())
        astra_group_refill_g4<<<blocks,kBlockThreads>>>(sampled,split.rows,split.count);
      else mithril_launch_fused_grid(sampled,split.rows,split.count,blocks);
    }
    if(sampled.minimal_witness_owners){
      CUDA_CHECK(cudaMemset(split.conservation,0,2u*sizeof(uint32_t)));
      mithril_guard_decision_rows<<<(d.rows+127u)/128u,128u>>>(sampled,split.conservation);
      CUDA_CHECK(cudaGetLastError());
      mithril_guard_decision_totals<<<1u,1u>>>(sampled,split.conservation);
      CUDA_CHECK(cudaGetLastError());
    }
    if(golden){
      if(sampled.minimal_witness_owners)
        mithril_compare_decisions<<<(d.rows+127u)/128u,128u>>>(sampled,golden->d);
      else mithril_compare_split<<<(d.rows+127u)/128u,128u>>>(sampled,golden->d);
      CUDA_CHECK(cudaGetLastError());
      uint32_t errors=0u,tests=0u,tails=0u;
      CUDA_CHECK(cudaMemcpy(&errors,d.errors,sizeof(uint32_t),cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&tests,d.tests,sizeof(uint32_t),cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&tails,split.count,sizeof(uint32_t),cudaMemcpyDeviceToHost));
      if(errors)throw std::runtime_error("Mithril split/decision conservation oracle mismatch");
      std::fprintf(stderr,"[mithril-split] parity_rows=%u stride=%u selected=%u tails=%u prp=%u errors=0 owners=%u oracle=%s\n",
          d.rows,d.sample_stride,sampled_rows,tails,tests,sampled.minimal_witness_owners,
          sampled.minimal_witness_owners?"decision-semantic":"historical-exact");
      split.verified=true;
    }
  }else astra_group_refill_g4<<<blocks,kBlockThreads>>>(d);
  CUDA_CHECK(cudaGetLastError());
  mithril_observe_rows(d);
}
