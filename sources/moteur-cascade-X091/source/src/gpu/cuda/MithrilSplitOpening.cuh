// Preserve X023's selected rows and candidate order. Pack the short opening,
// then compact unfinished owners entirely on GPU for the existing G4 tail.
__device__ __forceinline__ void mithril_prefix_four_body(AstraG2Domain d,uint32_t selected_count,
                                   uint32_t* tail_rows,uint32_t* tail_count,uint32_t local_block) {
  const uint32_t lane=threadIdx.x&31u,gl=lane&3u,leader=lane&~3u;
  const uint32_t mask=0xfu<<leader;
  const uint32_t instance=(local_block*kBlockThreads+threadIdx.x)/4u;
  const uint32_t row=instance<selected_count?mithril_domain_ticket_row(d,instance):d.rows;
  bool valid=instance<selected_count && row<d.rows;
  const uint32_t count=valid?d.counts[row]:0u;
  if(valid && (d.generations[row]!=d.generation ||
      (count && d.dispositions[row]!=kSparseCrtRowActive))){
    if(gl==0u)atomicAdd(d.errors,1u);valid=false;
  }
  bool hit=false;uint32_t done=0u;
  for(uint32_t cursor=0u;cursor<4u;++cursor){
    bool tested=false;
    if(valid && !hit && cursor<count){
      const CandidateDescriptor descriptor=d.descriptors[d.offsets[row]+cursor];
      if(descriptor.reserved!=row || descriptor.offset>=d.window){
        if(gl==0u)atomicAdd(d.errors,1u);valid=false;
      }else{
        bool probable=evaluate_base_two_windowed<768u,4u,5u,true,false,false,false,true,true>(
            d.report,d.base,d.step,descriptor,instance,nullptr);
        probable=__shfl_sync(mask,probable?1u:0u,leader)!=0u;
        tested=true;++done;
        if(probable){
          hit=true;
          if(gl==0u){
            const uint32_t rank=d.ranks[descriptor.offset];
            if(rank>=d.rank_count)atomicAdd(d.errors,1u);
            else{atomicAdd(d.positives,1u);atomicOr(d.bitmaps+
              static_cast<size_t>(row)*d.bitmap_words+(rank>>5u),1u<<(rank&31u));}
          }
        }
      }
    }
    const uint32_t tested_mask=__ballot_sync(0xffffffffu,tested && gl==0u);
    if(lane==0u && tested_mask)atomicAdd(d.tests,__popc(tested_mask));
  }
  const bool tail=valid && !hit && done<count;
  if(valid && gl==0u){
    d.cursors[row]=done;d.remaining[row]=count-done;
    d.dispositions[row]=hit?kSparseCrtRowNonempty:
        (done==count?kSparseCrtRowEmpty:kSparseCrtRowActive);
  }
  // One atomic reservation per warp, not one per surviving owner.
  const uint32_t survivors=__ballot_sync(0xffffffffu,tail && gl==0u);
  uint32_t first=0u;
  if(lane==0u && survivors)first=atomicAdd(tail_count,__popc(survivors));
  first=__shfl_sync(0xffffffffu,first,0);
  if(tail && gl==0u){
    const uint32_t before=lane==0u?0u:__popc(survivors&((1u<<lane)-1u));
    if(first+before>=selected_count)atomicAdd(d.errors,1u);
    else tail_rows[first+before]=row;
  }
}

__global__ void mithril_prefix_four(AstraG2Domain d,uint32_t selected_count,
                                   uint32_t* tail_rows,uint32_t* tail_count) {
  mithril_prefix_four_body(d,selected_count,tail_rows,tail_count,blockIdx.x);
}

__global__ void mithril_disjoint_prefix_four(AstraG2Domain a,uint32_t a_selected,
    uint32_t* a_rows,uint32_t* a_count,uint32_t a_blocks,AstraG2Domain b,
    uint32_t b_selected,uint32_t* b_rows,uint32_t* b_count) {
  if(blockIdx.x<a_blocks)
    mithril_prefix_four_body(a,a_selected,a_rows,a_count,blockIdx.x);
  else mithril_prefix_four_body(b,b_selected,b_rows,b_count,blockIdx.x-a_blocks);
}

struct MithrilSplitScratch {
  uint32_t* rows=nullptr;uint32_t* count=nullptr;uint32_t capacity=0;
  uint32_t* conservation=nullptr;
  bool verified=false;
  ~MithrilSplitScratch(){cudaFree(rows);cudaFree(count);cudaFree(conservation);}
  void ensure(uint32_t n){
    if(n<=capacity)return;
    CUDA_CHECK(cudaFree(rows));rows=nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&rows),n*sizeof(uint32_t)));
    if(!count)CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&count),sizeof(uint32_t)));
    if(!conservation)CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&conservation),2u*sizeof(uint32_t)));
    capacity=n;
  }
};

struct MithrilSplitShadow {
  AstraG2Domain d{};std::vector<void*> allocations;
  void* clone(const void* source,size_t bytes){
    void* p=nullptr;CUDA_CHECK(cudaMalloc(&p,bytes));allocations.push_back(p);
    CUDA_CHECK(cudaMemcpy(p,source,bytes,cudaMemcpyDeviceToDevice));return p;
  }
  explicit MithrilSplitShadow(const AstraG2Domain& original):d(original){
    const size_t bytes=d.rows*sizeof(uint32_t);
    d.cursors=static_cast<uint32_t*>(clone(d.cursors,bytes));
    d.remaining=static_cast<uint32_t*>(clone(d.remaining,bytes));
    d.dispositions=static_cast<uint32_t*>(clone(d.dispositions,bytes));
    d.bitmaps=static_cast<uint32_t*>(clone(d.bitmaps,bytes*d.bitmap_words));
    d.queue=static_cast<SparseCrtQueueState*>(clone(d.queue,sizeof(*d.queue)));
    d.tests=static_cast<uint32_t*>(clone(d.tests,sizeof(uint32_t)));
    d.positives=static_cast<uint32_t*>(clone(d.positives,sizeof(uint32_t)));
    d.stale=static_cast<uint32_t*>(clone(d.stale,sizeof(uint32_t)));
    d.errors=static_cast<uint32_t*>(clone(d.errors,sizeof(uint32_t)));
  }
  ~MithrilSplitShadow(){for(void* p:allocations)cudaFree(p);}
};

__global__ void mithril_compare_split(AstraG2Domain actual,AstraG2Domain golden){
  const uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=actual.rows)return;
  bool equal=actual.cursors[row]==golden.cursors[row] &&
    actual.remaining[row]==golden.remaining[row] &&
    actual.dispositions[row]==golden.dispositions[row];
  for(uint32_t w=0;w<actual.bitmap_words;++w){
    const size_t pos=static_cast<size_t>(row)*actual.bitmap_words+w;
    equal=equal && actual.bitmaps[pos]==golden.bitmaps[pos];
  }
  if(!equal)atomicAdd(actual.errors,1u);
  if(row==0u && (*actual.tests!=*golden.tests ||
      *actual.positives!=*golden.positives || *actual.stale!=*golden.stale))
    atomicAdd(actual.errors,1u);
}

// X039 explicit weaker INTERNAL representation, unchanged decision semantics.
// The historical comparator above is retained verbatim for flag=0.
__global__ void mithril_compare_decisions(AstraG2Domain actual,AstraG2Domain golden){
  const uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=actual.rows)return;
  const uint32_t disposition=actual.dispositions[row];
  bool equal=actual.generations[row]==golden.generations[row] &&
      disposition==golden.dispositions[row];
  const bool nonempty=disposition==kSparseCrtRowNonempty;
  equal=equal && (nonempty? actual.cursors[row]<=golden.cursors[row]:
      (actual.cursors[row]==golden.cursors[row] && actual.remaining[row]==golden.remaining[row]));
  for(uint32_t w=0;w<actual.bitmap_words;++w){
    const size_t pos=static_cast<size_t>(row)*actual.bitmap_words+w;
    const uint32_t a=actual.bitmaps[pos],g=golden.bitmaps[pos];
    // Same ordered descriptors: every retained witness must already have
    // passed the unchanged reference predicate on the SAME row/rank.
    equal=equal && (nonempty? (a&~g)==0u:a==g);
  }
  if(!equal)atomicAdd(actual.errors,1u);
  if(row==0u && (*actual.tests>*golden.tests ||
      *actual.positives>*golden.positives || *actual.stale!=*golden.stale))
    atomicAdd(actual.errors,1u);
}

// Every runtime job retains exhaustive Empty and coherent physical counts.
// This checks conservation; it does not replace the shadow arithmetic oracle.
__global__ void mithril_guard_decision_rows(AstraG2Domain d,uint32_t* totals){
  const uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=d.rows)return;
  const uint32_t cursor=d.cursors[row],count=d.counts[row],remaining=d.remaining[row];
  const uint32_t disposition=d.dispositions[row];
  const bool selected=mithril_domain_selected(d,row);
  bool bad=d.generations[row]!=d.generation || cursor>count;
  uint32_t positive_bits=0u,matched=0u;
  for(uint32_t w=0;w<d.bitmap_words;++w)
    positive_bits+=__popc(d.bitmaps[static_cast<size_t>(row)*d.bitmap_words+w]);
  if(!selected){
    bad=bad || disposition!=kSparseCrtRowSkipped || cursor || remaining || positive_bits;
  }else{
    bad=bad || remaining!=count-cursor;
    if(disposition==kSparseCrtRowEmpty)bad=bad || cursor!=count || remaining || positive_bits;
    else if(disposition==kSparseCrtRowNonempty)bad=bad || !cursor || !positive_bits;
    else bad=true;
    // Verify every bit is backed by a tested, in-range survivor descriptor.
    // Do not rerun primality here: the producer and cold shadow already do it.
    for(uint32_t i=0u;i<cursor && i<count;++i){
      const CandidateDescriptor candidate=d.descriptors[d.offsets[row]+i];
      if(candidate.reserved!=row || candidate.offset>=d.window){bad=true;continue;}
      const uint32_t rank=d.ranks[candidate.offset];
      if(rank>=d.rank_count){bad=true;continue;}
      matched+=(d.bitmaps[static_cast<size_t>(row)*d.bitmap_words+(rank>>5u)]>>(rank&31u))&1u;
    }
    bad=bad || matched!=positive_bits;
    atomicAdd(totals,cursor);
  }
  atomicAdd(totals+1,positive_bits);
  if(bad)atomicAdd(d.errors,1u);
}
__global__ void mithril_guard_decision_totals(AstraG2Domain d,const uint32_t* totals){
  if(totals[0]!=*d.tests || totals[1]!=*d.positives || *d.stale)
    atomicAdd(d.errors,1u);
}
