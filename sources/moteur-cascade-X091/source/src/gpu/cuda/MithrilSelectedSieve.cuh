// X027: preserve the external row domain; do not sieve rows already selected
// for Skipped. The PRP base/step, descriptor hazard and row identity stay intact.
// Audit cadence changes only duplicate bitmap verification, never selection,
// Fermat decisions, or canonical result verification. Default keeps X028.
inline bool mithril_host_free_prefix_enabled() {
  static const bool enabled = []() {
    const char* value = std::getenv("GAPMINER_MITHRIL_HOST_FREE_PREFIX");
    if (value == nullptr || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    throw std::runtime_error("Mithril host-free prefix must be exactly 0 or 1");
  }();
  return enabled;
}

inline uint32_t mithril_audit_epoch_group() {
  static const uint32_t value=[](){
    const char* p=std::getenv("GAPMINER_MITHRIL_AUDIT_EPOCH_GROUP");
    if(!p || !*p)return 1u;
    if(std::strcmp(p,"1")==0)return 1u;
    if(std::strcmp(p,"16")==0)return 16u;
    throw std::runtime_error("Mithril audit epoch group must be 1 or 16");
  }();
  return value;
}

inline uint32_t mithril_selection_stride() {
  static const uint32_t value=[](){
    const char* p=std::getenv("GAPMINER_MITHRIL_SELECTION_STRIDE");
    if(!p || !*p)return 10u;
    char* end=nullptr;const unsigned long parsed=std::strtoul(p,&end,10);
    if(!end || *end || (parsed!=1u && parsed!=5u && parsed!=10u && parsed!=20u && parsed!=50u && parsed!=100u))
      throw std::runtime_error("Mithril selection stride must be 1,5,10,20,50,100");
    return static_cast<uint32_t>(parsed);
  }();
  return value;
}

__global__ void mithril_mark_selected_small(
    const uint32_t* primes,const uint32_t* bases,const uint32_t* steps,
    uint32_t first,uint32_t end,uint32_t rows,uint32_t phase,uint32_t stride,
    const uint32_t* ranks,uint32_t window,uint32_t rank_count,
    uint32_t words,uint32_t* bitmaps) {
  const uint32_t pi=first+blockIdx.x*blockDim.x+threadIdx.x;
  const uint32_t row=phase+stride*blockIdx.y;
  if(pi>=end || row>=rows)return;
  const uint32_t p=primes[pi];
  const uint32_t residue=static_cast<uint32_t>((static_cast<uint64_t>(bases[pi])+
      static_cast<uint64_t>(row)*steps[pi])%p);
  for(uint32_t offset=residue? p-residue:0u;offset<window;offset+=p){
    const uint32_t rank=ranks[offset];
    if(rank!=kInvalidSparseCrtRank && rank<rank_count)
      atomicOr(bitmaps+static_cast<size_t>(row)*words+(rank>>5u),1u<<(rank&31u));
  }
}

__global__ void mithril_mark_selected_euclid(
    const uint32_t* primes,const uint32_t* bases,const uint32_t* steps,
    uint32_t first,uint32_t end,uint32_t rows,uint32_t phase,uint32_t stride,
    const uint32_t* ranks,uint32_t window,uint32_t rank_count,
    uint32_t words,uint32_t* bitmaps) {
  const uint32_t pi=first+blockIdx.x*blockDim.x+threadIdx.x;
  if(pi>=end || rows<=phase)return;
  const uint32_t p=primes[pi],old_step=steps[pi];
  const uint32_t count=1u+(rows-1u-phase)/stride;
  const uint32_t step=static_cast<uint32_t>(static_cast<uint64_t>(old_step)*stride%p);
  const uint32_t base=static_cast<uint32_t>((static_cast<uint64_t>(bases[pi])+
      static_cast<uint64_t>(phase)*old_step)%p);
  if(step==0u){
    for(uint32_t j=0u;j<count;++j)
      for(uint32_t off=base?p-base:0u;off<window;off+=p){
        const uint32_t rank=ranks[off];
        if(rank!=kInvalidSparseCrtRank && rank<rank_count)
          atomicOr(bitmaps+static_cast<size_t>(phase+stride*j)*words+(rank>>5u),1u<<(rank&31u));
      }
    return;
  }
  const uint32_t limit=window-1u;
  uint32_t modulo=static_cast<uint32_t>((static_cast<uint64_t>(base)+limit)%p);
  const uint32_t initial=modulo;
  uint32_t j=0u;
  while(j<count){
    if(modulo<=limit){
      const uint32_t rank=ranks[limit-modulo];
      if(rank!=kInvalidSparseCrtRank && rank<rank_count)
        atomicOr(bitmaps+static_cast<size_t>(phase+stride*j)*words+(rank>>5u),1u<<(rank&31u));
      if(++j>=count)return;
      modulo+=step;if(modulo>=p)modulo-=p;
    }else{
      const uint32_t low=p-modulo;
      j+=modulo_search_euclid_u32(p,step,low,low+limit);
      if(j>=count)return;
      modulo=static_cast<uint32_t>((static_cast<uint64_t>(step)*j+initial)%p);
    }
  }
}
