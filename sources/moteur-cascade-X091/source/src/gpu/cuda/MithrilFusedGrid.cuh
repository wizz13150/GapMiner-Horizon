// Included inside the pipeline namespace, after the device kernels.
// X037: optional paired prefix, then the X036 disjoint tail. Each stage has
// its own cohort; a prefix miss runs solo then retains the X036 tail rendezvous.
// Each job is owned by exactly one SOLO or PAIRED
// launch; selection, arithmetic and terminal outcomes are unchanged.
inline bool mithril_fused_grid_active() {
#if defined(_WIN32)
  static const bool production=[](){
    const char* v=std::getenv("GAPMINER_MITHRIL_OPPORTUNISTIC_GRID");
    return v&&std::strcmp(v,"1")==0;
  }();
  if(production)return true;
  static const bool available=[](){
    const char* v=std::getenv("GAPMINER_MITHRIL_FUSED_GRID");
    return v&&std::strcmp(v,"1")==0;
  }();
  if(!available)return false;
  char flag[3]={};
  return GetEnvironmentVariableA("GAPMINER_MITHRIL_FUSION_ACTIVE",flag,3)==1 &&
      flag[0]=='1';
#else
  return false;
#endif
}

inline bool mithril_paired_prefix_active(){
  static const bool value=[](){const char* p=std::getenv("GAPMINER_MITHRIL_PAIRED_PREFIX");return p&&std::strcmp(p,"1")==0;}();
  return value;
}
inline uint32_t mithril_fusion_wait_us(){
  static const uint32_t value=[](){
    const char* v=std::getenv("GAPMINER_MITHRIL_FUSION_WAIT_US");
    if(!v||!*v)return 4000u;
    char* end=nullptr;const unsigned long n=std::strtoul(v,&end,10);
    if(!end||*end||n>20000u)throw std::runtime_error("Fusion wait must be 0..20000 us");
    return static_cast<uint32_t>(n);
  }();
  return value;
}

struct MithrilFusionStats {
  uint64_t jobs=0,paired=0,solo_timeout=0,solo_incompatible=0,wait_ns=0,max_wait_ns=0;
  void record(bool pair,bool incompatible,std::chrono::steady_clock::time_point start,bool prefix=false){
    const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-start).count();
    ++jobs;if(pair)++paired;else if(incompatible)++solo_incompatible;else ++solo_timeout;
    wait_ns+=static_cast<uint64_t>(elapsed);
    max_wait_ns=std::max(max_wait_ns,static_cast<uint64_t>(elapsed));
    if(jobs==1u||(jobs%64u)==0u)
      std::fprintf(stderr,"[mithril-fusion] stage=%s jobs=%llu paired=%llu solo_timeout=%llu solo_incompatible=%llu host_schedule_ns=%llu max_host_schedule_ns=%llu budget_us=%u\n",
          prefix?"prefix-tail":"tail",
          static_cast<unsigned long long>(jobs),static_cast<unsigned long long>(paired),
          static_cast<unsigned long long>(solo_timeout),static_cast<unsigned long long>(solo_incompatible),
          static_cast<unsigned long long>(wait_ns),static_cast<unsigned long long>(max_wait_ns),mithril_fusion_wait_us());
  }
};

struct MithrilFusionSlot {
  AstraG2Domain d{};
  uint32_t* rows=nullptr;
  uint32_t* count=nullptr;
  uint32_t blocks=0u,selected=0u;
  int device=-1;
  cudaEvent_t ready=nullptr,done=nullptr;
  ~MithrilFusionSlot(){if(ready)cudaEventDestroy(ready);if(done)cudaEventDestroy(done);}
  void ensure(){
    if(!ready)CUDA_CHECK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    if(!done)CUDA_CHECK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
  }
};
struct MithrilFusionRound {
  MithrilFusionSlot* first=nullptr;
  bool published=false,acknowledged=false;
  std::exception_ptr error;
};
struct MithrilFusionCohort {
  std::mutex mutex;
  std::condition_variable cv;
  std::shared_ptr<MithrilFusionRound> waiting;
};

inline bool mithril_fusion_compatible(const MithrilFusionSlot& a,const MithrilFusionSlot& b){
  const auto& d=b.d;
  return &a!=&b && a.device==b.device && ((a.selected!=0u)==(b.selected!=0u)) && a.blocks && b.blocks &&
      a.blocks<=UINT32_MAX-b.blocks && a.d.queue!=d.queue && a.d.errors!=d.errors &&
      a.d.tests!=d.tests && a.d.report!=d.report && a.rows!=b.rows && a.count!=b.count &&
      a.d.cursors!=d.cursors && a.d.remaining!=d.remaining &&
      a.d.dispositions!=d.dispositions && a.d.positives!=d.positives &&
      a.d.bitmaps!=d.bitmaps && a.d.stale!=d.stale && a.d.generations!=d.generations &&
      a.d.descriptors!=d.descriptors && a.d.offsets!=d.offsets && a.d.counts!=d.counts &&
      a.d.base!=d.base && a.d.step!=d.step;
}

// X040: an opt-in, bounded READY cohort. No buffer changes owner until SEAL;
// after SEAL every participant must wait for publication and acknowledge it.
inline uint32_t mithril_fusion_jobs(){
  static const uint32_t n=[](){
    const char* p=std::getenv("GAPMINER_MITHRIL_FUSION_JOBS");
    if(!p||!*p||std::strcmp(p,"0")==0)return 0u; // incumbent two-job path
    for(uint32_t k:{1u,2u,4u,8u})if(std::strcmp(p,std::to_string(k).c_str())==0)return k;
    throw std::runtime_error("X040 fusion jobs must be 0,1,2,4,8");
  }();return n;
}
struct MithrilDeviceBatch {
  AstraG2Domain domains[8];
  uint32_t* rows[8];uint32_t* counts[8];
  uint32_t selected[8],prefix_blocks[8],tail_blocks[8],size;
};
static_assert(sizeof(MithrilDeviceBatch)<=4096u,"CUDA kernel parameter budget");
__global__ void mithril_n_prefix(MithrilDeviceBatch batch){
  const uint32_t j=blockIdx.x%batch.size,local=blockIdx.x/batch.size;
  if(local<batch.prefix_blocks[j])mithril_prefix_four_body(batch.domains[j],batch.selected[j],
      batch.rows[j],batch.counts[j],local);
}
__global__ void mithril_n_g4(MithrilDeviceBatch batch){
  // Interleave jobs, not contiguous whole-job grids. A first resident wave
  // must be able to draw owners from every job; idle blocks of job0 must not
  // stand in front of all the useful blocks of job1. Padding only emits no-ops.
  const uint32_t j=blockIdx.x%batch.size,local=blockIdx.x/batch.size;
  if(local<batch.tail_blocks[j])astra_group_refill_g4_body(batch.domains[j],batch.rows[j],
      batch.counts[j],local);
}
#include "MithrilReadyDeadline.h"
struct MithrilBatchRound {
  MithrilFusionSlot* slots[8]={};uint32_t size=0,acks=0;
  bool sealed=false,published=false;
  std::chrono::steady_clock::time_point deadline;
  std::chrono::steady_clock::time_point admitted_at,sealed_at;
  uint64_t max_pre_admit_ns=0,max_event_record_ns=0;
  bool sealed_full=false;
  std::exception_ptr error;
};
struct MithrilBatchCohort {
  std::mutex mutex;std::condition_variable cv;std::shared_ptr<MithrilBatchRound> waiting;
};
inline void mithril_launch_n_grid(const AstraG2Domain& d,uint32_t* rows,
    uint32_t* count,uint32_t blocks,uint32_t selected_count){
  static MithrilBatchCohort prefix_cohort,tail_cohort;
  auto& cohort=selected_count?prefix_cohort:tail_cohort;
  static thread_local MithrilFusionSlot slot;
  const auto started=std::chrono::steady_clock::now();
  const uint32_t target=mithril_fusion_jobs();
  const auto solo=[&](){
    if(selected_count){
      mithril_prefix_four<<<(selected_count+31u)/32u,kBlockThreads,0,cudaStreamPerThread>>>(d,selected_count,rows,count);
      CUDA_CHECK(cudaGetLastError());
      if(target>1u){mithril_launch_n_grid(d,rows,count,blocks,0u);return;}
    }
    astra_group_refill_g4<<<blocks,kBlockThreads,0,cudaStreamPerThread>>>(d,rows,count);
    CUDA_CHECK(cudaGetLastError());
  };
  if(target==1u){solo();return;}
  slot.ensure();slot.d=d;slot.rows=rows;slot.count=count;
  slot.blocks=blocks;slot.selected=selected_count;
  CUDA_CHECK(cudaGetDevice(&slot.device));
  const auto event_started=std::chrono::steady_clock::now();
  CUDA_CHECK(cudaEventRecord(slot.ready,cudaStreamPerThread));
  const auto event_returned=std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(cohort.mutex);
  if(cohort.waiting){
    uint64_t total=blocks;
    for(uint32_t i=0;i<cohort.waiting->size;++i){
      const auto* p=cohort.waiting->slots[i];total+=p->blocks;
      if(!mithril_fusion_compatible(*p,slot)||total>UINT32_MAX){
        lock.unlock();solo();
        std::fprintf(stderr,"[mithril-n-fusion] stage=%s size=1 reason=incompatible target=%u\n",selected_count?"prefix-tail":"tail",target);return;
      }
    }
  }else{
    cohort.waiting=std::make_shared<MithrilBatchRound>();
    cohort.waiting->admitted_at=std::chrono::steady_clock::now();
    cohort.waiting->deadline=mithril_ready_deadline(cohort.waiting->admitted_at,mithril_fusion_wait_us());
  }
  const auto round=cohort.waiting;
  round->max_pre_admit_ns=std::max(round->max_pre_admit_ns,static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count()));
  round->max_event_record_ns=std::max(round->max_event_record_ns,static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(event_returned-event_started).count()));
  if(round->size>=target||round->sealed)throw std::runtime_error("X040 invalid READY round");
  round->slots[round->size++]=&slot;
  bool leader=false;
  if(round->size==target){round->sealed=true;round->sealed_full=true;round->sealed_at=std::chrono::steady_clock::now();cohort.waiting.reset();leader=true;cohort.cv.notify_all();}
  else if(!cohort.cv.wait_until(lock,round->deadline,[&]{return round->sealed;})){
    // This same lock protects admission, deadline closure and removal. There
    // is one leader even when several participants reach the deadline together.
    if(cohort.waiting!=round)throw std::runtime_error("X040 lost READY ownership");
    round->sealed=true;round->sealed_at=std::chrono::steady_clock::now();cohort.waiting.reset();leader=true;cohort.cv.notify_all();
  }
  if(!leader){
    cohort.cv.wait(lock,[&]{return round->published;});
    auto error=round->error;lock.unlock();
    if(!error){try{CUDA_CHECK(cudaStreamWaitEvent(cudaStreamPerThread,slot.done,0));}catch(...){error=std::current_exception();}}
    if(error)(void)cudaDeviceSynchronize();
    lock.lock();if(error&&!round->error)round->error=error;++round->acks;
    lock.unlock();cohort.cv.notify_all();
    if(error)std::rethrow_exception(error);return;
  }
  lock.unlock();
  std::exception_ptr error;
  try{
    if(round->size==1u){solo();}
    else{
      MithrilDeviceBatch batch{};batch.size=round->size;
      uint32_t prefixes=0u,tails=0u;
      for(uint32_t i=0;i<round->size;++i){
        auto* p=round->slots[i];
        for(uint32_t k=0;k<i;++k)if(!mithril_fusion_compatible(*round->slots[k],*p))throw std::runtime_error("X040 ownership changed after SEAL");
        CUDA_CHECK(cudaStreamWaitEvent(cudaStreamPerThread,p->ready,0));
        batch.domains[i]=p->d;batch.rows[i]=p->rows;batch.counts[i]=p->count;
        batch.selected[i]=p->selected;batch.prefix_blocks[i]=(p->selected+31u)/32u;
        batch.tail_blocks[i]=p->blocks;
        prefixes=std::max(prefixes,batch.prefix_blocks[i]);tails=std::max(tails,p->blocks);
      }
      if(prefixes>UINT32_MAX/batch.size||tails>UINT32_MAX/batch.size)throw std::runtime_error("X040 padded grid overflow");
      prefixes*=batch.size;tails*=batch.size;
      if(selected_count){mithril_n_prefix<<<prefixes,kBlockThreads,0,cudaStreamPerThread>>>(batch);CUDA_CHECK(cudaGetLastError());}
      mithril_n_g4<<<tails,kBlockThreads,0,cudaStreamPerThread>>>(batch);CUDA_CHECK(cudaGetLastError());
      for(uint32_t i=0;i<round->size;++i)if(round->slots[i]!=&slot)
        CUDA_CHECK(cudaEventRecord(round->slots[i]->done,cudaStreamPerThread));
    }
  }catch(...){error=std::current_exception();(void)cudaDeviceSynchronize();}
  lock.lock();round->error=error;round->published=true;cohort.cv.notify_all();
  cohort.cv.wait(lock,[&]{return round->acks+1u==round->size;});
  error=round->error;lock.unlock();
  if(error)std::rethrow_exception(error);
  const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
  const auto admitted_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(round->sealed_at-round->admitted_at).count();
  std::fprintf(stderr,"[mithril-n-fusion] stage=%s size=%u target=%u host_schedule_ns=%llu budget_us=%u batch_bytes=%llu admitted_to_seal_ns=%llu max_pre_admit_ns=%llu max_event_record_ns=%llu seal_reason=%s\n",
      selected_count?"prefix-tail":"tail",round->size,target,static_cast<unsigned long long>(ns),mithril_fusion_wait_us(),static_cast<unsigned long long>(sizeof(MithrilDeviceBatch)),
      static_cast<unsigned long long>(admitted_ns),static_cast<unsigned long long>(round->max_pre_admit_ns),static_cast<unsigned long long>(round->max_event_record_ns),round->sealed_full?"full":"deadline");
}

inline void mithril_launch_fused_grid(const AstraG2Domain& d,
    uint32_t* rows,uint32_t* count,uint32_t blocks,uint32_t selected_count=0u) {
  if(mithril_fusion_jobs()){mithril_launch_n_grid(d,rows,count,blocks,selected_count);return;}
  static MithrilFusionCohort prefix_cohort,tail_cohort;
  auto& cohort=selected_count?prefix_cohort:tail_cohort;
  static thread_local MithrilFusionSlot slot;
  static thread_local MithrilFusionStats prefix_stats,tail_stats;
  auto& stats=selected_count?prefix_stats:tail_stats;
  const auto started=std::chrono::steady_clock::now();
  slot.ensure();
  slot.d=d;slot.rows=rows;slot.count=count;slot.blocks=blocks;slot.selected=selected_count;
  CUDA_CHECK(cudaGetDevice(&slot.device));
  // All producer writes (either prefix inputs or its finished tail list)
  // precede this event in the same PTDS stream.
  CUDA_CHECK(cudaEventRecord(slot.ready,cudaStreamPerThread));
  const auto solo=[&](bool incompatible){
    if(selected_count){
      mithril_prefix_four<<<(selected_count+31u)/32u,kBlockThreads,0,cudaStreamPerThread>>>(d,selected_count,rows,count);
      CUDA_CHECK(cudaGetLastError());stats.record(false,incompatible,started,true);
      // Prefix ownership was withdrawn before this call. No peer still holds
      // this TLS slot; re-recording ready now follows the solo prefix in PTDS.
      mithril_launch_fused_grid(d,rows,count,blocks,0u);
    }else{
      astra_group_refill_g4<<<blocks,kBlockThreads,0,cudaStreamPerThread>>>(d,rows,count);
      CUDA_CHECK(cudaGetLastError());stats.record(false,incompatible,started);
    }
  };
  std::unique_lock<std::mutex> lock(cohort.mutex);
  if(cohort.waiting && !mithril_fusion_compatible(*cohort.waiting->first,slot)){
    // Leave the other READY job untouched. This job takes the SOLO transition.
    lock.unlock();
    solo(true);return;
  }
  if(!cohort.waiting){
    const auto round=std::make_shared<MithrilFusionRound>();
    round->first=&slot;
    cohort.waiting=round;
    const bool ready=cohort.cv.wait_until(lock,started+std::chrono::microseconds(mithril_fusion_wait_us()),
        [&]{return round->published;});
    if(!ready){
      // A claimed slot is published by the leader while holding this mutex.
      // Never destroy buffers while a leader may still be launching.
      if(cohort.waiting==round){
        cohort.waiting.reset();
        // Exclusive withdrawal under the same mutex as PAIRED claim. No
        // other caller can later launch this job; own PTDS preserves prefix.
        lock.unlock();
        solo(false);return;
      }
      // Claimed work cannot fall back without duplicating work. Its owner must
      // stay alive until publication; this is driver progress, not partner wait.
      cohort.cv.wait(lock,[&]{return round->published;});
    }
    auto error=round->error;
    lock.unlock();
    if(!error){
      try{CUDA_CHECK(cudaStreamWaitEvent(cudaStreamPerThread,slot.done,0));}
      catch(...){error=std::current_exception();}
    }
    if(error){(void)cudaDeviceSynchronize();}
    lock.lock();
    if(error)round->error=error;
    round->acknowledged=true;
    lock.unlock();cohort.cv.notify_all();
    if(error)std::rethrow_exception(error);
    stats.record(true,false,started,selected_count!=0u);return;
  }
  const auto round=cohort.waiting;
  MithrilFusionSlot* const first=round->first;
  cohort.waiting.reset();
  // This caller is the leader. Keep the first slot alive until publication;
  // its owner waits above and cannot return to the pipeline early.
  lock.unlock();
  std::exception_ptr error;
  try{
    if(!mithril_fusion_compatible(*first,slot))throw std::runtime_error("Fusion ownership changed after claim");
    CUDA_CHECK(cudaStreamWaitEvent(cudaStreamPerThread,first->ready,0));
    if(selected_count){
      const uint32_t first_prefix_blocks=(first->selected+31u)/32u;
      const uint32_t second_prefix_blocks=(selected_count+31u)/32u;
      mithril_disjoint_prefix_four<<<first_prefix_blocks+second_prefix_blocks,kBlockThreads,0,cudaStreamPerThread>>>(
          first->d,first->selected,first->rows,first->count,first_prefix_blocks,d,selected_count,rows,count);
      CUDA_CHECK(cudaGetLastError());
    }
    mithril_disjoint_g4<<<first->blocks+blocks,kBlockThreads,0,cudaStreamPerThread>>>(
        first->d,first->rows,first->count,first->blocks,d,rows,count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(first->done,cudaStreamPerThread));
  }catch(...){error=std::current_exception();(void)cudaDeviceSynchronize();}
  lock.lock();
  round->error=error;round->published=true;
  cohort.cv.notify_all();
  // Round state is heap-owned by both participants, unlike the reusable TLS
  // slot. A fast next job cannot erase this acknowledgement.
  cohort.cv.wait(lock,[&]{return round->acknowledged;});
  error=round->error;
  lock.unlock();
  if(error)std::rethrow_exception(error);
  stats.record(true,false,started,selected_count!=0u);
}
