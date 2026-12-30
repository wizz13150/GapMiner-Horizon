// X057: exact X056 factor-event geometry inside the actual executor.
// Preserve real descriptor ranks, frozen admission and final bitmap semantics.
inline bool mithril_factor_lattice_enabled(){
 static const bool enabled=[](){const char* p=std::getenv("GAPMINER_MITHRIL_FACTOR_LATTICE");
  if(!p||!*p||std::strcmp(p,"0")==0)return false;
  if(std::strcmp(p,"1")==0)return true;
  throw std::runtime_error("Factor lattice must be 0 or 1");}();return enabled;
}
__device__ __forceinline__ int64_t mithril_lattice_floor(int64_t n,int64_t d){
 return n>=0?n/d:-((-n+d-1)/d);
}
__device__ __forceinline__ int64_t mithril_lattice_ceil(int64_t n,int64_t d){return -mithril_lattice_floor(-n,d);}
__global__ void mithril_lattice_lookup(const uint32_t* offsets,uint32_t ranks,
 uint32_t window,int32_t* lookup,uint2* bounds){
 // Single block. Lookup is initialized to -1 in the same per-thread stream.
 if(threadIdx.x==0){bounds->x=window;bounds->y=0;}
 __syncthreads();
 for(uint32_t rank=threadIdx.x;rank<ranks;rank+=blockDim.x){
  const uint32_t offset=offsets[rank];
  if(offset>=window){asm("trap;");return;}
  if(atomicCAS(lookup+offset,-1,static_cast<int32_t>(rank))!=-1){asm("trap;");return;}
  atomicMin(&bounds->x,offset);atomicMax(&bounds->y,offset);
 }
}
__global__ void mithril_prepare_lattice(const uint32_t* primes,const uint32_t* steps,
 uint32_t first,uint32_t end,int4* bases){
 const uint32_t i=first+blockIdx.x*blockDim.x+threadIdx.x;if(i>=end)return;
 const int64_t p=primes[i];
 if(p<=11318||p>=8000000||!steps[i]||steps[i]>=p){asm("trap;");return;}
 int64_t ux=1,uy=-int64_t(steps[i]),vx=0,vy=p;unsigned iterations=0;
 while(true){
  int64_t un=ux*ux+uy*uy,vn=vx*vx+vy*vy;
  if(un>vn){const int64_t x=ux,y=uy;ux=vx;uy=vy;vx=x;vy=y;un=vn;}
  if(!un){asm("trap;");return;}
  const int64_t dot=ux*vx+uy*vy,q=mithril_lattice_floor(2*dot+un,2*un);
  if(!q)break;
  vx-=q*ux;vy-=q*uy;
  if(++iterations>96){asm("trap;");return;}
 }
 const int64_t det=ux*vy-uy*vx;
 if((det!=p&&det!=-p)||(ux*steps[i]+uy)%p||(vx*steps[i]+vy)%p){asm("trap;");return;}
 if(det<0){vx=-vx;vy=-vy;}
 bases[i]=make_int4(int(ux),int(uy),int(vx),int(vy));
}
__global__ void mithril_mark_selected_lattice(const uint32_t* primes,
 const uint32_t* inverses,const int4* bases,const uint32_t* base,
 const uint32_t* offsets,const int32_t* lookup,const uint2* bounds,
 const uint32_t* admitted,uint32_t* bitmap,uint32_t first,uint32_t end,
 uint32_t rows,uint32_t ranks,uint32_t words,uint32_t window){
 const uint32_t i=first+blockIdx.x*blockDim.x+threadIdx.x;if(i>=end)return;
 const int64_t p=primes[i],origin=base[i]?p-base[i]:0;
 const int4 basis=bases[i];
 int64_t amin=INT64_MAX,amax=INT64_MIN,bmin=INT64_MAX,bmax=INT64_MIN;
 const uint2 extent=*bounds;
 for(int k=0;k<4;k++){
  const int64_t x=(k&1)?rows-1:0,y=((k&2)?extent.y:extent.x)-origin;
  const int64_t a=int64_t(basis.w)*x-int64_t(basis.z)*y,b=-int64_t(basis.y)*x+int64_t(basis.x)*y;
  amin=a<amin?a:amin;amax=a>amax?a:amax;bmin=b<bmin?b:bmin;bmax=b>bmax?b:bmax;
 }
 const int64_t alo=mithril_lattice_ceil(amin,p),ahi=mithril_lattice_floor(amax,p),
               blo=mithril_lattice_ceil(bmin,p),bhi=mithril_lattice_floor(bmax,p);
 if(ahi<alo||bhi<blo)return;
 const uint64_t probes=uint64_t(ahi-alo+1)*uint64_t(bhi-blo+1);
 if(probes>16384){
  const uint32_t inv=inverses[i];if(!inv){asm("trap;");return;}
  for(uint32_t rank=0;rank<ranks;rank++){
   const uint32_t value=uint32_t((uint64_t(base[i])+offsets[rank])%uint32_t(p));
   const uint32_t initial=uint32_t(uint64_t(p-value)*inv%uint32_t(p));
   for(uint64_t row=initial;row<rows;row+=p)if(!admitted||admitted[row])atomicOr(bitmap+row*words+rank/32,1u<<(rank%32));
  }
  return;
 }
 for(int64_t a=alo;a<=ahi;a++){
  int64_t row=a*basis.x+blo*basis.z,offset=origin+a*basis.y+blo*basis.w;
  for(int64_t b=blo;b<=bhi;b++,row+=basis.z,offset+=basis.w){
   if(row<0||row>=rows||offset<0||offset>=window||(admitted&&!admitted[row]))continue;
   const int32_t rank=lookup[offset];
   if(rank>=0)atomicOr(bitmap+size_t(row)*words+uint32_t(rank)/32,1u<<(uint32_t(rank)%32));
  }
 }
}
