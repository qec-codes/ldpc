// The check update that a warp or half a warp shares, with plain and compressed messages, NaN and signed zeros: the
// same bits as the reference.
#include "ldpc/decoders/bp/gpu/kernels/bp_device.cuh"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <limits>
#include <cstdint>
using ldpc::gpu::BpDevicePlan;
// The convergence check walks a row a warp only above sixteen edges a check: a
// sparse graph (59,746 edges over 5,732 checks) walks a row a thread,
// a detector error model (d9: 105,730 over 540) a row a warp.
static_assert(!ldpc::gpu::bp_mismatch_warp_rows(59746, 5732) && ldpc::gpu::bp_mismatch_warp_rows(105730, 540));
static_assert(!ldpc::gpu::bp_mismatch_warp_rows(16 * 100, 100) && ldpc::gpu::bp_mismatch_warp_rows(16 * 100 + 1, 100));
using ldpc::gpu::BpDeviceState;
void check(cudaError_t error) { if(error!=cudaSuccess){ std::fprintf(stderr,"%s\n",cudaGetErrorString(error)); std::exit(1); } }
template<class T> T* upload(const std::vector<T>& v) { T* p;check(cudaMalloc(&p,std::max(size_t(1),v.size())*sizeof(T)));if(!v.empty())check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p; }
// A wave of rows through the warp route; Compressed keeps the messages compressed (a warp a row).
template<bool Compressed> __global__ void rows(const BpDevicePlan<float>* plans,const BpDeviceState<float>* states,const unsigned char* const* targets,const ldpc::gpu::BpCheckStore<float>* stores=nullptr) {
 const unsigned i=blockIdx.x;
 if constexpr(Compressed){for(int j=threadIdx.x/32;j<plans[i].m;j+=blockDim.x/32)ldpc::gpu::bp_compressed_warp_row(plans[i],states[i],stores[i],targets[i],plans[i].order[j],threadIdx.x&31);}
 else ldpc::gpu::bp_horizontal_warp_wave(plans[i],states[i],targets[i],0,plans[i].m,threadIdx.x,blockDim.x);
}
// The lanes of one warp that bp_mismatch reports unsatisfied, row 0 alone unsatisfied: a lane a row gives
// one lane, a warp a row the warp's 32. This pins the rule where the check uses it.
__global__ void mismatch_lanes(BpDevicePlan<float> p,BpDeviceState<float> s,const unsigned char* syndrome,unsigned* lanes){
 if(ldpc::gpu::bp_mismatch(p,s,syndrome,threadIdx.x,32))atomicAdd(lanes,1u);
}
unsigned mismatch_lanes_of(int second_row_edges){
 std::vector<int> ptr{0,16,16+second_row_edges},ind(16+second_row_edges);for(size_t k=0;k<ind.size();++k)ind[k]=int(k);
 BpDevicePlan<float> p;p.m=2;p.n=p.e=ptr.back();p.csr_ptr=upload(ptr);p.csr_ind=upload(ind);
 BpDeviceState<float> s;s.hard=upload(std::vector<unsigned char>(p.n,0));
 const auto* syndrome=upload(std::vector<unsigned char>{1,0});auto* lanes=upload(std::vector<unsigned>{0});
 mismatch_lanes<<<1,32>>>(p,s,syndrome,lanes);unsigned out=0;check(cudaMemcpy(&out,lanes,sizeof out,cudaMemcpyDeviceToHost));
 for(const void*q:{(const void*)p.csr_ptr,(const void*)p.csr_ind,(const void*)s.hard,(const void*)syndrome,(const void*)lanes})check(cudaFree(const_cast<void*>(q)));return out;
}
struct Case { size_t bits,ptr,order,target;int m,n;float offset,norm,clamp; };
float value(int pattern,int i) {
 const float tiny=std::numeric_limits<float>::denorm_min(),max=std::numeric_limits<float>::max(),inf=std::numeric_limits<float>::infinity(),nan=std::numeric_limits<float>::quiet_NaN();
 switch(pattern){
 case 0:return 0;case 1:return i%2?-0.0f:0.0f;
 case 2:return (i%2?-1:1)*tiny*(i%7+1);
 case 3:return (i%2?-1:1)*max;
 case 4:return i%2?-inf:inf;case 5:return nan;
 case 6:{const float v[]={0,-0.0f,tiny,-tiny,max,-max,inf,-inf,nan,1,-1,.25f};return v[i%12];}
 case 7:return i%31==0?-.25f:1.f;
 case 8:return std::bit_cast<float>(uint32_t(0x00800000u+(uint32_t(i)*104729u)%0x7e000000u))*(i%2?-1:1);
 default:return float((i*19)%31-15)*.125f;
 }
}
int main(){int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
 if(mismatch_lanes_of(16)!=1||mismatch_lanes_of(17)!=32){std::fprintf(stderr,"convergence check rows: 16 edges a check a lane a row, 17 a warp a row\n");return 1;}
 std::vector<float> posterior,old;std::vector<int> ptr,ind,order;std::vector<unsigned char> targets;std::vector<Case> cases;
 const int degrees[]={0,1,2,7,8,9,31,32,33,63,64,65,257};
 for(int pattern=0;pattern<10;++pattern)for(int transform=0;transform<2;++transform)for(int shape=0;shape<15;++shape){
  std::vector<int> ds=shape<13?std::vector<int>{degrees[shape]}:std::vector<int>{0,1,33,65,2,257,31};
  // 47 rows of 0-16 edges (10.3 a row): two rows a warp at every width, the last warp half idle
  // beside a lone row of 14 edges.
  if(shape==14){ds.clear();for(int r=0;r<47;++r)ds.push_back(std::vector<int>{9,16,12,10,1,15,0,14,16,11}[(r+1)%10]);
   if(ldpc::gpu::bp_row_lanes(484,47,47,1024)!=16){std::fprintf(stderr,"half-warp rows untaken\n");return 1;}}
  Case c{posterior.size(),ptr.size(),order.size(),targets.size(),int(ds.size()),0,transform?.25f:0.f,transform?.75f:1.f,transform?2.f:0.f};
  ptr.push_back(0);
  for(int r=0;r<c.m;++r){order.push_back(r);targets.push_back((r+pattern+transform)%2);
   for(int k=0;k<ds[r];++k){posterior.push_back(value(pattern,c.n));old.push_back(pattern==9?float(c.n%3-1)*.25f:0.f);ind.push_back(c.n++);}
   ptr.push_back(c.n);
  }cases.push_back(c);
 }
 auto expected=posterior,expected_messages=old;
 for(const auto& c:cases)for(int r=0;r<c.m;++r){
  const int first=ptr[c.ptr+r],last=ptr[c.ptr+r+1];float min1=std::numeric_limits<float>::max(),min2=min1;int arg=-1;bool parity=targets[c.target+r];
  for(int k=first;k<last;++k){const float incoming=expected[c.bits+k]-expected_messages[c.bits+k],magnitude=std::fabs(incoming);parity^=ldpc::bp::negative_sign(incoming);if(magnitude<=min1){min2=min1;min1=magnitude;arg=k;}else if(magnitude<=min2)min2=magnitude;}
  // The row's minima clip at the GPU message bound (bp_device.cuh: d = INT_MAX).
  const float bound=ldpc::bp::message_bound<float>(std::numeric_limits<int>::max());min1=min1>bound?bound:min1;min2=min2>bound?bound:min2;
  for(int k=first;k<last;++k){const size_t at=c.bits+k;const float before=expected_messages[at],incoming=expected[at]-before;const float magnitude=k==arg?(last-first<=1?ldpc::bp::degree_one_min_sum_magnitude<float>():min2):min1;
   const float message=ldpc::bp::finish_signed_message(magnitude,parity!=ldpc::bp::negative_sign(incoming),c.offset,c.norm,c.clamp);expected_messages[at]=message;expected[at]+=message-before;
  }
 }
 float* post=upload(posterior);float* messages=upload(old);int* dp=upload(ptr);int* di=upload(ind);int* dor=upload(order);auto* dt=upload(targets);
 std::vector<BpDevicePlan<float>> plans;std::vector<BpDeviceState<float>> states;std::vector<const unsigned char*> target_views;
 for(const auto& c:cases){BpDevicePlan<float> p{};p.m=c.m;p.n=c.n;p.e=c.n;p.csr_ptr=dp+c.ptr;p.csr_ind=di+c.bits;p.order=dor+c.order;p.offset=c.offset;p.normalization=c.norm;p.clamp=c.clamp;plans.push_back(p);BpDeviceState<float>s{};s.posterior=post+c.bits;s.c2b=messages+c.bits;states.push_back(s);target_views.push_back(dt+c.target);}
 auto* dplans=upload(plans);auto* dstates=upload(states);auto* dtargets=upload(target_views);size_t checks=0,nans=0;uint64_t hash=1469598103934665603ULL;
 for(int width:{32,128,256,512,1024}){
  check(cudaMemcpy(post,posterior.data(),posterior.size()*sizeof(float),cudaMemcpyHostToDevice));check(cudaMemcpy(messages,old.data(),old.size()*sizeof(float),cudaMemcpyHostToDevice));rows<false><<<cases.size(),width>>>(dplans,dstates,dtargets);check(cudaGetLastError());check(cudaDeviceSynchronize());
  std::vector<float> actual(posterior.size()),actual_messages(old.size());check(cudaMemcpy(actual.data(),post,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));check(cudaMemcpy(actual_messages.data(),messages,actual_messages.size()*sizeof(float),cudaMemcpyDeviceToHost));
  for(int field=0;field<2;++field){const auto& a=field?actual_messages:actual;const auto& e=field?expected_messages:expected;for(size_t i=0;i<a.size();++i){++checks;uint32_t bits=std::bit_cast<uint32_t>(a[i]);if(std::isnan(e[i])&&std::isnan(a[i])){++nans;bits=0x7fc00000u;}else if(bits!=std::bit_cast<uint32_t>(e[i])){std::fprintf(stderr,"mismatch width%d field%d i%zu actual%x expected%x\n",width,field,i,bits,std::bit_cast<uint32_t>(e[i]));return 1;}hash=(hash^bits)*1099511628211ULL;}}
 }
 // The compressed message store against the per-edge one, on the device, bit for bit (NaN payloads
 // included): two iterations from +0 messages, so the second reads back every message the first wrote,
 // exotic values and signed zeros among them.
 std::vector<size_t> header_at,words_at;size_t headers=0,words=0;
 for(const auto& c:cases){header_at.push_back(headers);words_at.push_back(words);headers+=c.m;words+=ldpc::gpu::bp_message_sign_words(c.m,c.n);}
 ldpc::gpu::BpCheckMessages<float>* held;unsigned* held_signs;check(cudaMalloc(&held,std::max<size_t>(1,headers)*sizeof(*held)));check(cudaMalloc(&held_signs,std::max<size_t>(1,words)*sizeof(unsigned)));
 std::vector<BpDeviceState<float>> packed=states;std::vector<ldpc::gpu::BpCheckStore<float>> stores(cases.size());
 for(size_t i=0;i<cases.size();++i){packed[i].c2b=nullptr;stores[i]={held+header_at[i],held_signs+words_at[i]};}
 auto* dpacked=upload(packed);auto* dstores=upload(stores);const std::vector<float> zero(old.size(),0.f);size_t compressed=0;
 const auto iteration=[&](bool packed_store,int width){
  if(packed_store)rows<true><<<cases.size(),width>>>(dplans,dpacked,dtargets,dstores);else rows<false><<<cases.size(),width>>>(dplans,dstates,dtargets);
  check(cudaGetLastError());};
 for(int width:{32,128,256,512,1024}){
  check(cudaMemcpy(post,posterior.data(),posterior.size()*sizeof(float),cudaMemcpyHostToDevice));check(cudaMemcpy(messages,zero.data(),zero.size()*sizeof(float),cudaMemcpyHostToDevice));
  for(int s=0;s<2;++s)iteration(false,width);
  check(cudaDeviceSynchronize());std::vector<float> plain(posterior.size()),plain_messages(old.size());
  check(cudaMemcpy(plain.data(),post,plain.size()*sizeof(float),cudaMemcpyDeviceToHost));check(cudaMemcpy(plain_messages.data(),messages,plain_messages.size()*sizeof(float),cudaMemcpyDeviceToHost));
  const std::vector<ldpc::gpu::BpCheckMessages<float>> fresh(std::max<size_t>(1,headers),{0.f,0.f,-1});const std::vector<unsigned> clear(std::max<size_t>(1,words),0u);
  check(cudaMemcpy(post,posterior.data(),posterior.size()*sizeof(float),cudaMemcpyHostToDevice));check(cudaMemcpy(held,fresh.data(),fresh.size()*sizeof(*held),cudaMemcpyHostToDevice));check(cudaMemcpy(held_signs,clear.data(),clear.size()*sizeof(unsigned),cudaMemcpyHostToDevice));
  for(int s=0;s<2;++s)iteration(true,width);
  check(cudaDeviceSynchronize());std::vector<float> actual(posterior.size());std::vector<ldpc::gpu::BpCheckMessages<float>> rowsback(fresh.size());std::vector<unsigned> signsback(clear.size());
  check(cudaMemcpy(actual.data(),post,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));check(cudaMemcpy(rowsback.data(),held,rowsback.size()*sizeof(*held),cudaMemcpyDeviceToHost));check(cudaMemcpy(signsback.data(),held_signs,signsback.size()*sizeof(unsigned),cudaMemcpyDeviceToHost));
  for(size_t ci=0;ci<cases.size();++ci){const auto& c=cases[ci];for(int r=0;r<c.m;++r){const int first=ptr[c.ptr+r],last=ptr[c.ptr+r+1];const auto& h=rowsback[header_at[ci]+r];
   for(int k=first;k<last;++k){const size_t at=c.bits+k;const float magnitude=k==h.argmin?h.argmin_magnitude:h.magnitude;const unsigned word=signsback[words_at[ci]+(first>>5)+r+((k-first)>>5)];
    const float message=(word>>((k-first)&31))&1u?-magnitude:magnitude;++compressed;
    if(std::bit_cast<uint32_t>(message)!=std::bit_cast<uint32_t>(plain_messages[at])||std::bit_cast<uint32_t>(actual[at])!=std::bit_cast<uint32_t>(plain[at])){std::fprintf(stderr,"compressed mismatch width%d case%zu row%d edge%d\n",width,ci,r,k);return 1;}}}}
 }
 for(void*p:{(void*)post,(void*)messages,(void*)dp,(void*)di,(void*)dor,(void*)dt,(void*)dplans,(void*)dstates,(void*)dtargets,(void*)held,(void*)held_signs,(void*)dpacked,(void*)dstores})check(cudaFree(p));
 std::printf("%zu checks; %zu NaN-classification checks; %zu cases; %zu compressed edges bit-identical; hash %llu\n",checks,nans,cases.size(),compressed,(unsigned long long)hash);
}
