// Exercise overlapping adapter lifetimes on one sequential stream: each solve
// is checked against native scalar CPU, including replay and arena growth.
#include "ldpc/decoders/window/gpu/window_inner.cuh"
#include "ldpc/decoders/core/gpu/device_arena.hpp"
#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/osd/osd_decoder.hpp"
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>
#include <tuple>

#include "runs.hpp"
using namespace ldpc;
using namespace ldpc::gpu;
// Test-only link wrapper: an emulated card of `emulated_card` bytes whose free memory is what the
// audited live payload leaves of it (the maximum: the real device).
static size_t emulated_card=std::numeric_limits<size_t>::max(), card_queries=0;
extern "C" cudaError_t __real_cudaMemGetInfo(size_t*,size_t*);
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free,size_t* total) {
  if(emulated_card==std::numeric_limits<size_t>::max()) return __real_cudaMemGetInfo(free,total);
  ++card_queries;
  const size_t used=active_allocation_audit?active_allocation_audit->live_bytes:0;
  *free=emulated_card>used?emulated_card-used:0; *total=emulated_card;
  return cudaSuccess;
}
namespace {
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
struct Problem {
  std::shared_ptr<const SectorModel> model;
  PCM pcm;
  Problem(int rows, int bits, double first=.8) {
    SectorModelInput input; input.detector_count=rows;
    input.parent_det_ptr={0}; input.parent_obs_ptr={0};
    std::vector<std::vector<int>> incidence(rows);
    for(int row=0;row<rows;++row) input.detector_sector.push_back(row&1);
    for(int bit=0;bit<bits;++bit) {
      input.probabilities.push_back(bit==0?first:.03+double(bit%5)*.01);
      if(bit+1<bits) for(int edge=0;edge<1+(bit%3==0);++edge) {
        const int row=(bit+edge)%rows;
        input.parent_det_ind.push_back(row); incidence[row].push_back(bit);
      }
      input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
      input.parent_obs_ptr.push_back(0);
    }
    std::vector<int> ptr{0},ind;
    for(const auto& row:incidence){ind.insert(ind.end(),row.begin(),row.end());ptr.push_back(int(ind.size()));}
    pcm=PCM(rows,bits,ptr,ind);model=std::make_shared<SectorModel>(std::move(input));
  }
};
void run(bool bounded) {
  using T=float;
  struct Entry {
    std::unique_ptr<Problem> problem;
    std::unique_ptr<gpu::SectorDecoder> sector;
    std::unique_ptr<window_detail::DeviceInner<T>> inner;
    std::unique_ptr<ldpc::SectorDecoder<float>> cpu_sector;
  };
  std::vector<Entry> entries;
  for(int shape=0;shape<3;++shape) {
    Entry e;e.problem=std::make_unique<Problem>(2+2*shape,7+13*shape);
    SectorOptions<float> opts;opts.paths=2;opts.iterations_per_sector=2;opts.repair=SectorRepair::SectorLsd;
    opts.interface_rule=SectorInterfaceRule::MinSum;
    opts.backend_cap=runtime::CpuSimdBackend::Scalar;opts.node_lane_mode=SectorNodeLaneMode::Off;
    SectorExecution exec;exec.chunk_shots=7;
    e.sector=std::make_unique<gpu::SectorDecoder>(e.problem->model,opts,exec);
    e.cpu_sector=std::make_unique<ldpc::SectorDecoder<float>>(e.problem->model,opts);
    e.inner=std::make_unique<window_detail::DeviceInner<T>>(e.sector.get(),e.problem->pcm);
    entries.push_back(std::move(e));
  }
  auto workspace=std::make_shared<window_detail::InnerWorkspace>();
  for(auto& e:entries)e.inner->share_workspace(workspace);
  Stream stream;Buffer<uint8_t> target,output;target.reserve(7*6);output.reserve(7*33);
  std::mt19937 random(36792);std::size_t compared=0,retained_bound=0;
  for(size_t shots:{1,7,3,7}) {
    size_t maximum=0,sum=0;
    for(const auto& e:entries){auto bytes=e.inner->required_workspace_bytes(shots);maximum=std::max(maximum,bytes);sum+=bytes;}
    retained_bound=std::max(retained_bound,maximum);
    workspace->reserve(maximum);
    require(workspace->bytes()==retained_bound,"adapter arena retained bound");
    if(shots==7)require(workspace->bytes()==maximum && maximum<sum,"adapter storage is not one maximum layout");
    const auto generation=workspace->generation();
    for(auto& e:entries) {
      const auto& h=e.problem->pcm;
      std::vector<uint8_t> input(shots*h.check_count),actual(shots*h.bit_count),expected(actual.size());
      auto prepare=[&]{
        for(auto& byte:input)byte=0;
        for(size_t shot=0;shot<shots;++shot) {
          std::vector<uint8_t> bits(h.bit_count),syndrome(h.check_count);
          for(auto& bit:bits)bit=random()%5==0;
          for(int row=0;row<h.check_count;++row)for(int edge=h.csr_ptr[row];edge<h.csr_ptr[row+1];++edge)syndrome[row]^=bits[h.csr_ind[edge]];
          std::copy(syndrome.begin(),syndrome.end(),input.begin()+shot*h.check_count);
          const auto& correction=e.cpu_sector->decode(syndrome);
          std::copy(correction.begin(),correction.end(),expected.begin()+shot*h.bit_count);
        }
        target.upload(input.data(),input.size(),stream);
      };
      prepare();e.inner->decode_device(target.data(),output.data(),shots,stream);stream.synchronize();
      cudaGraph_t graph{};cudaGraphExec_t executable{};
      check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"capture adapter workspace");
      e.inner->decode_device(target.data(),output.data(),shots,stream);
      check(cudaStreamEndCapture(stream,&graph),"end adapter workspace capture");
      check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0),"instantiate adapter workspace graph");
      for(int repeat=0;repeat<(bounded?2:7);++repeat) {
        prepare();
        check(cudaMemsetAsync(workspace->data(),0xa5,workspace->bytes(),stream),"poison shared adapter storage");
        { AllocationAudit audit;
          check(cudaGraphLaunch(executable,stream),"replay adapter workspace graph");
          output.download(actual.data(),actual.size(),stream);stream.synchronize();
          require(audit.allocations==0,"warm replay allocated");
        }
        require(actual==expected,"shared adapter output differs from native scalar CPU");compared+=shots;
      }
      check(cudaGraphExecDestroy(executable),"destroy adapter executable");check(cudaGraphDestroy(graph),"destroy adapter graph");
      require(workspace->generation()==generation,"decode changed a pre-reserved adapter layout");
    }
    std::cout<<"adapter arena shots="<<shots<<" retained="<<workspace->bytes()<<" separate_required="<<sum<<'\n';
  }
  const auto bytes=workspace->bytes(),generation=workspace->generation();const auto* pointer=workspace->data();
  std::vector<size_t> witnesses;for(const auto& e:entries)witnesses.push_back(e.inner->workspace_generation());
  bool rejected=false;{AllocationAudit failure(0);try{workspace->reserve(bytes+1);}catch(const std::bad_alloc&){rejected=true;}}
  require(rejected && workspace->bytes()==bytes && workspace->data()==pointer,"arena failed growth lost storage");
  require(workspace->generation()==generation+1,"failed growth did not invalidate graph generations");
  for(size_t i=0;i<entries.size();++i)require(entries[i].inner->workspace_generation()==witnesses[i]+1,"shared generation not visible to every adapter");
  workspace->reserve(bytes+1);
  rejected=false;try{entries.front().inner->share_workspace(std::make_shared<window_detail::InnerWorkspace>());}catch(const std::logic_error&){rejected=true;}
  require(rejected,"active adapter was rebound");
  std::cout<<"shared adapter scalar parity shots="<<compared<<" growth/replay/poison checks PASS\n";
}
}
// Columns of weight one, every third of weight two.
PCM sparse_matrix(int rows,int bits) {
  std::vector<std::vector<int>> incidence(rows);
  for(int bit=0;bit<bits;++bit)for(int edge=0;edge<1+(bit%3==0);++edge)incidence[(bit+5*edge)%rows].push_back(bit);
  std::vector<int> ptr{0},ind;
  for(const auto& row:incidence){ind.insert(ind.end(),row.begin(),row.end());ptr.push_back(int(ind.size()));}
  return PCM(rows,bits,ptr,ind);
}
std::vector<float> ramp_priors(int bits) {
  std::vector<float> llrs(bits);for(int b=0;b<bits;++b)llrs[b]=1+(b%7)*.25F;return llrs;
}
// Pipeline inners in one arena region, with their never-shared twins.
struct ArenaOwner{PCM h;std::unique_ptr<Pipeline<float>> shared,alone;std::unique_ptr<window_detail::DeviceInner<float>> inner,twin;ArenaScope scope;};
// Every inner on `calls` shots, the region poisoned before each of its calls: corrections, proofs and error flags equal
// the twin's. Returns the shots compared.
size_t poisoned_parity(std::vector<ArenaOwner>& owners,const DeviceArena& arena,std::initializer_list<size_t> calls,unsigned seed) {
  Stream stream;Buffer<uint8_t> target,output,proof;std::mt19937 random(seed);size_t compared=0;
  for(size_t shots:calls)for(auto& o:owners) {
    std::vector<uint8_t> input(shots*o.h.check_count);for(auto& v:input)v=random()%6==0;
    target.reserve(input.size());output.reserve(shots*o.h.bit_count);proof.reserve(shots);
    target.upload(input.data(),input.size(),stream);
    const auto decode=[&](bool shared){
      std::vector<uint8_t> out(shots*o.h.bit_count),ok(shots);int flag=0;
      if(shared) {
        check(cudaMemsetAsync(arena.data(),0xa5,arena.bytes(),stream),"poison the shared arena");
        o.inner->decode_device(target.data(),output.data(),shots,stream);
        check(cudaMemcpyAsync(ok.data(),o.inner->device_repair_satisfaction(),shots,cudaMemcpyDeviceToHost,stream),"proof");
      } else {
        o.alone->decode_device(target.data(),output.data(),proof.data(),shots,stream);
        proof.download(ok.data(),shots,stream);
      }
      output.download(out.data(),out.size(),stream);
      if(const int* error=(shared?o.shared:o.alone)->device_error())
        check(cudaMemcpyAsync(&flag,error,sizeof(int),cudaMemcpyDeviceToHost,stream),"flags");
      stream.synchronize();
      return std::make_tuple(out,ok,flag);
    };
    require(decode(true)==decode(false),"a shared-arena inner differs from its never-shared twin");
    compared+=shots;
  }
  return compared;
}
// Three pipeline inners, a horizontal ensemble + LSD, a mixed-axis int8 ensemble + LSD (K = 2) and a
// BP + OSD, carve their call scratch from one arena region, each from its start, and the region is
// poisoned before every call: corrections, proofs and error flags equal never-shared twins', so no
// call reads scratch it did not write. Releasing them empties the region.
void shared_arena() {
  using T=float;
  constexpr size_t chunk=16;
  std::vector<ArenaOwner> owners;
  for(int kind:{0,1,2}) {
    const bool ensemble=kind<2,mixed=kind==1;
    ArenaOwner o{sparse_matrix(ensemble?40:24,ensemble?96:64)};
    PipelineOptions<T> opts;opts.gpu.chunk_shots=chunk;opts.bp.max_iterations=4;
    opts.member_cutoff = GpuMemberCutoff::CompleteRound;
    opts.bp.schedule=BpSchedule::SerialHorizontalCheckwise;
    opts.repair=ensemble?Repair::Lsd:Repair::Osd;
    if(mixed){opts.gpu.message_bits=8;opts.gpu.fractional_bits=1;opts.correction_limit=2;}
    if(ensemble)for(int k=0;k<2;++k) {
      SerialEnsembleMember member;
      member.axis=mixed&&k?SerialEnsembleAxis::VerticalBits:SerialEnsembleAxis::HorizontalChecks;
      member.order.resize(member.axis==SerialEnsembleAxis::VerticalBits?o.h.bit_count:o.h.check_count);
      std::iota(member.order.begin(),member.order.end(),0);
      if(k&&!mixed)std::reverse(member.order.begin(),member.order.end());
      opts.members.push_back(member);
    }
    const auto llrs=ramp_priors(o.h.bit_count);
    o.shared=std::make_unique<Pipeline<T>>(o.h,llrs,opts);o.alone=std::make_unique<Pipeline<T>>(o.h,llrs,opts);
    o.inner=std::make_unique<window_detail::DeviceInner<T>>(o.shared.get());
    owners.push_back(std::move(o));
  }
  DeviceArena arena;size_t largest=0;
  for(auto& o:owners)largest=std::max(largest,o.inner->growth_bytes(chunk));
  arena.reserve(largest);
  for(auto& o:owners){o.scope=arena.scope();ArenaCarve carve(o.scope);o.inner->prepare_device(chunk);}
  size_t carved=0,largest_carve=0;
  for(const auto& o:owners){require(!o.scope.fallbacks,"a pipeline inner fell back outside the arena");
    carved+=o.scope.carved;largest_carve=std::max(largest_carve,o.scope.carved);}
  require(carved>arena.bytes() && largest_carve<=arena.bytes(),"pipeline inners do not share one arena region");
  const size_t compared=poisoned_parity(owners,arena,{chunk,size_t(5),size_t(1),chunk},9127);
  std::cout<<"shared arena bytes="<<arena.bytes()<<" carved="<<carved<<" poisoned parity shots="<<compared<<'\n';
  for(auto& o:owners)o.inner->release_workspace();
  arena.release();
  require(arena_detail::regions().empty(),"released inners left blocks in the arena");
}
// Three sector inners of different shapes carve their call scratch from one region in the same way. The region is
// poisoned before every call, so an answer that reads what an earlier call left differs from the never-shared twin's.
void shared_sector_arena() {
  using T=float;
  constexpr size_t chunk=16;
  struct Owner{std::unique_ptr<Problem> problem;std::unique_ptr<gpu::SectorDecoder> shared,alone;
    std::unique_ptr<window_detail::DeviceInner<T>> inner,twin;ArenaScope scope;};
  std::vector<Owner> owners;
  auto results=std::make_shared<window_detail::InnerWorkspace>();
  for(int shape=0;shape<3;++shape) {
    Owner o;o.problem=std::make_unique<Problem>(6-2*shape,33-13*shape,.05);  // hard paths take no signed prior
    SectorOptions<T> opts;opts.paths=4;opts.iterations_per_sector=2;opts.repair=SectorRepair::SectorLsd;
    opts.path_exchanges.resize(4);
    for(int path:{1,3})opts.path_exchanges[path].policy=SectorPriorPolicy::HardReweight;
    SectorExecution exec;exec.chunk_shots=chunk;
    for(auto* owner:{&o.shared,&o.alone})*owner=std::make_unique<gpu::SectorDecoder>(o.problem->model,opts,exec);
    o.inner=std::make_unique<window_detail::DeviceInner<T>>(o.shared.get(),o.problem->pcm);
    o.twin=std::make_unique<window_detail::DeviceInner<T>>(o.alone.get(),o.problem->pcm);
    o.inner->share_workspace(results);
    owners.push_back(std::move(o));
  }
  results->reserve(owners.front().inner->required_workspace_bytes(chunk));
  std::vector<size_t> prices;for(auto& o:owners)prices.push_back(o.inner->growth_bytes(chunk));
  Stream stream;Buffer<uint8_t> target,output;target.reserve(chunk*6);output.reserve(chunk*33);
  DeviceArena arena;arena.reserve(*std::max_element(prices.begin(),prices.end()));
  size_t carved=0;
  { AllocationAudit audit;
    for(auto& o:owners){o.scope=arena.scope();ArenaCarve carve(o.scope);o.inner->prepare_device(chunk);
      require(!o.scope.fallbacks && o.scope.carved<=arena.bytes(),"a sector inner fell back outside the arena");carved+=o.scope.carved;}
    require(audit.allocations==0,"a carved sector preparation allocated device memory");
  }
  require(carved>arena.bytes(),"sector inners do not share one arena region");
  std::mt19937 random(7741);size_t compared=0;
  for(size_t shots:{chunk,size_t(5),size_t(1),chunk})for(auto& o:owners) {
    const auto& h=o.problem->pcm;std::vector<uint8_t> input(shots*h.check_count);for(auto& v:input)v=random()%3==0;
    target.upload(input.data(),input.size(),stream);
    const auto rows=[&](window_detail::DeviceInner<T>& inner,bool poison){
      std::vector<uint8_t> out(shots*h.bit_count);
      if(poison)check(cudaMemsetAsync(arena.data(),0xa5,arena.bytes(),stream),"poison the shared sector arena");
      inner.decode_device(target.data(),output.data(),shots,stream);
      output.download(out.data(),out.size(),stream);stream.synchronize();return out;
    };
    require(rows(*o.inner,true)==rows(*o.twin,false),"a shared-arena sector inner differs from its never-shared twin");
    compared+=shots;
  }
  std::cout<<"shared sector arena bytes="<<arena.bytes()<<" carved="<<carved<<" poisoned parity shots="<<compared<<'\n';
  for(auto& o:owners)o.inner->release_workspace();
  arena.release();
  require(arena_detail::regions().empty(),"released sector inners left blocks in the arena");
}
// Two distinct BP+OSD inners, each mostly solver slots, share one region on an emulated card that
// holds the region and a quarter of it more. Each inner carves its slots from the region the card
// already paid for: preparation queries no free memory and allocates nothing outside the region,
// each inner keeps its never-shared twin's solver storage, and every call equals the twin's.
void shared_arena_constrained() {
  using T=float;
  constexpr size_t chunk=4;
  std::vector<ArenaOwner> owners;
  for(int rows:{1024,1000}) {
    ArenaOwner o{sparse_matrix(rows,2*rows)};
    PipelineOptions<T> opts;opts.gpu.chunk_shots=chunk;opts.bp.max_iterations=4;
    opts.member_cutoff = GpuMemberCutoff::CompleteRound;
    opts.bp.schedule=BpSchedule::SerialHorizontalCheckwise;opts.repair=Repair::Osd;
    const auto llrs=ramp_priors(o.h.bit_count);
    o.shared=std::make_unique<Pipeline<T>>(o.h,llrs,opts);o.alone=std::make_unique<Pipeline<T>>(o.h,llrs,opts);
    o.inner=std::make_unique<window_detail::DeviceInner<T>>(o.shared.get());
    o.twin=std::make_unique<window_detail::DeviceInner<T>>(o.alone.get());
    o.twin->prepare_device(chunk);
    owners.push_back(std::move(o));
  }
  size_t largest=0;
  for(auto& o:owners)largest=std::max(largest,o.inner->growth_bytes(chunk));
  DeviceArena arena;
  {
    AllocationAudit audit;
    arena.reserve(largest);
    emulated_card=arena.bytes()+arena.bytes()/4;card_queries=0;
    for(auto& o:owners){o.scope=arena.scope();ArenaCarve carve(o.scope);o.inner->prepare_device(chunk);}
    emulated_card=std::numeric_limits<size_t>::max();
    require(!card_queries,"a carved preparation charged free memory for storage its arena already holds");
    require(audit.live_bytes==arena.bytes(),"a carved preparation allocated outside the arena");
  }
  for(const auto& o:owners) {
    require(!o.scope.fallbacks,"a pipeline inner fell back outside the arena");
    require(o.shared->device_workspace_bytes()==o.alone->device_workspace_bytes(),
            "a carved inner holds other solver storage than its never-shared twin");
  }
  const size_t compared=poisoned_parity(owners,arena,{chunk,size_t(1)},4096);
  std::cout<<"constrained shared arena bytes="<<arena.bytes()<<" card="<<arena.bytes()+arena.bytes()/4
           <<" parity shots="<<compared<<'\n';
  for(auto& o:owners)o.inner->release_workspace();
  arena.release();
}
int main(int argc, char** argv) {
  static constexpr Run runs[] = {
      {"shared", [](bool bounded) { DeviceGuard device(0); run(bounded); shared_arena(); shared_sector_arena(); }},
      {"constrained", [](bool) { DeviceGuard device(0); shared_arena_constrained(); }},
  };
  return make_run(runs, argc, argv);
}
