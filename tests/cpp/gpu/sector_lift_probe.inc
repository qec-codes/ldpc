// Direct canonical-lift and original-proof oracles. No probe kernel exists in ordinary builds.
template<class Group>
static __global__ void lift_index_kernel(Plan<float> plan, const unsigned* seed,
        const std::uint8_t* local, unsigned* result, std::uint8_t* residual,
        std::uint8_t* feasible) {
    const auto shot=std::size_t(blockIdx.x);
    auto* scratch=residual+shot*residual_bytes(plan);
    for(int v=Group::rank();v<=plan.groups;v+=Group::width)
        scratch[v]=v==plan.groups?0:local[shot*plan.groups+v];
    Group::sync();
    // The lift's contract: the caller has folded the seed's parity into the residual.
    const auto words=row_words(plan.parents);
    project_groups<Group,true>(plan,seed+shot*words,scratch);
    const bool valid=peel<Group>(plan,seed+shot*words,result+shot*words,scratch);
    if(!Group::rank())feasible[shot]=valid;
}
template<class Group>
static __global__ void proof_index_kernel(Plan<float> plan, const std::uint8_t* target,
        const unsigned* bits, std::uint8_t* residual, std::uint8_t* verdict) {
    const auto shot=std::size_t(blockIdx.x);
    const bool proved=original_proof<Group>(plan,target+shot*plan.detectors,bits+shot*row_words(plan.parents),
                                            residual+shot*residual_bytes(plan));
    if(!Group::rank())verdict[shot]=proved;
}
struct SectorLiftProbe {
    // Fixtures the generated models lack: a fixed-one parent (the syndrome shift), a detector
    // only that parent touches (an empty stochastic row), detector-silent and cancelling parents
    // (5), and both kinds of rewritten sector, whose local rows differ from the original rows the
    // proof walks: row XORs change their content (6), a biclique appends rows (7).
    static std::shared_ptr<SectorModel> special_model(int config) {
        SectorModelInput in;in.detector_count=6;
        std::vector<std::vector<int>> support;
        if(config==5) {
            in.detector_sector={0,1,0,1,0,1};
            support={{0,1},{1,2},{2,3},{},{1,1},{3,4},{4,0},{0,3,5}};
        } else {
            in.detector_sector={0,0,0,1,1,1};
            for(int j=0;j<13;++j)support.push_back(j<6?std::vector<int>{0,1,2,3,4,5}:std::vector<int>{(j-6)%6});
        }
        in.parent_det_ptr={0};in.parent_obs_ptr={0};
        for(std::size_t j=0;j<support.size();++j) {
            in.probabilities.push_back(j+1==support.size()?1.0:.02+.01*double(j));
            in.parent_det_ind.insert(in.parent_det_ind.end(),support[j].begin(),support[j].end());
            in.parent_det_ptr.push_back(int(in.parent_det_ind.size()));in.parent_obs_ptr.push_back(0);
        }
        SectorRewriteOptions rewrite;
        rewrite.max_row_xors=config==6?3:0;rewrite.max_bicliques=config==7?3:0;
        auto model=std::make_shared<SectorModel>(std::move(in),config==5?SectorDecomposition::Compact:SectorDecomposition::Parent,rewrite);
        if(config>5&&!(model->rewrite_plan(0).active()&&model->rewrite_plan(1).active()))
            throw std::runtime_error("proof probe fixture lost its rewrite");
        return model;
    }
    static void run(bool bounded) {
        std::size_t compared=0,valid=0,invalid=0,proofs=0,proved=0,refuted=0;
        for(int config=0;config<8;++config) {
            std::shared_ptr<SectorModel> model;
            if(config>=5)model=special_model(config);
            else {
            SectorModelInput in;in.detector_count=config<2?2:config==2?4:10;
            for(int row=0;row<in.detector_count;++row)in.detector_sector.push_back(row&1);
            in.parent_det_ptr={0};in.parent_obs_ptr={0};
            const int parents=config<2?3:config==2?5:140;
            for(int bit=0;bit<parents;++bit) {
                in.probabilities.push_back(bit%7==0?.8:.1);
                if(bit+1<parents) {
                    const int row=config<2?0:config==2?(bit<2?0:2):bit%in.detector_count;
                    in.parent_det_ind.push_back(row);
                    if(config!=1 || bit!=0)in.parent_det_ind.push_back((row+1)%in.detector_count);
                    if(config==4 && bit%3==0) {
                        in.parent_det_ind.push_back(row);in.parent_det_ind.push_back(row);
                    }
                }
                in.parent_det_ptr.push_back(int(in.parent_det_ind.size()));in.parent_obs_ptr.push_back(0);
            }
            model=std::make_shared<SectorModel>(std::move(in));
            }
            SectorOptions<float> options;options.repair=SectorRepair::None;
            options.interface_rule=SectorInterfaceRule::MinSum;
            SectorDecoder owner(model,options,SectorExecution{});auto& p=*owner.impl_;
            const int bits=p.plan.parents,groups=p.plan.groups;
            const std::size_t samples=bits+groups<12?std::size_t(1)<<(bits+groups):bounded?33:257;
            std::vector<std::uint8_t> seed(samples*bits),local(samples*groups),flags(samples);
            std::uint32_t random=173+config;
            for(std::size_t shot=0;shot<samples;++shot) {
                auto next=[&] {random^=random<<13;random^=random>>17;random^=random<<5;return std::uint8_t(random&1);};
                for(int bit=0;bit<bits;++bit)seed[shot*bits+bit]=bits+groups<12?std::uint8_t((shot>>bit)&1):next();
                for(int row=0;row<groups;++row)local[shot*groups+row]=bits+groups<12?std::uint8_t((shot>>(bits+row))&1):next();
            }
            const auto packed=packed_rows(seed,bits);const std::size_t words=row_words(bits);
            std::vector<unsigned> actual(packed.size());
            Buffer<unsigned> dseed,dresult;Buffer<std::uint8_t> dlocal,dscratch,dflags;
            dseed.upload(packed.data(),packed.size(),p.stream);dlocal.upload(local.data(),local.size(),p.stream);
            dresult.reserve(packed.size());dscratch.reserve(samples*residual_bytes(p.plan));dflags.reserve(samples);
            for(int width:{32,64,128}) {
                if(width==32)lift_index_kernel<SectorTaskGroup<32>><<<samples,32,0,p.stream>>>(p.plan,dseed.data(),dlocal.data(),dresult.data(),dscratch.data(),dflags.data());
                if(width==64)lift_index_kernel<SectorTaskGroup<64>><<<samples,64,0,p.stream>>>(p.plan,dseed.data(),dlocal.data(),dresult.data(),dscratch.data(),dflags.data());
                if(width==128)lift_index_kernel<SectorTaskGroup<128>><<<samples,128,0,p.stream>>>(p.plan,dseed.data(),dlocal.data(),dresult.data(),dscratch.data(),dflags.data());
                check(cudaGetLastError(),"direct lift probe launch");
                dresult.download(actual.data(),actual.size(),p.stream);dflags.download(flags.data(),flags.size(),p.stream);check(cudaStreamSynchronize(p.stream), "lift probe completion");
                std::vector<std::uint8_t> expected(bits),scratch(groups+1);
                for(std::size_t shot=0;shot<samples;++shot) {
                    const bool okay=model->lift().lift(local.data()+shot*groups,seed.data()+shot*bits,expected.data(),scratch.data());
                    const auto row=packed_rows(expected,bits);
                    if(okay!=bool(flags[shot]) || (okay&&!std::equal(row.begin(),row.end(),actual.begin()+shot*words)))
                        throw std::runtime_error("compact CUDA lift differs from canonical scalar forest");
                    ++compared;okay?++valid:++invalid;
                }
            }
            // The factorised original-syndrome proof against the host's detector walk: even
            // shots carry the syndrome of their parent vector, odd shots one wrong detector.
            const int checks=model->detector_count();
            std::vector<std::uint8_t> target(samples*checks),verdict(samples);
            for(std::size_t shot=0;shot<samples;++shot) {
                for(int d=0;d<checks;++d) {
                    unsigned acc=model->syndrome_shift()[d];
                    for(int k=model->det_parent_ptr()[d];k<model->det_parent_ptr()[d+1];++k)
                        acc^=seed[shot*bits+model->det_parent_ind()[k]];
                    target[shot*checks+d]=std::uint8_t(acc);
                }
                if(shot&1)target[shot*checks+shot/2%checks]^=1;
            }
            Buffer<std::uint8_t> dtarget,dverdict;
            dtarget.upload(target.data(),target.size(),p.stream);dverdict.reserve(samples);
            for(int width:{32,64,128}) {
                if(width==32)proof_index_kernel<SectorTaskGroup<32>><<<samples,32,0,p.stream>>>(p.plan,dtarget.data(),dseed.data(),dscratch.data(),dverdict.data());
                if(width==64)proof_index_kernel<SectorTaskGroup<64>><<<samples,64,0,p.stream>>>(p.plan,dtarget.data(),dseed.data(),dscratch.data(),dverdict.data());
                if(width==128)proof_index_kernel<SectorTaskGroup<128>><<<samples,128,0,p.stream>>>(p.plan,dtarget.data(),dseed.data(),dscratch.data(),dverdict.data());
                check(cudaGetLastError(),"direct proof probe launch");
                dverdict.download(verdict.data(),verdict.size(),p.stream);check(cudaStreamSynchronize(p.stream),"proof probe completion");
                for(std::size_t shot=0;shot<samples;++shot) {
                    const bool okay=model->verify_syndrome(seed.data()+shot*bits,target.data()+shot*checks);
                    if(okay!=bool(verdict[shot]))throw std::runtime_error("factorised CUDA proof differs from the detector walk");
                    ++proofs;okay?++proved:++refuted;
                }
            }
        }
        if(!valid||!invalid)throw std::runtime_error("lift probe missed a feasible/closed-root rejection");
        if(!proved||!refuted)throw std::runtime_error("proof probe missed a proved or a refuted syndrome");
        std::printf("Canonical compact lift: %zu comparisons, %zu feasible, %zu rejected\n",compared,valid,invalid);
        std::printf("Factorised original proof: %zu comparisons, %zu proved, %zu refuted\n",proofs,proved,refuted);
    }
    static bool integer_evidence(const SectorDecoderT<float>& owner) { return owner.impl_->plan.integer_evidence; }
    static void no_batch_one(SectorDecoderT<float>& owner) {
        owner.impl_->b1_capacity = owner.impl_->cluster_capacity = 0;
        owner.impl_->clear_cache();
    }
    static bool forks(const SectorDecoderT<float>& owner, std::size_t shots) { return owner.impl_->branch_launch(shots); }
    static void no_fork(SectorDecoderT<float>& owner) {
        owner.impl_->branch_paths = false;
        owner.impl_->clear_cache();
    }
    static void narrow_fork(SectorDecoderT<float>& owner) {
        owner.impl_->branch_paths = true;
        owner.impl_->clear_cache();
    }
    static int branch_columns() { return SectorDecoderT<float>::Impl::kBranchColumns; }
    static void no_cluster(SectorDecoderT<float>& owner) {
        owner.impl_->cluster_capacity = 0;
        owner.impl_->clear_cache();
    }
    static SectorArrivalRecord arrival(const SectorDecoderT<float>& owner, std::size_t shots) {
        const auto &p = *owner.impl_;
        const std::size_t paths = std::size_t(p.plan.paths), checkpoints = std::size_t(p.plan.checkpoints);
        std::vector<SectorResult> results(shots * paths);
        std::vector<int> conv(shots * paths), count(shots * checkpoints);
        check(cudaDeviceSynchronize(), "arrival probe join");
        p.path_results.download(results.data(), results.size(), nullptr);
        p.conv_count.download(count.data(), count.size(), nullptr);
        // A path an ordered prefix never started holds no convergence checkpoint: read the slots of valid records
        // only (each run of them in one copy), which a started or repaired path wrote.
        for (std::size_t slot = 0; slot < results.size();) {
            if (!results[slot].valid) { ++slot; continue; }
            std::size_t end = slot;
            while (end < results.size() && results[end].valid) ++end;
            check(cudaMemcpy(conv.data() + slot, p.path_conv.data() + slot, (end - slot) * sizeof(int),
                             cudaMemcpyDeviceToHost), "arrival probe convergence readback");
            slot = end;
        }
        check(cudaDeviceSynchronize(), "arrival probe readback");
        SectorArrivalRecord record;
        for (std::size_t shot = 0; shot < shots; ++shot) record.tickets.push_back(count[shot * checkpoints]);
        const int K = p.plan.correction_limit, C = p.plan.checkpoints;
        for (std::size_t slot = 0; slot < results.size(); ++slot) {
            // Path-order arrival: a candidate competes iff fewer than K lower paths converged.
            int lower = 0;
            for (std::size_t k = slot - slot % paths; k < slot; ++k) lower += results[k].valid && conv[k] < C;
            const bool open = !p.plan.arrival || lower < K;
            record.proved.push_back(results[slot].valid && (results[slot].route == SectorRoute::Threshold ||
                                                            results[slot].route == SectorRoute::Lift));
            record.admitted.push_back(results[slot].valid && conv[slot] < (p.plan.arrival ? C : INT_MAX - 1) &&
                                      open);
            record.repaired.push_back(results[slot].valid && conv[slot] == INT_MAX - 1 && open);
        }
        return record;
    }
};
void sector_lift_index_probe(bool bounded) { DeviceGuard device(0);SectorLiftProbe::run(bounded); }
bool sector_integer_evidence_probe(const SectorDecoderT<float>& owner) { return SectorLiftProbe::integer_evidence(owner); }
SectorArrivalRecord sector_arrival_probe(const SectorDecoderT<float>& owner, std::size_t shots) {
    return SectorLiftProbe::arrival(owner, shots);
}
void sector_no_batch_one_probe(SectorDecoderT<float>& owner) { SectorLiftProbe::no_batch_one(owner); }
void sector_no_cluster_probe(SectorDecoderT<float>& owner) { SectorLiftProbe::no_cluster(owner); }
bool sector_fork_probe(const SectorDecoderT<float>& owner, std::size_t shots) { return SectorLiftProbe::forks(owner, shots); }
void sector_no_fork_probe(SectorDecoderT<float>& owner) { SectorLiftProbe::no_fork(owner); }
void sector_narrow_fork_probe(SectorDecoderT<float>& owner) { SectorLiftProbe::narrow_fork(owner); }
int sector_branch_columns_probe() { return SectorLiftProbe::branch_columns(); }
