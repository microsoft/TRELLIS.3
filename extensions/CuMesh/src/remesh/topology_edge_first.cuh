#pragma once

// Included inside topology.cu's anonymous namespace. All geometry and graph
// construction stays on the caller's CUDA stream; host reads are bounded counts.
struct SpatialIndex {
    Tensor cells, lines, next, table;
    int count;
    int64_t capacity;
    double width;
};

__device__ int64_t spatial_bucket(const int* cell,int64_t capacity) {
    uint64_t key=uint32_t(cell[0])*uint64_t(0x9e3779b185ebca87ULL);
    key^=uint32_t(cell[1])*uint64_t(0xc2b2ae3d27d4eb4fULL);
    key^=uint32_t(cell[2])*uint64_t(0x165667b19e3779f9ULL);
    key^=uint32_t(cell[3])*uint64_t(0x85ebca77c2b2ae63ULL);
    return hash(key,capacity);
}
__device__ bool same_cell(const int* a,const int* b) {
    return a[0]==b[0] && a[1]==b[1] && a[2]==b[2] && a[3]==b[3];
}
__device__ bool spatial_cell(Vec point,int batch,double width,int* cell) {
    for (int k=0; k<3; ++k) {
        double value=floor(point[k]/width);
        if (!isfinite(value) || fabs(value)>2147483645.) return false;
        cell[k]=int(value);
    }
    cell[3]=batch;
    return true;
}
__global__ void segment_sample_counts_kernel(const int* roots,const Fit* fits,int n,double width,double extension,
                                             int64_t* counts,int64_t limit,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Fit f=fits[roots[i]];
    double steps=ceil((f.high-f.low+2*extension)/width);
    if (!isfinite(steps) || steps>double(limit-2)) { atomicOr(error,256); counts[i]=0; return; }
    counts[i]=int64_t(fmax(steps,1.))+1;
}
__global__ void segment_samples_kernel(const int* roots,const Fit* fits,const int* coords,int n,
                                        double width,double extension,const int64_t* offsets,
                                        int* cells,int* lines,int* next,int* table,int64_t capacity,int* error) {
    int i=blockIdx.x;
    if (i>=n) return;
    int line=roots[i], batch=coords[4*int64_t(line)];
    Fit f=fits[line];
    int64_t count=offsets[i+1]-offsets[i];
    for (int64_t j=threadIdx.x; j<count; j+=blockDim.x) {
        int entry=offsets[i]+j, cell[4];
        double t=f.low-extension+(f.high-f.low+2*extension)*double(j)/(count-1);
        if (!spatial_cell(add(f.center,mul(f.direction,t)),batch,width,cell)) { atomicOr(error,256); continue; }
        for (int k=0; k<4; ++k) cells[4*int64_t(entry)+k]=cell[k];
        lines[entry]=line;
        next[entry]=atomicExch(table+spatial_bucket(cell,capacity),entry);
    }
}
SpatialIndex segment_index(Workspace& w,const Tensor& roots,const Fit* fits,const Tensor& coords,
                           double width,double extension,const Config& c,Tensor& error) {
    int n=roots.numel();
    auto counts=w.alloc({int64_t(n)+1},torch::kInt64,true), offsets=w.alloc({int64_t(n)+1},torch::kInt64);
    if (n) segment_sample_counts_kernel<<<grid_for(n),THREADS,0,w.stream>>>(
        roots.data_ptr<int>(),fits,n,width,extension,counts.data_ptr<int64_t>(),c.max_support_entries,error.data_ptr<int>());
    TORCH_CHECK(!w.read(error.data_ptr<int>()),"topology spatial sample/index capacity exceeded");
    w.scan(counts,offsets,n+1);
    int64_t total=w.read(offsets.data_ptr<int64_t>()+n);
    TORCH_CHECK(total<=c.max_support_entries,"topology max_support_entries exceeded by spatial samples");
    int count=index_count(total,"spatial sample");
    SpatialIndex index{w.alloc({count,4},torch::kInt32),w.alloc({count},torch::kInt32),
        w.alloc({count},torch::kInt32),{},count,hash_capacity(count,c.hash_load_factor),width};
    index.table=w.alloc({index.capacity},torch::kInt32);
    C10_CUDA_CHECK(cudaMemsetAsync(index.table.data_ptr(),255,index.table.nbytes(),w.stream));
    if (n) segment_samples_kernel<<<n,THREADS,0,w.stream>>>(roots.data_ptr<int>(),fits,coords.data_ptr<int>(),n,
        width,extension,offsets.data_ptr<int64_t>(),index.cells.data_ptr<int>(),index.lines.data_ptr<int>(),
        index.next.data_ptr<int>(),index.table.data_ptr<int>(),index.capacity,error.data_ptr<int>());
    TORCH_CHECK(!w.read(error.data_ptr<int>()),"topology spatial cell coordinate capacity exceeded");
    return index;
}

__device__ bool junction_supported(const Fit& f,int line,Vec point,const int* heads,const int* ids,
                                    const int* next,const double* endpoints,const Config& c) {
    Vec d=sub(point,f.center);
    double t=dot(d,f.direction);
    if (norm(cross(d,f.direction))>c.junction_distance+1e-10 ||
        t<f.low-c.junction_extension-1e-10 || t>f.high+c.junction_extension+1e-10) return false;
    for (int shard=0; shard<32; ++shard)
        for (int p=heads[32*int64_t(line)+shard]; p>=0; p=next[p])
            if (norm(sub(load(endpoints+3*int64_t(ids[p])),point))<=c.junction_support_radius+1e-10) return true;
    return false;
}
__device__ bool junction_intersection(int first,int second,const Fit* fits,const int* heads,const int* ids,
                                       const int* next,const double* endpoints,const Config& c,Vec& point) {
    const Fit& a=fits[first]; const Fit& b=fits[second];
    if (fmin(a.high-a.low,b.high-b.low)<c.junction_min_line_span) return false;
    double cosine=dot(a.direction,b.direction);
    if (fabs(cosine)>c.junction_cosine_limit) return false;
    Vec delta=sub(b.center,a.center);
    double da=dot(delta,a.direction), db=dot(delta,b.direction), denominator=1.-cosine*cosine;
    Vec pa=add(a.center,mul(a.direction,(da-cosine*db)/denominator));
    Vec pb=add(b.center,mul(b.direction,(cosine*da-db)/denominator));
    point=mul(add(pa,pb),.5);
    return norm(sub(pa,pb))<=c.junction_distance &&
        junction_supported(a,first,point,heads,ids,next,endpoints,c) &&
        junction_supported(b,second,point,heads,ids,next,endpoints,c);
}
template<bool JUNCTION,bool EMIT>
__global__ void spatial_pairs_kernel(const int* cells,const int* lines,const int* next,const int* table,
                                      int64_t capacity,int n,const Fit* fits,const int* heads,const int* ids,
                                      const int* support_next,const double* endpoints,Config c,
                                      int64_t* counts,const int64_t* offsets,Key* output,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int a=lines[i], visits=0, cell[4]; int64_t count=0;
    const int* source=cells+4*int64_t(i);
    cell[3]=source[3];
    for (int dx=-1; dx<=1; ++dx) for (int dy=-1; dy<=1; ++dy) for (int dz=-1; dz<=1; ++dz) {
        cell[0]=source[0]+dx; cell[1]=source[1]+dy; cell[2]=source[2]+dz;
        for (int entry=table[spatial_bucket(cell,capacity)]; entry>=0; entry=next[entry]) {
            if (++visits>c.max_candidates_per_sample) { atomicOr(error,512); if (!EMIT) counts[i]=0; return; }
            int b=lines[entry];
            if (b<=a || !same_cell(cell,cells+4*int64_t(entry))) continue;
            Vec point;
            bool compatible=JUNCTION ? junction_intersection(a,b,fits,heads,ids,support_next,endpoints,c,point)
                : isfinite(compatibility(fits[a],fits[b],c.cosine_limit,c.distance_limit,c.max_gap));
            if (!compatible) continue;
            if (EMIT) output[offsets[i]+count]=pair_key(a,b);
            ++count;
        }
    }
    if (!EMIT) counts[i]=count;
}
template<bool JUNCTION>
Tensor spatial_pairs(Workspace& w,const SpatialIndex& index,const Fit* fits,const Tensor& heads,
                     const Tensor& ids,const Tensor& next,const Tensor& endpoints,const Config& c,
                     Tensor& scalar,Tensor& error,int& count) {
    auto counts=w.alloc({int64_t(index.count)+1},torch::kInt64,true);
    auto offsets=w.alloc({int64_t(index.count)+1},torch::kInt64);
    if (index.count) spatial_pairs_kernel<JUNCTION,false><<<grid_for(index.count),THREADS,0,w.stream>>>(
        index.cells.data_ptr<int>(),index.lines.data_ptr<int>(),index.next.data_ptr<int>(),index.table.data_ptr<int>(),
        index.capacity,index.count,fits,heads.data_ptr<int>(),ids.data_ptr<int>(),next.data_ptr<int>(),
        endpoints.data_ptr<double>(),c,counts.data_ptr<int64_t>(),nullptr,nullptr,error.data_ptr<int>());
    TORCH_CHECK(!w.read(error.data_ptr<int>()),"topology max_candidates_per_sample exceeded");
    w.scan(counts,offsets,index.count+1);
    int64_t total=w.read(offsets.data_ptr<int64_t>()+index.count);
    TORCH_CHECK(total<=c.max_candidate_pairs,"topology max_candidate_pairs exceeded: ",total);
    int raw=index_count(total,"spatial candidate");
    auto pairs=w.alloc({raw},torch::kInt64), sorted=w.alloc({raw},torch::kInt64), unique=w.alloc({raw},torch::kInt64);
    if (index.count) spatial_pairs_kernel<JUNCTION,true><<<grid_for(index.count),THREADS,0,w.stream>>>(
        index.cells.data_ptr<int>(),index.lines.data_ptr<int>(),index.next.data_ptr<int>(),index.table.data_ptr<int>(),
        index.capacity,index.count,fits,heads.data_ptr<int>(),ids.data_ptr<int>(),next.data_ptr<int>(),
        endpoints.data_ptr<double>(),c,nullptr,offsets.data_ptr<int64_t>(),keys(pairs),error.data_ptr<int>());
    w.sort_keys(pairs,sorted,raw);
    count=w.unique(sorted,unique,raw,scalar);
    return unique.narrow(0,0,count);
}

__global__ void bridge_score_kernel(const Key* pairs,int n,const int* parent,const int* versions,
                                     const Fit* fits,Rejection* rejected,int64_t rejection_capacity,
                                     Config c,double* scores,Key* mapped) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int a=root(parent,first_id(pairs[i])), b=root(parent,second_id(pairs[i]));
    Key key=pair_key(min(a,b),max(a,b));
    mapped[i]=key; scores[i]=INFINITY;
    if (a==b || blocked(rejected,rejection_capacity,key,versions)) return;
    scores[i]=compatibility(fits[a],fits[b],c.cosine_limit,c.distance_limit,c.max_gap);
}
__global__ void bridge_best_kernel(const Key* pairs,const double* scores,int n,int* best) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || !isfinite(scores[i])) return;
    int lines[2]={first_id(pairs[i]),second_id(pairs[i])};
    for (int line:lines) {
        int old=best[line];
        while (old<0 || scores[i]<scores[old] || (scores[i]==scores[old] && i<old)) {
            int observed=atomicCAS(best+line,old,i);
            if (observed==old) break;
            old=observed;
        }
    }
}
__global__ void bridge_union_kernel(const Key* pairs,const double* scores,int n,const int* best,
                                     int* parent,int* versions,Fit* fits,int* heads,const int* ids,int* next,
                                     const double* endpoints,Rejection* rejected,int64_t rejection_capacity,Config c,int* attempted,
                                     int64_t* statistics,int* error) {
    int i=blockIdx.x, lane=threadIdx.x;
    if (i>=n || !isfinite(scores[i])) return;
    int a=first_id(pairs[i]), b=second_id(pairs[i]);
    if (best[a]!=i || best[b]!=i) return;
    if (!lane) atomicAdd(attempted,1);
    __shared__ Fit trial;
    int ha=heads[32*int64_t(a)+lane], hb=heads[32*int64_t(b)+lane], entry;
    UnionIterator it{ha,hb,ids,next};
    Vec anchor=fits[a].center, sum{}; int count=0;
    while ((entry=it.take())>=0) { sum=add(sum,sub(load(endpoints+3*int64_t(ids[entry])),anchor)); ++count; }
    count=warp_sum(count);
    for (int k=0; k<3; ++k) sum[k]=warp_sum(sum[k]);
    if (!lane) { trial.center=add(anchor,mul(sum,1./count)); trial.count=count; }
    __syncwarp();
    double covariance[9]={};
    it={ha,hb,ids,next};
    while ((entry=it.take())>=0) {
        Vec d=sub(load(endpoints+3*int64_t(ids[entry])),trial.center);
        for (int r=0; r<3; ++r) for (int col=0; col<3; ++col) covariance[r*3+col]+=d[r]*d[col];
    }
    for (int k=0; k<9; ++k) covariance[k]=warp_sum(covariance[k])/count;
    if (!lane) trial.direction=principal(covariance,&trial.ratio,&trial.variance);
    __syncwarp();
    double energy=0., low=INFINITY, high=-INFINITY;
    it={ha,hb,ids,next};
    while ((entry=it.take())>=0) {
        Vec d=sub(load(endpoints+3*int64_t(ids[entry])),trial.center);
        double t=dot(d,trial.direction);
        low=fmin(low,t); high=fmax(high,t);
        Vec residual=sub(d,mul(trial.direction,t)); energy+=dot(residual,residual);
    }
    energy=warp_sum(energy); low=warp_min(low); high=warp_max(high);
    if (!lane) {
        trial.low=low; trial.high=high; trial.rms=sqrt(fmax(energy/count,0.));
        increment(statistics,REFIT_TRIALS);
        if (!finite_fit(trial)) atomicOr(error,128);
        if (!finite_fit(trial) || trial.rms>c.merged_rms_limit) {
            reject(rejected,rejection_capacity,pairs[i],parent,versions,error);
            increment(statistics,REJECTED_RMS);
        }
    }
    __syncwarp();
    if (!finite_fit(trial) || trial.rms>c.merged_rms_limit) return;
    it={ha,hb,ids,next};
    int head=-1, tail=-1;
    while ((entry=it.take())>=0) { if (head<0) head=entry; else next[tail]=entry; tail=entry; }
    if (tail>=0) next[tail]=-1;
    heads[32*int64_t(a)+lane]=head; heads[32*int64_t(b)+lane]=-1;
    __syncwarp();
    if (!lane) { parent[b]=a; ++versions[a]; fits[a]=trial; increment(statistics,ACCEPTED_UNIONS); }
}

__global__ void candidate_points_kernel(const Key* pairs,int n,const Fit* fits,const int* heads,const int* ids,
                                         const int* next,const double* endpoints,const int* coords,Config c,
                                         double* points,int* batches) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Vec point;
    junction_intersection(first_id(pairs[i]),second_id(pairs[i]),fits,heads,ids,next,endpoints,c,point);
    store(points+3*int64_t(i),point); batches[i]=coords[4*int64_t(first_id(pairs[i]))];
}
__global__ void point_index_kernel(const double* points,const int* batches,int n,double width,
                                    int* cells,int* next,int* table,int64_t capacity,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int cell[4];
    if (!spatial_cell(load(points+3*int64_t(i)),batches[i],width,cell)) { atomicOr(error,256); return; }
    for (int k=0; k<4; ++k) cells[4*int64_t(i)+k]=cell[k];
    next[i]=atomicExch(table+spatial_bucket(cell,capacity),i);
}
SpatialIndex point_index(Workspace& w,const Tensor& points,const Tensor& batches,double width,
                         const Config& c,Tensor& error) {
    int n=points.size(0);
    SpatialIndex index{w.alloc({n,4},torch::kInt32),{},w.alloc({n},torch::kInt32),
        {},n,hash_capacity(n,c.hash_load_factor),width};
    index.table=w.alloc({index.capacity},torch::kInt32);
    C10_CUDA_CHECK(cudaMemsetAsync(index.table.data_ptr(),255,index.table.nbytes(),w.stream));
    if (n) point_index_kernel<<<grid_for(n),THREADS,0,w.stream>>>(points.data_ptr<double>(),batches.data_ptr<int>(),n,
        width,index.cells.data_ptr<int>(),index.next.data_ptr<int>(),index.table.data_ptr<int>(),index.capacity,error.data_ptr<int>());
    TORCH_CHECK(!w.read(error.data_ptr<int>()),"topology spatial cell coordinate capacity exceeded");
    return index;
}
template<bool ASSIGN>
__global__ void junction_cluster_kernel(const double* points,int n,const int* cells,const int* next,
                                         const int* table,int64_t capacity,Config c,int* parent,int* selected,
                                         int* assigned,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (!ASSIGN) selected[i]=0;
    if (parent[i]>=0) return;
    Vec point=load(points+3*int64_t(i));
    const int* source=cells+4*int64_t(i);
    int cell[4], best=i, visits=0; cell[3]=source[3];
    if (ASSIGN) best=INT_MAX;
    for (int dx=-1; dx<=1; ++dx) for (int dy=-1; dy<=1; ++dy) for (int dz=-1; dz<=1; ++dz) {
        cell[0]=source[0]+dx; cell[1]=source[1]+dy; cell[2]=source[2]+dz;
        for (int j=table[spatial_bucket(cell,capacity)]; j>=0; j=next[j]) {
            if (++visits>c.max_candidates_per_sample) { atomicOr(error,512); return; }
            if (!same_cell(cell,cells+4*int64_t(j))) continue;
            bool eligible=ASSIGN ? selected[j]!=0 : parent[j]<0;
            if (eligible && j<best && norm(sub(point,load(points+3*int64_t(j))))<=c.junction_cluster_radius) best=j;
        }
    }
    if (ASSIGN) {
        if (best<INT_MAX) { parent[i]=best; atomicAdd(assigned,1); }
    } else selected[i]=(best==i);
}
__global__ void junction_incidence_kernel(const Key* pairs,int n,const int* candidate_labels,
                                           const int* edge_labels,Key* incidence) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        incidence[2*int64_t(i)]=pair_key(edge_labels[first_id(pairs[i])],candidate_labels[i]);
        incidence[2*int64_t(i)+1]=pair_key(edge_labels[second_id(pairs[i])],candidate_labels[i]);
    }
}
__global__ void junction_seeds_kernel(const double* points,const int* batches,const int* parent,
                                       const int64_t* offsets,int n,double* initial,int* vertex_batches) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n && parent[i]==i) {
        int label=offsets[i];
        store(initial+3*int64_t(label),load(points+3*int64_t(i)));
        vertex_batches[label]=batches[i];
    }
}
__global__ void validate_junctions_kernel(const double* initial,const double* vertices,const int* rank,
                                          const Key* incidence,const int64_t* offsets,int n,const int* roots,
                                          const Fit* fits,const int* heads,const int* ids,const int* next,
                                          const double* endpoints,Config c,int* valid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Vec point=load(vertices+3*int64_t(i));
    bool pass=rank[i]==3 && norm(sub(point,load(initial+3*int64_t(i))))<=c.junction_cluster_radius;
    for (int64_t j=offsets[i]; j<offsets[i+1] && pass; ++j) {
        int line=roots[second_id(incidence[j])];
        pass=junction_supported(fits[line],line,point,heads,ids,next,endpoints,c);
    }
    valid[i]=pass;
}
__global__ void validate_cluster_extent_kernel(const double* points,const int* labels,int n,
                                                const double* vertices,double radius,int* valid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n && norm(sub(load(points+3*int64_t(i)),load(vertices+3*int64_t(labels[i]))))>radius)
        atomicExch(valid+labels[i],0);
}
__global__ void valid_flags_kernel(const int* valid,int n,int64_t* flags) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) flags[i]=valid[i]!=0;
}
__global__ void compact_junctions_kernel(const int* valid,const int64_t* offsets,int n,
                                         const double* old_initial,const double* old_vertices,const int* old_batches,
                                         const int* old_rank,const int* old_count,const double* old_eigen,
                                         const double* old_before,const double* old_after,double* initial,double* vertices,
                                         int* batches,int* rank,int* count,double* eigen,double* before,double* after) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || !valid[i]) return;
    int out=offsets[i];
    store(initial+3*int64_t(out),load(old_initial+3*int64_t(i)));
    store(vertices+3*int64_t(out),load(old_vertices+3*int64_t(i)));
    store(eigen+3*int64_t(out),load(old_eigen+3*int64_t(i)));
    batches[out]=old_batches[i]; rank[out]=old_rank[i]; count[out]=old_count[i];
    before[out]=old_before[i]; after[out]=old_after[i];
}
__global__ void remap_incidence_kernel(const Key* old,int n,const int* valid,const int64_t* offsets,Key* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) output[i]=valid[second_id(old[i])] ? pair_key(first_id(old[i]),offsets[second_id(old[i])]) : EMPTY;
}
__global__ void associate_queries_kernel(const int* coords,const double* endpoints,int n,const double* vertices,
                                          const int* cells,const int* next,const int* table,int64_t capacity,
                                          Config c,int* labels,int8_t* kinds,int64_t* statistics,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Vec point=load(endpoints+3*int64_t(i)), query;
    for (int k=0; k<3; ++k) query[k]=coords[4*int64_t(i)+k+1]+.5-c.grid[k]*.5;
    int source[4], cell[4], best=-1, visits=0; double best_distance=INFINITY;
    if (!spatial_cell(point,coords[4*int64_t(i)],c.junction_distance,source)) { atomicOr(error,256); return; }
    cell[3]=source[3];
    for (int dx=-1; dx<=1; ++dx) for (int dy=-1; dy<=1; ++dy) for (int dz=-1; dz<=1; ++dz) {
        cell[0]=source[0]+dx; cell[1]=source[1]+dy; cell[2]=source[2]+dz;
        for (int j=table[spatial_bucket(cell,capacity)]; j>=0; j=next[j]) {
            if (++visits>c.max_candidates_per_sample) { atomicOr(error,512); return; }
            if (!same_cell(cell,cells+4*int64_t(j))) continue;
            Vec vertex=load(vertices+3*int64_t(j)); double distance=norm(sub(vertex,point));
            if (distance<=c.junction_distance && (distance<best_distance || (distance==best_distance && j<best)) &&
                norm(sub(vertex,query))<=c.junction_support_radius) { best=j; best_distance=distance; }
        }
    }
    labels[i]=best;
    if (best>=0 && kinds[i]!=1) {
        int old=kinds[i];
        increment(statistics,old==0 ? INSUFFICIENT : old==2 ? UNCERTAIN : old==3 ? REJECTED_DISTANCE : DEGENERATE_DIRECTION,-1);
        kinds[i]=4; increment(statistics,VERTEX_CANDIDATE);
    }
}
__global__ void carrier_projection_kernel(const int64_t* offsets,const int* incidence,const double* centers,
                                           const double* directions,const double* vertices,int n,double* projection) {
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if (line>=n) return;
    Vec direction=load(directions+3*int64_t(line)), center=load(centers+3*int64_t(line));
    for (int64_t i=offsets[line]; i<offsets[line+1]; ++i)
        projection[i]=dot(sub(load(vertices+3*int64_t(incidence[i])),center),direction);
}
__global__ void carrier_graph_kernel(const int64_t* offsets,const int* incidence,
                                      const double* vertices,int n,int* group_pairs,Key* output) {
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if (line>=n) return;
    int64_t begin=offsets[line], end=offsets[line+1];
    group_pairs[2*int64_t(line)]=group_pairs[2*int64_t(line)+1]=-1;
    if (end-begin==2) {
        group_pairs[2*int64_t(line)]=min(incidence[begin],incidence[begin+1]);
        group_pairs[2*int64_t(line)+1]=max(incidence[begin],incidence[begin+1]);
    }

    for (int64_t i=begin; i<end; ++i) {
        int a=incidence[i], best=i+1<end ? incidence[i+1] : -1;
        output[i]=best<0 || norm(sub(load(vertices+3*int64_t(a)),load(vertices+3*int64_t(best))))<=1e-6
            ? EMPTY : pair_key(min(a,best),max(a,best));
    }
}

Tensor carrier_order(Workspace& w,const Tensor& offsets,const Tensor& incidence,const Tensor& centers,
                     const Tensor& directions,const Tensor& vertices) {
    int n=centers.size(0), count=incidence.numel();
    auto projection=w.alloc({count},torch::kFloat64), sorted_projection=w.alloc({count},torch::kFloat64);
    auto sorted_ids=w.alloc({count},torch::kInt32);
    if (count) {
        carrier_projection_kernel<<<grid_for(n),THREADS,0,w.stream>>>(offsets.data_ptr<int64_t>(),incidence.data_ptr<int>(),
            centers.data_ptr<double>(),directions.data_ptr<double>(),vertices.data_ptr<double>(),n,projection.data_ptr<double>());
        size_t bytes=0;
        C10_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr,bytes,projection.data_ptr<double>(),
            sorted_projection.data_ptr<double>(),incidence.data_ptr<int>(),sorted_ids.data_ptr<int>(),count,n,
            offsets.data_ptr<int64_t>(),offsets.data_ptr<int64_t>()+1,0,64,w.stream));
        C10_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(w.temp(bytes),bytes,projection.data_ptr<double>(),
            sorted_projection.data_ptr<double>(),incidence.data_ptr<int>(),sorted_ids.data_ptr<int>(),count,n,
            offsets.data_ptr<int64_t>(),offsets.data_ptr<int64_t>()+1,0,64,w.stream));
    }
    return sorted_ids;
}

    struct JunctionGraph {
        Tensor initial, vertices, batches, rank, count, eigen, before, after, incidence_ids, incidence_offsets;
        int candidates, rejected;
    };
    JunctionGraph build_junction_graph(Workspace& w,const Tensor& roots,const Fit* fits,const Tensor& heads,
                                       const Tensor& ids,const Tensor& next,const Tensor& endpoints,const Tensor& coords,
                                       const Tensor& edge_labels,const Tensor& centers,const Tensor& directions,
                                       Tensor& vertex_labels,Tensor& kinds,const Config& c,Tensor& scalar,Tensor& error,
                                       Tensor& statistics) {
        int nf=roots.numel(), n=coords.size(0), nj;
        auto spatial=segment_index(w,roots,fits,coords,std::max({c.junction_extension,c.junction_distance,1.}),
                                   c.junction_extension,c,error);
        auto pairs=spatial_pairs<true>(w,spatial,fits,heads,ids,next,endpoints,c,scalar,error,nj);
        auto points=w.alloc({nj,3},torch::kFloat64), batches=w.alloc({nj},torch::kInt32);
        if (nj) candidate_points_kernel<<<grid_for(nj),THREADS,0,w.stream>>>(keys(pairs),nj,fits,heads.data_ptr<int>(),
            ids.data_ptr<int>(),next.data_ptr<int>(),endpoints.data_ptr<double>(),coords.data_ptr<int>(),c,
            points.data_ptr<double>(),batches.data_ptr<int>());
        auto point_hash=point_index(w,points,batches,c.junction_cluster_radius,c,error);
        auto parent=w.alloc({nj},torch::kInt32), selected=w.alloc({nj},torch::kInt32), assigned=w.alloc({1},torch::kInt32);
        C10_CUDA_CHECK(cudaMemsetAsync(parent.data_ptr(),255,parent.nbytes(),w.stream));
        int remaining=nj, rounds=0;
        while (remaining) {
            C10_CUDA_CHECK(cudaMemsetAsync(assigned.data_ptr(),0,sizeof(int),w.stream));
            junction_cluster_kernel<false><<<grid_for(nj),THREADS,0,w.stream>>>(points.data_ptr<double>(),nj,
                point_hash.cells.data_ptr<int>(),point_hash.next.data_ptr<int>(),point_hash.table.data_ptr<int>(),
                point_hash.capacity,c,parent.data_ptr<int>(),selected.data_ptr<int>(),assigned.data_ptr<int>(),error.data_ptr<int>());
            junction_cluster_kernel<true><<<grid_for(nj),THREADS,0,w.stream>>>(points.data_ptr<double>(),nj,
                point_hash.cells.data_ptr<int>(),point_hash.next.data_ptr<int>(),point_hash.table.data_ptr<int>(),
                point_hash.capacity,c,parent.data_ptr<int>(),selected.data_ptr<int>(),assigned.data_ptr<int>(),error.data_ptr<int>());
            TORCH_CHECK(!w.read(error.data_ptr<int>()),"topology max_candidates_per_sample exceeded in junction clustering");
            int progress=w.read(assigned.data_ptr<int>());
            TORCH_CHECK(progress>0 && ++rounds<=c.max_rounds,"topology max_rounds exceeded in bounded junction clustering");
            remaining-=progress;
        }
        auto flags=w.alloc({int64_t(nj)+1},torch::kInt64,true), offsets=w.alloc({int64_t(nj)+1},torch::kInt64);
        if (nj) root_flags_kernel<<<grid_for(nj),THREADS,0,w.stream>>>(parent.data_ptr<int>(),nj,flags.data_ptr<int64_t>());
        w.scan(flags,offsets,nj+1);
        int provisional=w.read(offsets.data_ptr<int64_t>()+nj);
        auto labels=w.alloc({nj},torch::kInt32);
        auto initial=w.alloc({provisional,3},torch::kFloat64), vertices=w.alloc({provisional,3},torch::kFloat64);
        auto vertex_batches=w.alloc({provisional},torch::kInt32);
        if (nj) {
            labels_kernel<<<grid_for(nj),THREADS,0,w.stream>>>(parent.data_ptr<int>(),nj,offsets.data_ptr<int64_t>(),labels.data_ptr<int>());
            junction_seeds_kernel<<<grid_for(nj),THREADS,0,w.stream>>>(points.data_ptr<double>(),batches.data_ptr<int>(),
                parent.data_ptr<int>(),offsets.data_ptr<int64_t>(),nj,initial.data_ptr<double>(),vertex_batches.data_ptr<int>());
        }
        int raw=index_count(int64_t(nj)*2,"junction incidence");
        auto incidence=w.alloc({raw},torch::kInt64), sorted=w.alloc({raw},torch::kInt64), unique=w.alloc({raw},torch::kInt64);
        if (nj) junction_incidence_kernel<<<grid_for(nj),THREADS,0,w.stream>>>(keys(pairs),nj,labels.data_ptr<int>(),
            edge_labels.data_ptr<int>(),keys(incidence));
        w.sort_keys(incidence,sorted,raw);
        int ni=w.unique(sorted,unique,raw,scalar);
        auto line_counts=w.alloc({int64_t(nf)+1},torch::kInt64,true);
        if (ni) key_counts_kernel<<<grid_for(ni),THREADS,0,w.stream>>>(keys(unique),ni,line_counts.data_ptr<int64_t>(),keys(incidence));
        w.sort_keys(incidence,sorted,ni);
        auto vertex_counts=w.alloc({int64_t(provisional)+1},torch::kInt64,true);
        auto vertex_offsets=w.alloc({int64_t(provisional)+1},torch::kInt64);
        if (ni) key_counts_kernel<<<grid_for(ni),THREADS,0,w.stream>>>(keys(sorted),ni,vertex_counts.data_ptr<int64_t>());
        w.scan(vertex_counts,vertex_offsets,provisional+1);
        auto rank=w.alloc({provisional},torch::kInt32), count=w.alloc({provisional},torch::kInt32);
        auto eigen=w.alloc({provisional,3},torch::kFloat64), before=w.alloc({provisional},torch::kFloat64);
        auto after=w.alloc({provisional},torch::kFloat64), valid=w.alloc({provisional},torch::kInt32);
        if (provisional) {
            qem_kernel<<<provisional,32,0,w.stream>>>(initial.data_ptr<double>(),centers.data_ptr<double>(),
                directions.data_ptr<double>(),keys(sorted),vertex_offsets.data_ptr<int64_t>(),provisional,c,
                vertices.data_ptr<double>(),rank.data_ptr<int>(),count.data_ptr<int>(),eigen.data_ptr<double>(),
                before.data_ptr<double>(),after.data_ptr<double>(),statistics.data_ptr<int64_t>());
            validate_junctions_kernel<<<grid_for(provisional),THREADS,0,w.stream>>>(initial.data_ptr<double>(),
                vertices.data_ptr<double>(),rank.data_ptr<int>(),keys(sorted),vertex_offsets.data_ptr<int64_t>(),provisional,
                roots.data_ptr<int>(),fits,heads.data_ptr<int>(),ids.data_ptr<int>(),next.data_ptr<int>(),
                endpoints.data_ptr<double>(),c,valid.data_ptr<int>());
        }
        if (nj) validate_cluster_extent_kernel<<<grid_for(nj),THREADS,0,w.stream>>>(points.data_ptr<double>(),
            labels.data_ptr<int>(),nj,vertices.data_ptr<double>(),c.junction_cluster_radius,valid.data_ptr<int>());
        C10_CUDA_CHECK(cudaMemsetAsync(vertex_counts.data_ptr(),0,vertex_counts.nbytes(),w.stream));
        if (provisional) valid_flags_kernel<<<grid_for(provisional),THREADS,0,w.stream>>>(valid.data_ptr<int>(),provisional,vertex_counts.data_ptr<int64_t>());
        w.scan(vertex_counts,vertex_offsets,provisional+1);
        int nv=w.read(vertex_offsets.data_ptr<int64_t>()+provisional);
        JunctionGraph result{w.alloc({nv,3},torch::kFloat64),w.alloc({nv,3},torch::kFloat64),
            w.alloc({nv},torch::kInt32),w.alloc({nv},torch::kInt32),w.alloc({nv},torch::kInt32),
            w.alloc({nv,3},torch::kFloat64),w.alloc({nv},torch::kFloat64),w.alloc({nv},torch::kFloat64),
            {},w.alloc({int64_t(nf)+1},torch::kInt64),nj,provisional-nv};
        if (provisional) compact_junctions_kernel<<<grid_for(provisional),THREADS,0,w.stream>>>(valid.data_ptr<int>(),
            vertex_offsets.data_ptr<int64_t>(),provisional,initial.data_ptr<double>(),vertices.data_ptr<double>(),
            vertex_batches.data_ptr<int>(),rank.data_ptr<int>(),count.data_ptr<int>(),eigen.data_ptr<double>(),
            before.data_ptr<double>(),after.data_ptr<double>(),result.initial.data_ptr<double>(),result.vertices.data_ptr<double>(),
            result.batches.data_ptr<int>(),result.rank.data_ptr<int>(),result.count.data_ptr<int>(),
            result.eigen.data_ptr<double>(),result.before.data_ptr<double>(),result.after.data_ptr<double>());
        if (ni) remap_incidence_kernel<<<grid_for(ni),THREADS,0,w.stream>>>(keys(unique),ni,valid.data_ptr<int>(),
            vertex_offsets.data_ptr<int64_t>(),keys(incidence));
        w.sort_keys(incidence,sorted,ni);
        ni=w.unique(sorted,unique,ni,scalar);
        result.incidence_ids=w.alloc({ni},torch::kInt32);
        C10_CUDA_CHECK(cudaMemsetAsync(line_counts.data_ptr(),0,line_counts.nbytes(),w.stream));
        if (ni) {
            key_counts_kernel<<<grid_for(ni),THREADS,0,w.stream>>>(keys(unique),ni,line_counts.data_ptr<int64_t>());
            decode_keys_kernel<<<grid_for(ni),THREADS,0,w.stream>>>(keys(unique),ni,result.incidence_ids.data_ptr<int>());
        }
        w.scan(line_counts,result.incidence_offsets,nf+1);
        auto vertex_hash=point_index(w,result.vertices,result.batches,c.junction_distance,c,error);
        if (n) associate_queries_kernel<<<grid_for(n),THREADS,0,w.stream>>>(coords.data_ptr<int>(),endpoints.data_ptr<double>(),
            n,result.vertices.data_ptr<double>(),vertex_hash.cells.data_ptr<int>(),vertex_hash.next.data_ptr<int>(),
            vertex_hash.table.data_ptr<int>(),vertex_hash.capacity,c,vertex_labels.data_ptr<int>(),kinds.data_ptr<int8_t>(),
            statistics.data_ptr<int64_t>(),error.data_ptr<int>());
        return result;
    }
