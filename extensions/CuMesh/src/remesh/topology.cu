#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/cub.cuh>
#include <cmath>
#include <limits>
#include <set>
#include <string>
#include <vector>
#include "../hash/hash.cuh"
#include "topology_voxel27.cuh"

namespace {
using namespace voxel27;
namespace py = pybind11;
using Tensor = torch::Tensor;
using Key = unsigned long long;
constexpr Key EMPTY=~Key(0), LOCK=EMPTY-1;
constexpr int THREADS=128;

struct Config {
    double noise_sigma=.01, band=2.5, voxel_center_distance=1.;
    double line_rms_floor=.05, line_rms_sigma=2.2, angle_degrees=8.;
    double line_distance_floor=.25, line_distance_sigma=10., max_gap=2.5, qem_rcond=1e-6;
    double feature_mean[3]={0.,0.,0.}, feature_std[3]={1.,1.,1.}, output_origin[3]={0.,0.,0.};
    double output_scale=1., hash_load_factor=.5;
    int grid[3]={1024,1024,1024}, blocks[3], block_size=16, batch_count=1, max_rounds=256;
    int channels=3, normalization_channels=3;
    int64_t max_workspace_bytes=int64_t(4)*1024*1024*1024, max_support_entries=64000000;
    int64_t block_volume;
    double rms_limit, distance_limit, cosine_limit;
};

Config parse_config(const py::dict& dictionary) {
    Config c;
    const std::set<std::string> known={
        "noise_sigma","band","voxel_center_distance","line_rms_floor","line_rms_sigma","angle_degrees",
        "line_distance_floor","line_distance_sigma","max_gap","qem_rcond","grid_shape","block_size","batch_count",
        "feature_mean","feature_std","output_origin","output_scale","hash_load_factor","max_workspace_bytes",
        "max_rounds","max_support_entries"};
    for (auto item:dictionary) {
        TORCH_CHECK(py::isinstance<py::str>(item.first),"topology config keys must be strings");
        auto key=py::cast<std::string>(item.first);
        TORCH_CHECK(known.count(key),"unknown topology config field: ",key);
    }
    auto number=[&](const char* key, double& value) {
        if (dictionary.contains(key)) value=py::cast<double>(dictionary[key]);
        TORCH_CHECK(std::isfinite(value),"topology config ",key," must be finite");
    };
    auto integer=[&](const char* key, int64_t value) {
        if (dictionary.contains(key)) {
            TORCH_CHECK(py::isinstance<py::int_>(dictionary[key]) && !py::isinstance<py::bool_>(dictionary[key]),
                        "topology config ",key," must be an integer");
            value=py::cast<int64_t>(dictionary[key]);
        }
        TORCH_CHECK(value>0,"topology config ",key," must be positive");
        return value;
    };
    number("noise_sigma",c.noise_sigma); number("band",c.band);
    number("voxel_center_distance",c.voxel_center_distance);
    number("line_rms_floor",c.line_rms_floor); number("line_rms_sigma",c.line_rms_sigma);
    number("angle_degrees",c.angle_degrees); number("line_distance_floor",c.line_distance_floor);
    number("line_distance_sigma",c.line_distance_sigma); number("max_gap",c.max_gap);
    number("qem_rcond",c.qem_rcond); number("output_scale",c.output_scale); number("hash_load_factor",c.hash_load_factor);
    TORCH_CHECK(c.noise_sigma>=0 && c.line_rms_floor>=0 && c.line_rms_sigma>=0 &&
                c.line_distance_floor>=0 && c.line_distance_sigma>=0,"noise/error scales must be nonnegative");
    TORCH_CHECK(c.band>0 && c.voxel_center_distance>0 && c.angle_degrees>0 && c.angle_degrees<90 &&
                c.max_gap>0 && c.output_scale>0,"invalid positive topology geometry thresholds");
    TORCH_CHECK(c.qem_rcond>0 && c.qem_rcond<1 && c.hash_load_factor>0 && c.hash_load_factor<1,
                "qem_rcond and hash_load_factor must be in (0,1)");
    int64_t block_size=integer("block_size",c.block_size), batches=integer("batch_count",c.batch_count);
    int64_t rounds=integer("max_rounds",c.max_rounds);
    TORCH_CHECK(block_size<=1024 && batches<std::numeric_limits<int>::max() && rounds<std::numeric_limits<int>::max(),
                "block_size/batch_count/max_rounds index capacity exceeded");
    c.block_size=block_size; c.batch_count=batches; c.max_rounds=rounds;
    c.max_workspace_bytes=integer("max_workspace_bytes",c.max_workspace_bytes);
    c.max_support_entries=integer("max_support_entries",c.max_support_entries);
    if (dictionary.contains("grid_shape")) {
        auto values=py::cast<py::sequence>(dictionary["grid_shape"]);
        TORCH_CHECK(values.size()==3,"grid_shape must have three entries");
        for (int i=0; i<3; ++i) {
            TORCH_CHECK(py::isinstance<py::int_>(values[i]) && !py::isinstance<py::bool_>(values[i]),
                        "grid_shape entries must be integers");
            int64_t value=py::cast<int64_t>(values[i]);
            TORCH_CHECK(value>0 && value<std::numeric_limits<int>::max(),"invalid grid_shape");
            c.grid[i]=value;
        }
    }
    auto triple=[&](const char* name,double* output,bool positive,bool normalization=false) {
        int channels=3;
        if (dictionary.contains(name)) {
            auto values=py::cast<std::vector<double>>(dictionary[name]);
            TORCH_CHECK(values.size()==3 || (normalization && values.size()==6),
                        name,normalization ? " must have three or six entries" : " must have three entries");
            channels=values.size();
            for (double value:values)
                TORCH_CHECK(std::isfinite(value) && (!positive || value>0),"invalid ",name);
            for (int i=0; i<3; ++i) output[i]=values[channels-3+i];
        }
        for (int i=0; i<3; ++i) TORCH_CHECK(std::isfinite(output[i]) && (!positive || output[i]>0),
                                                         "invalid ",name);
        return channels;
    };
    c.normalization_channels=triple("feature_mean",c.feature_mean,false,true);
    TORCH_CHECK(triple("feature_std",c.feature_std,true,true)==c.normalization_channels,
                "feature_mean and feature_std require matching channels");
    triple("output_origin",c.output_origin,false);
    int64_t key_space=c.batch_count;
    for (int i=0; i<3; ++i) {
        TORCH_CHECK(key_space<=(std::numeric_limits<int64_t>::max()-1)/c.grid[i],"grid key capacity exceeded");
        key_space*=c.grid[i];
        c.blocks[i]=(int64_t(c.grid[i])+c.block_size-1)/c.block_size;
    }
    c.block_volume=int64_t(c.block_size)*c.block_size*c.block_size;
    c.rms_limit=std::max(c.line_rms_floor,c.line_rms_sigma*c.noise_sigma);
    c.distance_limit=std::max(c.line_distance_floor,c.line_distance_sigma*c.noise_sigma);
    TORCH_CHECK(std::isfinite(c.rms_limit) && c.rms_limit>0 && std::isfinite(c.distance_limit) && c.distance_limit>0,
                "effective RMS and line distance limits must be positive and finite");
    c.cosine_limit=std::cos(c.angle_degrees*3.14159265358979323846/180.);
    return c;
}

// All allocations, including CUB scratch and returned tensors, share the explicit budget.
struct Workspace {
    torch::TensorOptions options;
    cudaStream_t stream;
    int64_t limit, used=0, scratch_bytes=0;
    Tensor scratch;
    Workspace(const Tensor& input,int64_t bytes):options(input.options()),stream(at::cuda::getCurrentCUDAStream()),limit(bytes) {}
    Tensor alloc(std::vector<int64_t> shape,torch::ScalarType type,bool zero=false) {
        int64_t count=1;
        for (int64_t extent:shape) {
            TORCH_CHECK(extent>=0 && (extent==0 || count<=std::numeric_limits<int64_t>::max()/extent),
                        "topology workspace shape overflow");
            count*=extent;
        }
        int size=c10::elementSize(type);
        TORCH_CHECK(count<=((limit-used)/size),"topology max_workspace_bytes exceeded (",limit," bytes)");
        used+=count*size;
        return zero ? torch::zeros(shape,options.dtype(type)) : torch::empty(shape,options.dtype(type));
    }
    void* temp(size_t bytes) {
        TORCH_CHECK(bytes<=size_t(limit),"topology max_workspace_bytes exceeded by CUB workspace");
        if (int64_t(bytes)>scratch_bytes) {
            used-=scratch_bytes;
            scratch=Tensor();
            scratch=alloc({int64_t(bytes)},torch::kUInt8);
            scratch_bytes=bytes;
        }
        return scratch.data_ptr();
    }
    template<class T> T read(const T* pointer) {
        T result;
        C10_CUDA_CHECK(cudaMemcpyAsync(&result,pointer,sizeof(T),cudaMemcpyDeviceToHost,stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        return result;
    }
    void scan(const Tensor& source,Tensor& destination,int count) {
        size_t bytes=0;
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr,bytes,source.data_ptr<int64_t>(),destination.data_ptr<int64_t>(),count,stream));
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp(bytes),bytes,source.data_ptr<int64_t>(),destination.data_ptr<int64_t>(),count,stream));
    }
    void sort_keys(const Tensor& source,Tensor& destination,int count) {
        if (!count) return;
        size_t bytes=0;
        auto a=reinterpret_cast<const Key*>(source.data_ptr<int64_t>());
        auto b=reinterpret_cast<Key*>(destination.data_ptr<int64_t>());
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr,bytes,a,b,count,0,64,stream));
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(temp(bytes),bytes,a,b,count,0,64,stream));
    }
    template<class A,class B> void sort_pairs(const A* a,A* b,const B* x,B* y,int count,int end_bit=sizeof(A)*8) {
        if (!count) return;
        size_t bytes=0;
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr,bytes,a,b,x,y,count,0,end_bit,stream));
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp(bytes),bytes,a,b,x,y,count,0,end_bit,stream));
    }
    int unique(const Tensor& source,Tensor& destination,int count,Tensor& scalar);
};

__global__ void trim_empty_kernel(const Key* keys,int* count) {
    if (*count && keys[*count-1]==EMPTY) --*count;
}
int Workspace::unique(const Tensor& source,Tensor& destination,int count,Tensor& scalar) {
    if (!count) return 0;
    size_t bytes=0;
    auto a=reinterpret_cast<const Key*>(source.data_ptr<int64_t>());
    auto b=reinterpret_cast<Key*>(destination.data_ptr<int64_t>());
    C10_CUDA_CHECK(cub::DeviceSelect::Unique(nullptr,bytes,a,b,scalar.data_ptr<int>(),count,stream));
    C10_CUDA_CHECK(cub::DeviceSelect::Unique(temp(bytes),bytes,a,b,scalar.data_ptr<int>(),count,stream));
    trim_empty_kernel<<<1,1,0,stream>>>(b,scalar.data_ptr<int>());
    return read(scalar.data_ptr<int>());
}

int grid_for(int64_t count) {
    TORCH_CHECK(count<=int64_t(std::numeric_limits<int>::max())*THREADS,"CUDA launch capacity exceeded");
    return (count+THREADS-1)/THREADS;
}
int index_count(int64_t count,const char* name) {
    TORCH_CHECK(count>=0 && count<std::numeric_limits<int>::max(),name," index capacity exceeded");
    return count;
}
int64_t hash_capacity(int64_t count,double load) {
    long double size=std::ceil(static_cast<long double>(count)/load);
    TORCH_CHECK(size<=std::numeric_limits<int64_t>::max()/16,"hash capacity exceeded");
    return std::max<int64_t>(2,static_cast<int64_t>(size));
}
Key* keys(Tensor& tensor) { return reinterpret_cast<Key*>(tensor.data_ptr<int64_t>()); }

__device__ Key voxel_key(int batch,int x,int y,int z,const Config& c) {
    return ((Key(batch)*c.grid[0]+x)*c.grid[1]+y)*c.grid[2]+z;
}
__device__ Key pair_key(int first,int second) { return (Key(first)<<32)|unsigned(second); }
__device__ int first_id(Key key) { return int(key>>32); }
__device__ int second_id(Key key) { return int(key&0xffffffff); }
__device__ int root(const int* parent,int index) {
    while (parent[index]!=index) index=parent[index];
    return index;
}
__device__ bool query(const int* coordinates,int block,int64_t local,const Config& c,int xyz[3]) {
    int64_t x=coordinates[4*int64_t(block)+1]*int64_t(c.block_size)+local/(c.block_size*c.block_size);
    int64_t y=coordinates[4*int64_t(block)+2]*int64_t(c.block_size)+(local/c.block_size)%c.block_size;
    int64_t z=coordinates[4*int64_t(block)+3]*int64_t(c.block_size)+local%c.block_size;
    if (x>=c.grid[0] || y>=c.grid[1] || z>=c.grid[2]) return false;
    xyz[0]=x; xyz[1]=y; xyz[2]=z;
    return true;
}

__global__ void validate_blocks_kernel(const int* coords,int count,Config c,Key* table,int64_t capacity,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int batch=coords[4*int64_t(i)];
    bool valid=batch>=0 && batch<c.batch_count;
    for (int k=0; k<3; ++k) valid=valid && coords[4*int64_t(i)+k+1]>=0 && coords[4*int64_t(i)+k+1]<c.blocks[k];
    if (!valid) { atomicOr(error,1); return; }
    Key key=((Key(batch)*c.blocks[0]+coords[4*int64_t(i)+1])*c.blocks[1]+coords[4*int64_t(i)+2])*c.blocks[2]+coords[4*int64_t(i)+3];
    size_t slot=hash(uint64_t(key),capacity);
    for (int64_t probe=0; probe<capacity; ++probe) {
        Key old=atomicCAS(table+slot,EMPTY,key);
        if (old==EMPTY) return;
        if (old==key) { atomicOr(error,2); return; }
        slot=(slot+1)%capacity;
    }
    atomicOr(error,4);
}

template<class scalar_t>
__device__ Vec displacement(const scalar_t* feats,int64_t handle,const Config& c) {
    Vec v;
    int64_t edge_offset=handle*c.channels+c.channels-3;
    for (int k=0; k<3; ++k) v[k]=double(feats[edge_offset+k])*c.feature_std[k]+c.feature_mean[k];
    return v;
}
template<class scalar_t>
__global__ void active_counts_kernel(const int* coords,const scalar_t* feats,int blocks,Config c,int64_t* counts,int* error) {
    int block=blockIdx.x;
    int64_t count=0;
    for (int64_t local=threadIdx.x; local<c.block_volume; local+=blockDim.x) {
        int xyz[3];
        if (!query(coords,block,local,c,xyz)) continue;
        Vec v=displacement(feats,block*c.block_volume+local,c);
        if (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2])) { atomicOr(error,8); continue; }
        if (hypot(hypot(v[0],v[1]),v[2])<c.band) ++count;
    }
    __shared__ typename cub::BlockReduce<int64_t,THREADS>::TempStorage storage;
    count=cub::BlockReduce<int64_t,THREADS>(storage).Sum(count);
    if (!threadIdx.x) counts[block]=count;
}
template<class scalar_t>
__global__ void active_emit_kernel(const int* coords,const scalar_t* feats,int blocks,Config c,
                                    const int64_t* offsets,Key* output,int64_t* handles) {
    int block=blockIdx.x;
    __shared__ unsigned cursor;
    if (!threadIdx.x) cursor=0;
    __syncthreads();
    for (int64_t local=threadIdx.x; local<c.block_volume; local+=blockDim.x) {
        int xyz[3];
        if (!query(coords,block,local,c,xyz)) continue;
        int64_t handle=block*c.block_volume+local;
        Vec v=displacement(feats,handle,c);
        if (hypot(hypot(v[0],v[1]),v[2])>=c.band) continue;
        int64_t index=offsets[block]+atomicAdd(&cursor,1u);
        output[index]=voxel_key(coords[4*int64_t(block)],xyz[0],xyz[1],xyz[2],c);
        handles[index]=handle;
    }
}
template<class scalar_t>
__global__ void endpoints_kernel(const int* block_coords,const scalar_t* feats,const int64_t* handles,int count,
                                  Config c,int* coords,double* endpoints,const Key* sorted_keys,
                                  Key* table,int* values,int64_t capacity) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int64_t handle=handles[i];
    int block=handle/c.block_volume, xyz[3];
    query(block_coords,block,handle%c.block_volume,c,xyz);
    coords[4*int64_t(i)]=block_coords[4*int64_t(block)];
    Vec endpoint=displacement(feats,handle,c);
    for (int k=0; k<3; ++k) {
        coords[4*int64_t(i)+k+1]=xyz[k];
        endpoint[k]+=xyz[k]+.5-c.grid[k]*.5;
    }
    store(endpoints+3*int64_t(i),endpoint);
    size_t slot=hash(uint64_t(sorted_keys[i]),capacity);
    while (atomicCAS(table+slot,EMPTY,sorted_keys[i])!=EMPTY) slot=(slot+1)%capacity;
    values[slot]=i;
}
__global__ void neighbors_kernel(const int* coords,int count,Config c,const Key* table,const int* values,
                                  int64_t capacity,int* neighbors,int* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int found=0, slot=0;
    for (int dx=-1; dx<=1; ++dx) for (int dy=-1; dy<=1; ++dy) for (int dz=-1; dz<=1; ++dz,++slot) {
        int x=coords[4*int64_t(i)+1]+dx, y=coords[4*int64_t(i)+2]+dy, z=coords[4*int64_t(i)+3]+dz, result=-1;
        if (x>=0 && y>=0 && z>=0 && x<c.grid[0] && y<c.grid[1] && z<c.grid[2]) {
            Key key=voxel_key(coords[4*int64_t(i)],x,y,z,c);
            size_t h=hash(uint64_t(key),capacity);
            for (int64_t probe=0; probe<capacity; ++probe) {
                if (table[h]==EMPTY) break;
                if (table[h]==key) { result=values[h]; break; }
                h=(h+1)%capacity;
            }
        }
        neighbors[27*int64_t(i)+slot]=result;
        found+=result>=0;
    }
    counts[i]=found;
}

enum Stat { INSUFFICIENT, VERTEX_CANDIDATE, EDGE_CANDIDATE, REJECTED_DISTANCE, DEGENERATE_DIRECTION,
            REFIT_TRIALS, ACCEPTED_UNIONS, REJECTED_GEOMETRY, REJECTED_RMS, QEM_FULL, QEM_PARTIAL,
            QEM_NO_LINES, DEGENERATE_CYCLES, STAT_COUNT };
__device__ void increment(int64_t* counters,int index,int64_t value=1) {
    atomicAdd(reinterpret_cast<unsigned long long*>(counters+index),static_cast<unsigned long long>(value));
}
__global__ void classify_kernel(const int* coords,const double* endpoints,const int* neighbors,const int* counts,
                                 int n,Config c,int8_t* kinds,double* rms,double* span,double* distance,
                                 Fit* fits,int* vertex_parent,int* edge_parent,int64_t* support_counts,
                                 int64_t* pair_counts,int64_t* statistics,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    rms[i]=distance[i]=NAN; span[i]=0.; kinds[i]=0;
    vertex_parent[i]=edge_parent[i]=-1; support_counts[i]=pair_counts[i]=0;
    if (counts[i]<4) { increment(statistics,INSUFFICIENT); return; }
    int ids[27], count=0;
    for (int k=0; k<27; ++k) if (neighbors[27*int64_t(i)+k]>=0) ids[count++]=neighbors[27*int64_t(i)+k];
    Fit fit=fit_neighborhood(endpoints,ids,count);
    if (!finite_fit(fit)) { atomicOr(error,128); return; }
    fits[i]=fit; rms[i]=fit.rms; span[i]=fit.high-fit.low;
    if (fit.rms>c.rms_limit) { kinds[i]=2; vertex_parent[i]=i; increment(statistics,VERTEX_CANDIDATE); return; }
    kinds[i]=1;
    if (span[i]>1e-6) {
        Vec query_center;
        for (int k=0; k<3; ++k) query_center[k]=coords[4*int64_t(i)+k+1]+.5-c.grid[k]*.5;
        distance[i]=norm(cross(sub(query_center,fit.center),fit.direction));
        if (distance[i]>=c.voxel_center_distance) { kinds[i]=3; increment(statistics,REJECTED_DISTANCE); return; }
        edge_parent[i]=i; support_counts[i]=count;
    } else increment(statistics,DEGENERATE_DIRECTION);
    increment(statistics,EDGE_CANDIDATE);
}
__global__ void initialize_adjacency_kernel(const int* neighbors,int n,const int* edge_parent,int64_t* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || edge_parent[i]<0) return;
    int count=0;
    for (int k=0; k<27; ++k) {
        int j=neighbors[27*int64_t(i)+k];
        count+=(j>i && edge_parent[j]>=0);
    }
    counts[i]=count;
}
__global__ void support_adjacency_kernel(const int* neighbors,int n,const int* edge_parent,
                                          const int64_t* support_offsets,const int64_t* pair_offsets,
                                          int* heads,int* ids,int* next,Key* pairs) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int tail[32];
    for (int k=0; k<32; ++k) heads[32*int64_t(i)+k]=tail[k]=-1;
    if (edge_parent[i]<0) return;
    int64_t cursor=support_offsets[i], pair_cursor=pair_offsets[i];
    for (int k=0; k<27; ++k) {
        int j=neighbors[27*int64_t(i)+k];
        if (j<0) continue;
        int shard=j&31, entry=cursor++;
        ids[entry]=j; next[entry]=-1;
        if (tail[shard]<0) heads[32*int64_t(i)+shard]=entry;
        else next[tail[shard]]=entry;
        tail[shard]=entry;
        if (j>i && edge_parent[j]>=0) pairs[pair_cursor++]=pair_key(i,j);
    }
}
__global__ void adjacency_union_kernel(const int* neighbors,int n,int* parent) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || parent[i]<0) return;
    for (int k=0; k<27; ++k) {
        int j=neighbors[27*int64_t(i)+k];
        if (j<=i || parent[j]<0) continue;
        while (true) {
            int a=root(parent,i), b=root(parent,j);
            if (a==b) break;
            if (a>b) { int t=a; a=b; b=t; }
            if (atomicCAS(parent+b,b,a)==b) break;
        }
    }
}
__global__ void root_flags_kernel(int* parent,int n,int64_t* flags) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (parent[i]>=0) parent[i]=root(parent,i);
    flags[i]=(parent[i]==i);
}
__global__ void labels_kernel(const int* parent,int n,const int64_t* offsets,int* labels,int* roots=nullptr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int r=parent[i];
    labels[i]=r<0 ? -1 : offsets[r];
    if (roots && r==i) roots[offsets[i]]=i;
}

struct Rejection { Key key; int first_version,second_version; };
__device__ Rejection* rejection_partition(Rejection* table,const int* components,const int64_t* offsets,
                                          Key key,int64_t& capacity) {
    int component=components[first_id(key)];
    capacity=offsets[component+1]-offsets[component];
    return table+offsets[component];
}
__global__ void component_keys_kernel(const Key* pairs,int n,const int* components,
                                       int* component_keys,int* proposal_ids,int64_t* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int component=components[first_id(pairs[i])];
    if (component_keys) component_keys[i]=component;
    if (proposal_ids) proposal_ids[i]=i;
    atomicAdd(reinterpret_cast<unsigned long long*>(counts+component),1ULL);
}
__global__ void rejection_counts_kernel(int n,double load,int64_t* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        int64_t capacity=static_cast<int64_t>(ceil(double(counts[i])/load));
        counts[i]=capacity>2 ? capacity : 2;
    }
}
__device__ bool current_rejection(const Rejection& entry,Key key,const int* parent,const int* versions) {
    if (key==EMPTY || key==LOCK) return false;
    int a=first_id(key), b=second_id(key);
    return parent[a]==a && parent[b]==b && versions[a]==entry.first_version && versions[b]==entry.second_version;
}
__device__ bool blocked(Rejection* table,int64_t capacity,Key key,const int* versions) {
    size_t slot=hash(uint64_t(key),capacity);
    for (int64_t probe=0; probe<capacity; ++probe) {
        Key candidate=table[slot].key;
        if (candidate==EMPTY) return false;
        if (candidate==key && table[slot].first_version==versions[first_id(key)] &&
            table[slot].second_version==versions[second_id(key)]) return true;
        slot=(slot+1)%capacity;
    }
    return false;
}
__device__ void reject(Rejection* table,int64_t capacity,Key key,const int* parent,const int* versions,int* error) {
    size_t slot=hash(uint64_t(key),capacity);
    for (int64_t probe=0; probe<capacity; ++probe) {
        Key previous=table[slot].key;
        if (previous!=LOCK && !current_rejection(table[slot],previous,parent,versions)) {
            if (atomicCAS(&table[slot].key,previous,LOCK)==previous) {
                table[slot].first_version=versions[first_id(key)];
                table[slot].second_version=versions[second_id(key)];
                __threadfence();
                atomicExch(&table[slot].key,key);
                return;
            }
        }
        slot=(slot+1)%capacity;
    }
    atomicOr(error,16);
}
__global__ void map_pairs_kernel(const Key* original,int count,const int* parent,Key* mapped) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int a=root(parent,first_id(original[i])), b=root(parent,second_id(original[i]));
    mapped[i]=a==b ? EMPTY : pair_key(min(a,b),max(a,b));
}
__global__ void score_kernel(const Key* pairs,int count,const Fit* fits,const int* versions,Rejection* table,
                              const int* components,const int64_t* cache_offsets,
                              Config c,double* scores,int8_t* rejections) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    Key key=pairs[i];
    rejections[i]=0; scores[i]=INFINITY;
    int64_t capacity;
    Rejection* cache=rejection_partition(table,components,cache_offsets,key,capacity);
    if (blocked(cache,capacity,key,versions)) return;
    scores[i]=compatibility(fits[first_id(key)],fits[second_id(key)],c.cosine_limit,c.distance_limit,c.max_gap);
    rejections[i]=!isfinite(scores[i]);
}
__global__ void record_rejections_kernel(const Key* pairs,int count,const int8_t* rejections,const int* parent,
                                          const int* versions,Rejection* table,const int* components,
                                          const int64_t* cache_offsets,
                                          int64_t* statistics,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count && rejections[i]) {
        int64_t capacity;
        Rejection* cache=rejection_partition(table,components,cache_offsets,pairs[i],capacity);
        reject(cache,capacity,pairs[i],parent,versions,error);
        increment(statistics,REJECTED_GEOMETRY);
    }
}

struct UnionIterator {
    int a,b;
    const int *ids,*next;
    __device__ int take() {
        if (a<0 && b<0) return -1;
        int index;
        if (b<0 || (a>=0 && ids[a]<ids[b])) { index=a; a=next[a]; }
        else if (a<0 || ids[b]<ids[a]) { index=b; b=next[b]; }
        else { index=a; a=next[a]; b=next[b]; }
        return index;
    }
};

// Original query-edge components never interact, so their greedy histories commute.
// Each warp keeps its component's stable subsequence of the global score order;
// raw-support unions and refits are unchanged, not replaced by disjoint merges.
__global__ void greedy_kernel(const Key* pairs,const double* scores,const int* proposal_order,
                               const int64_t* proposal_offsets,int* parent,int* versions,
                               Fit* fits,int* heads,const int* ids,int* next,const double* endpoints,
                               Rejection* rejection_table,const int64_t* cache_offsets,
                               Config c,int64_t* statistics,int* accepted,int* error) {
    int lane=threadIdx.x;
    int component=blockIdx.x;
    Rejection* rejected=rejection_table+cache_offsets[component];
    int64_t capacity=cache_offsets[component+1]-cache_offsets[component];
    __shared__ int first,second,action;
    __shared__ Fit trial;
    __shared__ Vec anchor;
    for (int64_t cursor=proposal_offsets[component]; cursor<proposal_offsets[component+1]; ++cursor) {
        int proposal=proposal_order[cursor];
        if (!isfinite(scores[proposal])) break;
        if (!lane) {
            int a=root(parent,first_id(pairs[proposal])), b=root(parent,second_id(pairs[proposal]));
            first=min(a,b); second=max(a,b); action=0;
            if (first!=second) {
                Key key=pair_key(first,second);
                if (!blocked(rejected,capacity,key,versions)) {
                    if (!isfinite(compatibility(fits[first],fits[second],c.cosine_limit,c.distance_limit,c.max_gap))) {
                        reject(rejected,capacity,key,parent,versions,error); increment(statistics,REJECTED_GEOMETRY);
                    } else { action=1; anchor=fits[first].center; }
                }
            }
        }
        __syncwarp();
        if (!action) continue;
        int head_a=heads[32*int64_t(first)+lane], head_b=heads[32*int64_t(second)+lane];
        UnionIterator it{head_a,head_b,ids,next};
        Vec sum{}; int n=0, entry;
        while ((entry=it.take())>=0) { sum=add(sum,sub(load(endpoints+3*int64_t(ids[entry])),anchor)); ++n; }
        n=warp_sum(n);
        for (int k=0; k<3; ++k) sum[k]=warp_sum(sum[k]);
        if (!lane) { trial.center=add(anchor,mul(sum,1./n)); trial.count=n; }
        __syncwarp();
        double covariance[9]={};
        it={head_a,head_b,ids,next};
        while ((entry=it.take())>=0) {
            Vec d=sub(load(endpoints+3*int64_t(ids[entry])),trial.center);
            for (int r=0; r<3; ++r) for (int col=0; col<3; ++col) covariance[r*3+col]+=d[r]*d[col];
        }
        for (int k=0; k<9; ++k) covariance[k]=warp_sum(covariance[k])/n;
        if (!lane) trial.direction=principal(covariance);
        __syncwarp();
        double energy=0., low=INFINITY, high=-INFINITY;
        it={head_a,head_b,ids,next};
        while ((entry=it.take())>=0) {
            Vec d=sub(load(endpoints+3*int64_t(ids[entry])),trial.center);
            double projected=dot(d,trial.direction);
            low=fmin(low,projected); high=fmax(high,projected);
            Vec residual=sub(d,mul(trial.direction,projected));
            energy+=dot(residual,residual);
        }
        energy=warp_sum(energy); low=warp_min(low); high=warp_max(high);
        if (!lane) {
            trial.low=low; trial.high=high; trial.rms=sqrt(fmax(0.,energy/n));
            if (!finite_fit(trial)) atomicOr(error,128);
            increment(statistics,REFIT_TRIALS);
            action=finite_fit(trial) && trial.rms<=c.rms_limit;
            if (!action) {
                reject(rejected,capacity,pair_key(first,second),parent,versions,error);
                increment(statistics,REJECTED_RMS);
            }
        }
        __syncwarp();
        if (!action) continue;
        it={head_a,head_b,ids,next};
        int head=-1, tail=-1;
        while ((entry=it.take())>=0) {
            if (head<0) head=entry; else next[tail]=entry;
            tail=entry;
        }
        if (tail>=0) next[tail]=-1;
        heads[32*int64_t(first)+lane]=head;
        heads[32*int64_t(second)+lane]=-1;
        __syncwarp();
        if (!lane) {
            fits[first]=trial; parent[second]=first; ++versions[first]; atomicAdd(accepted,1);
            increment(statistics,ACCEPTED_UNIONS);
        }
        __syncwarp();
    }
}

__global__ void member_keys_kernel(const int* labels,int n,Key* output,int64_t* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int label=labels[i];
    output[i]=label<0 ? EMPTY : pair_key(label,i);
    if (label>=0) atomicAdd(reinterpret_cast<unsigned long long*>(counts+label),1ULL);
}
__global__ void decode_keys_kernel(const Key* input,int n,int* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) output[i]=second_id(input[i]);
}
__global__ void initial_vertices_kernel(const Key* members,const int64_t* offsets,const double* endpoints,
                                        const int* coords,int n,double* initial,int* batches) {
    int vertex=blockIdx.x, lane=threadIdx.x;
    int64_t begin=offsets[vertex], end=offsets[vertex+1];
    Vec anchor=load(endpoints+3*int64_t(second_id(members[begin]))), sum{};
    for (int64_t i=begin+lane; i<end; i+=32) sum=add(sum,sub(load(endpoints+3*int64_t(second_id(members[i]))),anchor));
    for (int k=0; k<3; ++k) sum[k]=warp_sum(sum[k]);
    if (!lane) {
        store(initial+3*int64_t(vertex),add(anchor,mul(sum,1./(end-begin))));
        batches[vertex]=coords[4*int64_t(second_id(members[begin]))];
    }
}
__global__ void fragment_counts_kernel(const int* roots,int n,const Fit* fits,int64_t* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) counts[i]=fits[roots[i]].count;
}
__global__ void fragments_kernel(const int* roots,int n,const Fit* fits,const int* heads,const int* ids,
                                  const int* next,const int64_t* offsets,Key* supports,
                                  double* centers,double* directions,double* segments,double* rms) {
    int label=blockIdx.x, lane=threadIdx.x, r=roots[label], head=heads[32*int64_t(r)+lane];
    int count=0;
    for (int p=head; p>=0; p=next[p]) ++count;
    int prefix=count;
    for (int step=1; step<32; step*=2) {
        int other=__shfl_up_sync(0xffffffff,prefix,step);
        if (lane>=step) prefix+=other;
    }
    int64_t cursor=offsets[label]+prefix-count;
    for (int p=head; p>=0; p=next[p]) supports[cursor++]=pair_key(label,ids[p]);
    if (!lane) {
        Fit fit=fits[r];
        store(centers+3*int64_t(label),fit.center); store(directions+3*int64_t(label),fit.direction);
        store(segments+6*int64_t(label),add(fit.center,mul(fit.direction,fit.low)));
        store(segments+6*int64_t(label)+3,add(fit.center,mul(fit.direction,fit.high)));
        rms[label]=fit.rms;
    }
}
__global__ void incidence_counts_kernel(const int* neighbors,const int* edge_labels,const int* vertex_labels,
                                         int n,int64_t* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int count=0;
    if (edge_labels[i]>=0) for (int k=0; k<27; ++k) {
        int j=neighbors[27*int64_t(i)+k];
        count+=j>=0 && vertex_labels[j]>=0;
    }
    counts[i]=count;
}
__global__ void incidence_emit_kernel(const int* neighbors,const int* edge_labels,const int* vertex_labels,
                                       int n,const int64_t* offsets,Key* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || edge_labels[i]<0) return;
    int64_t cursor=offsets[i];
    for (int k=0; k<27; ++k) {
        int j=neighbors[27*int64_t(i)+k];
        if (j>=0 && vertex_labels[j]>=0) output[cursor++]=pair_key(edge_labels[i],vertex_labels[j]);
    }
}
__global__ void key_counts_kernel(const Key* input,int n,int64_t* counts,Key* transpose=nullptr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    atomicAdd(reinterpret_cast<unsigned long long*>(counts+first_id(input[i])),1ULL);
    if (transpose) transpose[i]=pair_key(second_id(input[i]),first_id(input[i]));
}
__global__ void group_pairs_kernel(const int64_t* offsets,const int* incidence,int n,int* pairs,Key* edge_keys) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    pairs[2*int64_t(i)]=pairs[2*int64_t(i)+1]=-1; edge_keys[i]=EMPTY;
    if (offsets[i+1]-offsets[i]==2) {
        int first=incidence[offsets[i]], second=incidence[offsets[i]+1];
        pairs[2*int64_t(i)]=first; pairs[2*int64_t(i)+1]=second;
        edge_keys[i]=pair_key(first,second);
    }
}

__global__ void qem_kernel(const double* initial,const double* centers,const double* directions,
                            const Key* incidence,const int64_t* offsets,int n,Config c,double* vertices,
                            int* rank,int* counts,double* eigenvalues,double* before,double* after,int64_t* statistics) {
    int vertex=blockIdx.x, lane=threadIdx.x;
    Vec seed=load(initial+3*int64_t(vertex)), right{};
    double matrix[9]={}, energy=0.;
    int64_t begin=offsets[vertex], end=offsets[vertex+1];
    for (int64_t i=begin+lane; i<end; i+=32) {
        int line=second_id(incidence[i]);
        Vec d=load(directions+3*int64_t(line));
        d=mul(d,1./norm(d));
        Vec delta=sub(load(centers+3*int64_t(line)),seed);
        Vec residual=sub(delta,mul(d,dot(delta,d)));
        right=add(right,residual); energy+=dot(residual,residual);
        for (int r=0; r<3; ++r) for (int col=0; col<3; ++col) matrix[r*3+col]+=(r==col)-d[r]*d[col];
    }
    for (int k=0; k<9; ++k) matrix[k]=warp_sum(matrix[k]);
    for (int k=0; k<3; ++k) right[k]=warp_sum(right[k]);
    energy=warp_sum(energy);
    if (!lane) {
        double copy[9], values[3], axes[9];
        for (int k=0; k<9; ++k) copy[k]=matrix[k];
        eigen(copy,values,axes);
        Vec displacement{}; int observable=0;
        for (int k=0; k<3; ++k) {
            eigenvalues[3*int64_t(vertex)+k]=values[k];
            if (values[k]>c.qem_rcond*values[2]) {
                Vec axis={{axes[k],axes[3+k],axes[6+k]}};
                displacement=add(displacement,mul(axis,dot(axis,right)/values[k])); ++observable;
            }
        }
        double final_energy=energy-2.*dot(displacement,right);
        for (int r=0; r<3; ++r) for (int col=0; col<3; ++col)
            final_energy+=displacement[r]*matrix[r*3+col]*displacement[col];
        store(vertices+3*int64_t(vertex),add(seed,displacement));
        rank[vertex]=observable; counts[vertex]=end-begin;
        before[vertex]=end>begin ? sqrt(fmax(0.,energy/(end-begin))) : NAN;
        after[vertex]=end>begin ? sqrt(fmax(0.,final_energy/(end-begin))) : NAN;
        if (observable==3) increment(statistics,QEM_FULL);
        else if (observable>0) increment(statistics,QEM_PARTIAL);
        if (end==begin) increment(statistics,QEM_NO_LINES);
    }
}
__global__ void edges_kernel(const Key* input,int n,int64_t* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) { output[2*int64_t(i)]=first_id(input[i]); output[2*int64_t(i)+1]=second_id(input[i]); }
}
__device__ int64_t lower_neighbor(const Key* edges,int64_t begin,int64_t end,int value) {
    while (begin<end) {
        int64_t mid=begin+(end-begin)/2;
        if (second_id(edges[mid])<value) begin=mid+1; else end=mid;
    }
    return begin;
}
template<bool EMIT>
__global__ void triangles_kernel(const Key* edges,int n,const int64_t* offsets,const double* vertices,
                                  const int* batches,int64_t* counts,const int64_t* face_offsets,
                                  int64_t* faces,int64_t* statistics,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int a=first_id(edges[i]), b=second_id(edges[i]);
    int64_t count=0;
    for (int64_t j=lower_neighbor(edges,offsets[a],offsets[a+1],b+1); j<offsets[a+1]; ++j) {
        int third=second_id(edges[j]);
        int64_t found=lower_neighbor(edges,offsets[b],offsets[b+1],third);
        if (found==offsets[b+1] || second_id(edges[found])!=third) continue;
        if (batches[a]!=batches[b] || batches[a]!=batches[third]) { atomicOr(error,32); continue; }
        Vec normal=cross(sub(load(vertices+3*int64_t(b)),load(vertices+3*int64_t(a))),
                         sub(load(vertices+3*int64_t(third)),load(vertices+3*int64_t(a))));
        if (norm(normal)<=1e-6) {
            if (!EMIT) increment(statistics,DEGENERATE_CYCLES);
            continue;
        }
        if (EMIT) {
            int axis=0;
            for (int k=1; k<3; ++k) if (fabs(normal[k])>fabs(normal[axis])) axis=k;
            int64_t out=face_offsets[i]+count;
            faces[3*out]=a; faces[3*out+1]=normal[axis]<0 ? third : b; faces[3*out+2]=normal[axis]<0 ? b : third;
        }
        ++count;
    }
    if (!EMIT) counts[i]=count;
}
__global__ void transform_kernel(double* positions,int64_t n,Config c,int* error) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n) {
        double value=(positions[i]+c.output_origin[i%3])*c.output_scale;
        positions[i]=value;
        if (!isfinite(value)) atomicOr(error,64);
    }
}

py::dict topology_extract(Tensor coordinates,Tensor features,py::dict dictionary) {
    Config c=parse_config(dictionary);
    TORCH_CHECK(coordinates.is_cuda() && coordinates.is_contiguous() && coordinates.scalar_type()==torch::kInt32 &&
                coordinates.dim()==2 && coordinates.size(1)==4,"coords must be contiguous CUDA int32 [Nb,4]");
    TORCH_CHECK(features.is_cuda() && features.is_contiguous() && features.device()==coordinates.device() &&
                features.dim()==2 && features.size(0)==coordinates.size(0) &&
                (features.size(1)==c.block_volume*3 || features.size(1)==c.block_volume*6) &&
                (features.scalar_type()==torch::kFloat32 || features.scalar_type()==torch::kFloat16 ||
                 features.scalar_type()==torch::kBFloat16),
                "feats must be contiguous same-device float32/float16/bfloat16 [Nb,block_size^3*C], C=3 or 6");
    c.channels=features.size(1)/c.block_volume;
    TORCH_CHECK(c.normalization_channels==3 || c.channels==6,"six-value normalization requires six-channel input features");
    int nb=index_count(coordinates.size(0),"block");
    TORCH_CHECK(int64_t(nb)<=std::numeric_limits<int64_t>::max()/c.block_volume,"query handle capacity exceeded");
    c10::cuda::CUDAGuard guard(coordinates.device());
    Workspace w(coordinates,c.max_workspace_bytes);
    auto stream=w.stream;
    auto error=w.alloc({1},torch::kInt32,true), scalar=w.alloc({1},torch::kInt32,true);
    auto statistics=w.alloc({STAT_COUNT},torch::kInt64,true);
    int64_t block_capacity=hash_capacity(nb,c.hash_load_factor);
    auto block_table=w.alloc({block_capacity},torch::kInt64);
    C10_CUDA_CHECK(cudaMemsetAsync(block_table.data_ptr(),255,block_table.nbytes(),stream));
    if (nb) validate_blocks_kernel<<<grid_for(nb),THREADS,0,stream>>>(coordinates.data_ptr<int>(),nb,c,keys(block_table),block_capacity,error.data_ptr<int>());
    int invalid=w.read(error.data_ptr<int>());
    TORCH_CHECK(!(invalid&1),"block coordinate or batch out of bounds");
    TORCH_CHECK(!(invalid&2),"duplicate sparse block coordinates");
    TORCH_CHECK(!invalid,"sparse block hash capacity exceeded");
    auto block_counts=w.alloc({int64_t(nb)+1},torch::kInt64,true), block_offsets=w.alloc({int64_t(nb)+1},torch::kInt64);
    if (nb) AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half,at::ScalarType::BFloat16,features.scalar_type(),"voxel27_active_counts",[&] {
        active_counts_kernel<<<nb,THREADS,0,stream>>>(coordinates.data_ptr<int>(),features.data_ptr<scalar_t>(),nb,c,block_counts.data_ptr<int64_t>(),error.data_ptr<int>());
    });
    TORCH_CHECK(!w.read(error.data_ptr<int>()),"nonfinite in-bounds input vector (including inverse normalization)");
    w.scan(block_counts,block_offsets,nb+1);
    int n=index_count(w.read(block_offsets.data_ptr<int64_t>()+nb),"active voxel");
    auto raw_keys=w.alloc({n},torch::kInt64), sorted_keys=w.alloc({n},torch::kInt64);
    auto raw_handles=w.alloc({n},torch::kInt64), active_ids=w.alloc({n},torch::kInt64);
    if (nb) AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half,at::ScalarType::BFloat16,features.scalar_type(),"voxel27_active_emit",[&] {
        active_emit_kernel<<<nb,THREADS,0,stream>>>(coordinates.data_ptr<int>(),features.data_ptr<scalar_t>(),nb,c,block_offsets.data_ptr<int64_t>(),keys(raw_keys),raw_handles.data_ptr<int64_t>());
    });
    w.sort_pairs(keys(raw_keys),keys(sorted_keys),raw_handles.data_ptr<int64_t>(),active_ids.data_ptr<int64_t>(),n);
    auto coords=w.alloc({n,4},torch::kInt32), endpoints=w.alloc({n,3},torch::kFloat64);
    int64_t active_capacity=hash_capacity(n,c.hash_load_factor);
    auto active_table=w.alloc({active_capacity},torch::kInt64), active_values=w.alloc({active_capacity},torch::kInt32);
    C10_CUDA_CHECK(cudaMemsetAsync(active_table.data_ptr(),255,active_table.nbytes(),stream));
    if (n) AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half,at::ScalarType::BFloat16,features.scalar_type(),"voxel27_endpoints",[&] {
        endpoints_kernel<<<grid_for(n),THREADS,0,stream>>>(coordinates.data_ptr<int>(),features.data_ptr<scalar_t>(),active_ids.data_ptr<int64_t>(),n,c,
            coords.data_ptr<int>(),endpoints.data_ptr<double>(),keys(sorted_keys),keys(active_table),active_values.data_ptr<int>(),active_capacity);
    });
    auto neighbors=w.alloc({n,27},torch::kInt32), neighbor_counts=w.alloc({n},torch::kInt32);
    auto kinds=w.alloc({n},torch::kInt8), line_rms=w.alloc({n},torch::kFloat64), line_span=w.alloc({n},torch::kFloat64);
    auto voxel_distance=w.alloc({n},torch::kFloat64), fit_storage=w.alloc({int64_t(n)*int64_t(sizeof(Fit))},torch::kUInt8);
    Fit* fits=reinterpret_cast<Fit*>(fit_storage.data_ptr());
    auto vertex_parent=w.alloc({n},torch::kInt32), edge_parent=w.alloc({n},torch::kInt32), versions=w.alloc({n},torch::kInt32,true);
    auto node_counts=w.alloc({int64_t(n)+1},torch::kInt64,true), node_offsets=w.alloc({int64_t(n)+1},torch::kInt64);
    auto pair_counts=w.alloc({int64_t(n)+1},torch::kInt64,true), pair_offsets=w.alloc({int64_t(n)+1},torch::kInt64);
    if (n) {
        neighbors_kernel<<<grid_for(n),THREADS,0,stream>>>(coords.data_ptr<int>(),n,c,keys(active_table),active_values.data_ptr<int>(),active_capacity,neighbors.data_ptr<int>(),neighbor_counts.data_ptr<int>());
        classify_kernel<<<grid_for(n),THREADS,0,stream>>>(coords.data_ptr<int>(),endpoints.data_ptr<double>(),neighbors.data_ptr<int>(),neighbor_counts.data_ptr<int>(),n,c,
            kinds.data_ptr<int8_t>(),line_rms.data_ptr<double>(),line_span.data_ptr<double>(),voxel_distance.data_ptr<double>(),fits,
            vertex_parent.data_ptr<int>(),edge_parent.data_ptr<int>(),node_counts.data_ptr<int64_t>(),pair_counts.data_ptr<int64_t>(),statistics.data_ptr<int64_t>(),error.data_ptr<int>());
        initialize_adjacency_kernel<<<grid_for(n),THREADS,0,stream>>>(neighbors.data_ptr<int>(),n,edge_parent.data_ptr<int>(),pair_counts.data_ptr<int64_t>());
    }
    w.scan(node_counts,node_offsets,n+1); w.scan(pair_counts,pair_offsets,n+1);
    TORCH_CHECK(!w.read(error.data_ptr<int>()),"nonfinite topology neighborhood geometry; input magnitude exceeds FP64 fitting range");
    int64_t support_size=w.read(node_offsets.data_ptr<int64_t>()+n);
    TORCH_CHECK(support_size<=c.max_support_entries,"topology max_support_entries exceeded: ",support_size);
    int support_count=index_count(support_size,"support");
    int pair_count=index_count(w.read(pair_offsets.data_ptr<int64_t>()+n),"query adjacency");
    auto heads=w.alloc({n,32},torch::kInt32), support_ids=w.alloc({support_count},torch::kInt32);
    auto support_next=w.alloc({support_count},torch::kInt32), original_pairs=w.alloc({pair_count},torch::kInt64);
    if (n) support_adjacency_kernel<<<grid_for(n),THREADS,0,stream>>>(neighbors.data_ptr<int>(),n,edge_parent.data_ptr<int>(),node_offsets.data_ptr<int64_t>(),pair_offsets.data_ptr<int64_t>(),
        heads.data_ptr<int>(),support_ids.data_ptr<int>(),support_next.data_ptr<int>(),keys(original_pairs));
    auto vertex_labels=w.alloc({n},torch::kInt32), edge_labels=w.alloc({n},torch::kInt32);
    if (n) {
        adjacency_union_kernel<<<grid_for(n),THREADS,0,stream>>>(neighbors.data_ptr<int>(),n,vertex_parent.data_ptr<int>());
        root_flags_kernel<<<grid_for(n),THREADS,0,stream>>>(vertex_parent.data_ptr<int>(),n,node_counts.data_ptr<int64_t>());
    }
    w.scan(node_counts,node_offsets,n+1);
    int nv=index_count(w.read(node_offsets.data_ptr<int64_t>()+n),"vertex");
    if (n) labels_kernel<<<grid_for(n),THREADS,0,stream>>>(vertex_parent.data_ptr<int>(),n,node_offsets.data_ptr<int64_t>(),vertex_labels.data_ptr<int>());

    auto component_parent=w.alloc({n},torch::kInt32), components=w.alloc({n},torch::kInt32);
    if (n) {
        C10_CUDA_CHECK(cudaMemcpyAsync(component_parent.data_ptr(),edge_parent.data_ptr(),edge_parent.nbytes(),cudaMemcpyDeviceToDevice,stream));
        adjacency_union_kernel<<<grid_for(n),THREADS,0,stream>>>(neighbors.data_ptr<int>(),n,component_parent.data_ptr<int>());
        root_flags_kernel<<<grid_for(n),THREADS,0,stream>>>(component_parent.data_ptr<int>(),n,node_counts.data_ptr<int64_t>());
    }
    w.scan(node_counts,node_offsets,n+1);
    int component_count=index_count(w.read(node_offsets.data_ptr<int64_t>()+n),"merge component");
    if (n) labels_kernel<<<grid_for(n),THREADS,0,stream>>>(component_parent.data_ptr<int>(),n,node_offsets.data_ptr<int64_t>(),components.data_ptr<int>());
    auto component_counts=w.alloc({int64_t(component_count)+1},torch::kInt64,true);
    auto proposal_offsets=w.alloc({int64_t(component_count)+1},torch::kInt64);
    auto cache_offsets=w.alloc({int64_t(component_count)+1},torch::kInt64);
    hash_capacity(pair_count,c.hash_load_factor);
    if (pair_count) component_keys_kernel<<<grid_for(pair_count),THREADS,0,stream>>>(
        keys(original_pairs),pair_count,components.data_ptr<int>(),nullptr,nullptr,component_counts.data_ptr<int64_t>());
    if (component_count) rejection_counts_kernel<<<grid_for(component_count),THREADS,0,stream>>>(
        component_count,c.hash_load_factor,component_counts.data_ptr<int64_t>());
    w.scan(component_counts,cache_offsets,component_count+1);
    int64_t rejection_capacity=w.read(cache_offsets.data_ptr<int64_t>()+component_count);
    TORCH_CHECK(rejection_capacity<=std::numeric_limits<int64_t>::max()/int64_t(sizeof(Rejection)),
                "topology rejection-cache index capacity exceeded");
    int rounds=0;
    auto mapped=w.alloc({pair_count},torch::kInt64), sorted_pairs=w.alloc({pair_count},torch::kInt64);
    auto unique_pairs=w.alloc({pair_count},torch::kInt64), ordered_pairs=w.alloc({pair_count},torch::kInt64);
    auto scores=w.alloc({pair_count},torch::kFloat64), ordered_scores=w.alloc({pair_count},torch::kFloat64);
    auto rejections=w.alloc({pair_count},torch::kInt8), accepted=w.alloc({1},torch::kInt32,true);
    auto component_keys=w.alloc({pair_count},torch::kInt32), sorted_components=w.alloc({pair_count},torch::kInt32);
    auto proposal_ids=w.alloc({pair_count},torch::kInt32), proposal_order=w.alloc({pair_count},torch::kInt32);
    int component_bits=1;
    while ((int64_t(1)<<component_bits)<component_count) ++component_bits;
    auto rejection_storage=w.alloc({rejection_capacity*int64_t(sizeof(Rejection))},torch::kUInt8);
    auto rejection_table=reinterpret_cast<Rejection*>(rejection_storage.data_ptr());
    if (rejection_capacity) C10_CUDA_CHECK(cudaMemsetAsync(rejection_storage.data_ptr(),255,rejection_storage.nbytes(),stream));
    while (pair_count) {
        map_pairs_kernel<<<grid_for(pair_count),THREADS,0,stream>>>(keys(original_pairs),pair_count,edge_parent.data_ptr<int>(),keys(mapped));
        w.sort_keys(mapped,sorted_pairs,pair_count);
        int count=w.unique(sorted_pairs,unique_pairs,pair_count,scalar);
        if (!count) break;
        score_kernel<<<grid_for(count),THREADS,0,stream>>>(keys(unique_pairs),count,fits,versions.data_ptr<int>(),rejection_table,components.data_ptr<int>(),cache_offsets.data_ptr<int64_t>(),c,scores.data_ptr<double>(),rejections.data_ptr<int8_t>());
        record_rejections_kernel<<<grid_for(count),THREADS,0,stream>>>(keys(unique_pairs),count,rejections.data_ptr<int8_t>(),edge_parent.data_ptr<int>(),versions.data_ptr<int>(),rejection_table,components.data_ptr<int>(),cache_offsets.data_ptr<int64_t>(),statistics.data_ptr<int64_t>(),error.data_ptr<int>());
        w.sort_pairs(scores.data_ptr<double>(),ordered_scores.data_ptr<double>(),keys(unique_pairs),keys(ordered_pairs),count);
        C10_CUDA_CHECK(cudaMemsetAsync(component_counts.data_ptr(),0,component_counts.nbytes(),stream));
        component_keys_kernel<<<grid_for(count),THREADS,0,stream>>>(keys(ordered_pairs),count,components.data_ptr<int>(),
            component_keys.data_ptr<int>(),proposal_ids.data_ptr<int>(),component_counts.data_ptr<int64_t>());
        w.scan(component_counts,proposal_offsets,component_count+1);
        w.sort_pairs(component_keys.data_ptr<int>(),sorted_components.data_ptr<int>(),proposal_ids.data_ptr<int>(),
            proposal_order.data_ptr<int>(),count,component_bits);
        C10_CUDA_CHECK(cudaMemsetAsync(accepted.data_ptr(),0,sizeof(int),stream));
        greedy_kernel<<<component_count,32,0,stream>>>(keys(ordered_pairs),ordered_scores.data_ptr<double>(),proposal_order.data_ptr<int>(),proposal_offsets.data_ptr<int64_t>(),edge_parent.data_ptr<int>(),versions.data_ptr<int>(),fits,heads.data_ptr<int>(),
            support_ids.data_ptr<int>(),support_next.data_ptr<int>(),endpoints.data_ptr<double>(),rejection_table,cache_offsets.data_ptr<int64_t>(),c,statistics.data_ptr<int64_t>(),accepted.data_ptr<int>(),error.data_ptr<int>());
        int unions=w.read(accepted.data_ptr<int>());
        int merge_error=w.read(error.data_ptr<int>());
        TORCH_CHECK(!(merge_error&128),"nonfinite topology union geometry; input magnitude exceeds FP64 fitting range");
        TORCH_CHECK(!merge_error,"topology rejection-cache capacity exceeded");
        if (!unions) break;
        TORCH_CHECK(++rounds<=c.max_rounds,"topology max_rounds exceeded; edge merging did not converge");
    }
    if (n) root_flags_kernel<<<grid_for(n),THREADS,0,stream>>>(edge_parent.data_ptr<int>(),n,node_counts.data_ptr<int64_t>());
    w.scan(node_counts,node_offsets,n+1);
    int nf=index_count(w.read(node_offsets.data_ptr<int64_t>()+n),"edge fragment");
    auto edge_roots=w.alloc({nf},torch::kInt32);
    if (n) labels_kernel<<<grid_for(n),THREADS,0,stream>>>(edge_parent.data_ptr<int>(),n,node_offsets.data_ptr<int64_t>(),edge_labels.data_ptr<int>(),edge_roots.data_ptr<int>());
    auto member_keys=w.alloc({n},torch::kInt64), sorted_members=w.alloc({n},torch::kInt64);
    auto vertex_counts=w.alloc({int64_t(nv)+1},torch::kInt64,true), vertex_offsets=w.alloc({int64_t(nv)+1},torch::kInt64);
    if (n) member_keys_kernel<<<grid_for(n),THREADS,0,stream>>>(vertex_labels.data_ptr<int>(),n,keys(member_keys),vertex_counts.data_ptr<int64_t>());
    w.sort_keys(member_keys,sorted_members,n); w.scan(vertex_counts,vertex_offsets,nv+1);
    auto initial=w.alloc({nv,3},torch::kFloat64), vertices=w.alloc({nv,3},torch::kFloat64), vertex_batches=w.alloc({nv},torch::kInt32);
    if (nv) initial_vertices_kernel<<<nv,32,0,stream>>>(keys(sorted_members),vertex_offsets.data_ptr<int64_t>(),endpoints.data_ptr<double>(),coords.data_ptr<int>(),nv,initial.data_ptr<double>(),vertex_batches.data_ptr<int>());
    auto fragment_counts=w.alloc({int64_t(nf)+1},torch::kInt64,true), member_offsets=w.alloc({int64_t(nf)+1},torch::kInt64);
    if (n) member_keys_kernel<<<grid_for(n),THREADS,0,stream>>>(edge_labels.data_ptr<int>(),n,keys(member_keys),fragment_counts.data_ptr<int64_t>());
    w.sort_keys(member_keys,sorted_members,n); w.scan(fragment_counts,member_offsets,nf+1);
    int member_count=index_count(w.read(member_offsets.data_ptr<int64_t>()+nf),"edge member");
    auto members=w.alloc({member_count},torch::kInt32);
    if (member_count) decode_keys_kernel<<<grid_for(member_count),THREADS,0,stream>>>(keys(sorted_members),member_count,members.data_ptr<int>());
    if (nf) fragment_counts_kernel<<<grid_for(nf),THREADS,0,stream>>>(edge_roots.data_ptr<int>(),nf,fits,fragment_counts.data_ptr<int64_t>());
    auto support_offsets=w.alloc({int64_t(nf)+1},torch::kInt64);
    w.scan(fragment_counts,support_offsets,nf+1);
    int final_supports=index_count(w.read(support_offsets.data_ptr<int64_t>()+nf),"final support");
    TORCH_CHECK(final_supports<=c.max_support_entries,"topology max_support_entries exceeded");
    auto supports=w.alloc({final_supports},torch::kInt32);
    auto support_keys=w.alloc({final_supports},torch::kInt64), sorted_support_keys=w.alloc({final_supports},torch::kInt64);
    auto centers=w.alloc({nf,3},torch::kFloat64), directions=w.alloc({nf,3},torch::kFloat64);
    auto segments=w.alloc({nf,2,3},torch::kFloat64), edge_rms=w.alloc({nf},torch::kFloat64);
    if (nf) fragments_kernel<<<nf,32,0,stream>>>(edge_roots.data_ptr<int>(),nf,fits,heads.data_ptr<int>(),support_ids.data_ptr<int>(),support_next.data_ptr<int>(),
        support_offsets.data_ptr<int64_t>(),keys(support_keys),centers.data_ptr<double>(),directions.data_ptr<double>(),segments.data_ptr<double>(),edge_rms.data_ptr<double>());
    w.sort_keys(support_keys,sorted_support_keys,final_supports);
    if (final_supports) decode_keys_kernel<<<grid_for(final_supports),THREADS,0,stream>>>(keys(sorted_support_keys),final_supports,supports.data_ptr<int>());

    if (n) incidence_counts_kernel<<<grid_for(n),THREADS,0,stream>>>(neighbors.data_ptr<int>(),edge_labels.data_ptr<int>(),vertex_labels.data_ptr<int>(),n,node_counts.data_ptr<int64_t>());
    w.scan(node_counts,node_offsets,n+1);
    int raw_incidence=index_count(w.read(node_offsets.data_ptr<int64_t>()+n),"fragment incidence");
    auto incidence_keys=w.alloc({raw_incidence},torch::kInt64), sorted_incidence=w.alloc({raw_incidence},torch::kInt64);
    auto unique_incidence=w.alloc({raw_incidence},torch::kInt64);
    if (n) incidence_emit_kernel<<<grid_for(n),THREADS,0,stream>>>(neighbors.data_ptr<int>(),edge_labels.data_ptr<int>(),vertex_labels.data_ptr<int>(),n,node_offsets.data_ptr<int64_t>(),keys(incidence_keys));
    w.sort_keys(incidence_keys,sorted_incidence,raw_incidence);
    int ni=w.unique(sorted_incidence,unique_incidence,raw_incidence,scalar);
    auto incidence_ids=w.alloc({ni},torch::kInt32), incidence_offsets=w.alloc({int64_t(nf)+1},torch::kInt64);
    C10_CUDA_CHECK(cudaMemsetAsync(fragment_counts.data_ptr(),0,fragment_counts.nbytes(),stream));
    if (ni) {
        key_counts_kernel<<<grid_for(ni),THREADS,0,stream>>>(keys(unique_incidence),ni,fragment_counts.data_ptr<int64_t>(),keys(incidence_keys));
        decode_keys_kernel<<<grid_for(ni),THREADS,0,stream>>>(keys(unique_incidence),ni,incidence_ids.data_ptr<int>());
    }
    w.scan(fragment_counts,incidence_offsets,nf+1);
    w.sort_keys(incidence_keys,sorted_incidence,ni);
    C10_CUDA_CHECK(cudaMemsetAsync(vertex_counts.data_ptr(),0,vertex_counts.nbytes(),stream));
    if (ni) key_counts_kernel<<<grid_for(ni),THREADS,0,stream>>>(keys(sorted_incidence),ni,vertex_counts.data_ptr<int64_t>());
    w.scan(vertex_counts,vertex_offsets,nv+1);
    auto qem_rank=w.alloc({nv},torch::kInt32), qem_count=w.alloc({nv},torch::kInt32), qem_eigen=w.alloc({nv,3},torch::kFloat64);
    auto qem_before=w.alloc({nv},torch::kFloat64), qem_after=w.alloc({nv},torch::kFloat64);
    if (nv) qem_kernel<<<nv,32,0,stream>>>(initial.data_ptr<double>(),centers.data_ptr<double>(),directions.data_ptr<double>(),keys(sorted_incidence),vertex_offsets.data_ptr<int64_t>(),nv,c,
        vertices.data_ptr<double>(),qem_rank.data_ptr<int>(),qem_count.data_ptr<int>(),qem_eigen.data_ptr<double>(),qem_before.data_ptr<double>(),qem_after.data_ptr<double>(),statistics.data_ptr<int64_t>());
    auto group_pairs=w.alloc({nf,2},torch::kInt32), graph_keys=w.alloc({nf},torch::kInt64), graph_sorted=w.alloc({nf},torch::kInt64), graph_unique=w.alloc({nf},torch::kInt64);
    if (nf) group_pairs_kernel<<<grid_for(nf),THREADS,0,stream>>>(incidence_offsets.data_ptr<int64_t>(),incidence_ids.data_ptr<int>(),nf,group_pairs.data_ptr<int>(),keys(graph_keys));
    w.sort_keys(graph_keys,graph_sorted,nf);
    int ne=w.unique(graph_sorted,graph_unique,nf,scalar);
    auto edges=w.alloc({ne,2},torch::kInt64);
    C10_CUDA_CHECK(cudaMemsetAsync(vertex_counts.data_ptr(),0,vertex_counts.nbytes(),stream));
    if (ne) {
        key_counts_kernel<<<grid_for(ne),THREADS,0,stream>>>(keys(graph_unique),ne,vertex_counts.data_ptr<int64_t>());
        edges_kernel<<<grid_for(ne),THREADS,0,stream>>>(keys(graph_unique),ne,edges.data_ptr<int64_t>());
    }
    w.scan(vertex_counts,vertex_offsets,nv+1);
    auto triangle_counts=w.alloc({int64_t(ne)+1},torch::kInt64,true), triangle_offsets=w.alloc({int64_t(ne)+1},torch::kInt64);
    if (ne) triangles_kernel<false><<<grid_for(ne),THREADS,0,stream>>>(keys(graph_unique),ne,vertex_offsets.data_ptr<int64_t>(),vertices.data_ptr<double>(),vertex_batches.data_ptr<int>(),
        triangle_counts.data_ptr<int64_t>(),nullptr,nullptr,statistics.data_ptr<int64_t>(),error.data_ptr<int>());
    w.scan(triangle_counts,triangle_offsets,ne+1);
    int64_t nt=w.read(triangle_offsets.data_ptr<int64_t>()+ne);
    auto faces=w.alloc({nt,3},torch::kInt64);
    if (ne) triangles_kernel<true><<<grid_for(ne),THREADS,0,stream>>>(keys(graph_unique),ne,vertex_offsets.data_ptr<int64_t>(),vertices.data_ptr<double>(),vertex_batches.data_ptr<int>(),
        nullptr,triangle_offsets.data_ptr<int64_t>(),faces.data_ptr<int64_t>(),statistics.data_ptr<int64_t>(),error.data_ptr<int>());
    for (Tensor* positions:{&endpoints,&initial,&vertices,&centers,&segments}) if (positions->numel())
        transform_kernel<<<grid_for(positions->numel()),THREADS,0,stream>>>(positions->data_ptr<double>(),positions->numel(),c,error.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(!w.read(error.data_ptr<int>()),"topology produced cross-batch geometry or a nonfinite output transform");
    int64_t host_stats[STAT_COUNT];
    C10_CUDA_CHECK(cudaMemcpyAsync(host_stats,statistics.data_ptr(),sizeof(host_stats),cudaMemcpyDeviceToHost,stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    py::dict stats;
    const char* names[STAT_COUNT]={"insufficient_neighbors","vertex_candidate_voxels","edge_candidate_voxels",
        "rejected_voxel_line_distance","direction_degenerate_edge_voxels","refit_trials","accepted_unions",
        "rejected_geometry","rejected_merged_rms","vertex_qem_full_rank","vertex_qem_rank_deficient","vertex_qem_without_lines","degenerate_cycles"};
    for (int i=0; i<STAT_COUNT; ++i) stats[names[i]]=host_stats[i];
    stats["active_voxels"]=n; stats["vertex_components"]=nv; stats["edge_fragments"]=nf;
    stats["merge_components"]=component_count;
    stats["merge_rounds"]=rounds; stats["converged"]=true; stats["graph_edges"]=ne; stats["triangle_cycles"]=nt;
    stats["workspace_bytes"]=w.used; stats["support_entries"]=support_count;
    py::dict output;
    output["active_ids"]=active_ids; output["coordinates"]=coords; output["endpoints"]=endpoints;
    output["neighbors"]=neighbors; output["neighbor_counts"]=neighbor_counts; output["kinds"]=kinds;
    output["line_rms"]=line_rms; output["line_span"]=line_span; output["voxel_line_distance"]=voxel_distance;
    output["vertex_labels"]=vertex_labels; output["edge_labels"]=edge_labels;
    output["vertices"]=vertices; output["initial_vertices"]=initial; output["vertex_batch_ids"]=vertex_batches;
    output["vertex_qem_rank"]=qem_rank; output["vertex_qem_line_count"]=qem_count; output["vertex_qem_eigenvalues"]=qem_eigen;
    output["vertex_qem_rms_before"]=qem_before; output["vertex_qem_rms_after"]=qem_after;
    output["edge_centers"]=centers; output["edge_directions"]=directions; output["edge_segments"]=segments; output["edge_rms"]=edge_rms;
    output["edge_members_offsets"]=member_offsets; output["edge_members_ids"]=members;
    output["edge_support_offsets"]=support_offsets; output["edge_support_ids"]=supports;
    output["incident_vertices_offsets"]=incidence_offsets; output["incident_vertices_ids"]=incidence_ids;
    output["group_vertex_pairs"]=group_pairs; output["edges"]=edges; output["faces"]=faces; output["stats"]=stats;
    return output;
}
}

namespace cumesh {
void bind_topology(pybind11::module_& module) {
    module.def("topology_extract",&topology_extract,pybind11::arg("coords"),pybind11::arg("feats"),pybind11::arg("config_dict"));
}
}

#ifdef CUMESH_TOPOLOGY_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME,module) { cumesh::bind_topology(module); }
#endif
