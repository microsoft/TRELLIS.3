#pragma once

namespace voxel27 {

struct Vec {
    double v[3];
    __device__ double& operator[](int i) { return v[i]; }
    __device__ double operator[](int i) const { return v[i]; }
};

__device__ inline Vec load(const double* p) { return {{p[0], p[1], p[2]}}; }
__device__ inline void store(double* p, Vec a) { for (int i=0; i<3; ++i) p[i]=a[i]; }
__device__ inline Vec add(Vec a, Vec b) { return {{a[0]+b[0], a[1]+b[1], a[2]+b[2]}}; }
__device__ inline Vec sub(Vec a, Vec b) { return {{a[0]-b[0], a[1]-b[1], a[2]-b[2]}}; }
__device__ inline Vec mul(Vec a, double b) { return {{a[0]*b, a[1]*b, a[2]*b}}; }
__device__ inline double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
__device__ inline Vec cross(Vec a, Vec b) {
    return {{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}};
}
__device__ inline double norm(Vec a) { return sqrt(dot(a,a)); }

// Columns of vectors are the eigenvectors, ordered by ascending eigenvalue.
__device__ inline void eigen(double matrix[9], double values[3], double vectors[9]) {
    for (int i=0; i<9; ++i) vectors[i]=(i%4==0);
    for (int iteration=0; iteration<32; ++iteration) {
        int p=0, q=1;
        if (fabs(matrix[2])>fabs(matrix[1])) q=2;
        if (fabs(matrix[5])>fabs(matrix[p*3+q])) { p=1; q=2; }
        double off=matrix[p*3+q];
        double magnitude=fmax(fabs(matrix[0]),fmax(fabs(matrix[4]),fabs(matrix[8])));
        if (fabs(off)<=1e-16*fmax(magnitude,1e-300)) break;
        double tau=(matrix[q*3+q]-matrix[p*3+p])/(2*off);
        double t=copysign(1.,tau)/(fabs(tau)+hypot(1.,tau));
        double c=rsqrt(1.+t*t), s=t*c;
        double pp=matrix[p*3+p], qq=matrix[q*3+q];
        matrix[p*3+p]=pp-t*off;
        matrix[q*3+q]=qq+t*off;
        matrix[p*3+q]=matrix[q*3+p]=0.;
        for (int k=0; k<3; ++k) if (k!=p && k!=q) {
            double kp=matrix[k*3+p], kq=matrix[k*3+q];
            matrix[k*3+p]=matrix[p*3+k]=c*kp-s*kq;
            matrix[k*3+q]=matrix[q*3+k]=s*kp+c*kq;
        }
        for (int k=0; k<3; ++k) {
            double kp=vectors[k*3+p], kq=vectors[k*3+q];
            vectors[k*3+p]=c*kp-s*kq;
            vectors[k*3+q]=s*kp+c*kq;
        }
    }
    for (int i=0; i<3; ++i) values[i]=matrix[i*3+i];
    for (int i=0; i<2; ++i) for (int j=i+1; j<3; ++j) if (values[j]<values[i]) {
        double t=values[i]; values[i]=values[j]; values[j]=t;
        for (int k=0; k<3; ++k) {
            t=vectors[k*3+i]; vectors[k*3+i]=vectors[k*3+j]; vectors[k*3+j]=t;
        }
    }
}

__device__ inline Vec principal(double covariance[9], double* ratio=nullptr, double* variance=nullptr) {
    double values[3], vectors[9];
    eigen(covariance,values,vectors);
    if (ratio) *ratio=fmax(values[1],0.)/fmax(values[2],1e-30);
    if (variance) *variance=values[2];
    Vec direction={{vectors[2],vectors[5],vectors[8]}};
    direction=mul(direction,1./norm(direction));
    int axis=0;
    for (int k=1; k<3; ++k) if (fabs(direction[k])>fabs(direction[axis])) axis=k;
    return direction[axis]<0 ? mul(direction,-1.) : direction;
}

struct Fit {
    Vec center, direction;
    double low, high, rms, ratio, variance;
    int count;
};

__device__ inline bool finite_fit(const Fit& fit) {
    for (int k=0; k<3; ++k) if (!isfinite(fit.center[k]) || !isfinite(fit.direction[k])) return false;
    return isfinite(fit.low) && isfinite(fit.high) && isfinite(fit.rms);
}

__device__ inline Fit fit_neighborhood(const double* endpoints, const int* ids, int count) {
    Fit fit{};
    fit.count=count;
    Vec anchor=load(endpoints+int64_t(ids[0])*3), sum{};
    for (int i=0; i<count; ++i) sum=add(sum,sub(load(endpoints+int64_t(ids[i])*3),anchor));
    fit.center=add(anchor,mul(sum,1./count));
    double covariance[9]={};
    for (int i=0; i<count; ++i) {
        Vec d=sub(load(endpoints+int64_t(ids[i])*3),fit.center);
        for (int r=0; r<3; ++r) for (int c=0; c<3; ++c) covariance[r*3+c]+=d[r]*d[c]/count;
    }
    fit.direction=principal(covariance,&fit.ratio,&fit.variance);
    fit.low=INFINITY; fit.high=-INFINITY;
    double energy=0.;
    for (int i=0; i<count; ++i) {
        Vec d=sub(load(endpoints+int64_t(ids[i])*3),fit.center);
        double t=dot(d,fit.direction);
        fit.low=fmin(fit.low,t); fit.high=fmax(fit.high,t);
        Vec residual=sub(d,mul(fit.direction,t));
        energy+=dot(residual,residual);
    }
    fit.rms=sqrt(fmax(energy/count,0.));
    return fit;
}

__device__ inline double compatibility(const Fit& a, const Fit& b, double cosine_limit,
                                        double distance_limit, double max_gap) {
    double cosine=fabs(dot(a.direction,b.direction));
    if (cosine<cosine_limit) return INFINITY;
    Vec a0=add(a.center,mul(a.direction,a.low)), a1=add(a.center,mul(a.direction,a.high));
    Vec b0=add(b.center,mul(b.direction,b.low)), b1=add(b.center,mul(b.direction,b.high));
    double lateral=fmax(fmax(norm(cross(sub(a0,b.center),b.direction)),norm(cross(sub(a1,b.center),b.direction))),
                        fmax(norm(cross(sub(b0,a.center),a.direction)),norm(cross(sub(b1,a.center),a.direction))));
    if (lateral>distance_limit) return INFINITY;
    double lo=dot(sub(b0,a.center),a.direction), hi=dot(sub(b1,a.center),a.direction);
    double gap=fmax(0.,fmax(a.low-fmax(lo,hi),fmin(lo,hi)-a.high));
    if (gap>max_gap) return INFINITY;
    return 1.-cosine+lateral/distance_limit+gap/max_gap;
}

__device__ inline double warp_sum(double value) {
    for (int step=16; step; step/=2) value+=__shfl_down_sync(0xffffffff,value,step);
    return __shfl_sync(0xffffffff,value,0);
}
__device__ inline int warp_sum(int value) {
    for (int step=16; step; step/=2) value+=__shfl_down_sync(0xffffffff,value,step);
    return __shfl_sync(0xffffffff,value,0);
}
__device__ inline double warp_min(double value) {
    for (int step=16; step; step/=2) value=fmin(value,__shfl_down_sync(0xffffffff,value,step));
    return __shfl_sync(0xffffffff,value,0);
}
__device__ inline double warp_max(double value) {
    for (int step=16; step; step/=2) value=fmax(value,__shfl_down_sync(0xffffffff,value,step));
    return __shfl_sync(0xffffffff,value,0);
}

}
