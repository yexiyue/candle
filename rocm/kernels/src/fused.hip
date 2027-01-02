#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include "../../../candle-kernels/src/tts.cuh"

#define KERNEL(name) extern "C" __global__ void name
#define EACH for(size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(blockDim.x)*gridDim.x)
#define INSTANTIATE(T, tag) \
KERNEL(silu_mul_##tag)(size_t n,const T* gate,const T* up,T* out) { \
    EACH { const float v=float(gate[i]); const T act=T(v/(1.f+expf(-v))); \
        out[i]=T(float(act)*float(up[i])); } } \
KERNEL(swiglu_##tag)(size_t n, const T* x, T* out, size_t width) { \
    EACH swiglu(i,x,out,width); } \
KERNEL(snake_##tag)(size_t n,const T* x,const float* p,T* out,size_t time,size_t channels) { \
    EACH snake(i,x,p,out,time,channels); } \
KERNEL(rotate_split_##tag)(size_t n,const T* x,const float* p,T* out,size_t width,size_t tokens) { \
    EACH rotate_split(i,x,p,out,width,tokens); } \
KERNEL(depthwise_##tag)(size_t n,const T* x,const T* w,T* out,size_t width,size_t time,size_t channels,size_t taps,size_t stride,size_t dilation) { \
    EACH depthwise(i,x,w,out,width,time,channels,taps,stride,dilation); } \
KERNEL(sum_rows_##tag)(size_t n,const T* x,T* out,size_t rows) { \
    EACH {float sum=0.f; for(size_t r=0;r<rows;++r)sum+=float(x[r*n+i]);out[i]=T(sum);} } \
KERNEL(round_even_##tag)(size_t n,const T* x,T* out) { \
    EACH out[i]=T(nearbyintf(float(x[i]))); }
INSTANTIATE(float, f32)
INSTANTIATE(__half, f16)
INSTANTIATE(hip_bfloat16, bf16)

KERNEL(masked_scale)(size_t n,const float* x,const float* mask,float* y,size_t width,float pos,float neg){
    EACH {const float a=x[i]; y[i]=mask[i%width]>0.f?a*(a>0.f?pos:neg):a;}
}

// Same ordering and boundary sentinel as the portable sample50 shader.
KERNEL(sample50)(const float* logits,unsigned* token,float scale,float top_p,float draw){
__shared__ uint ids[4096];
__shared__ float scores[3072];
__shared__ float weights[128];
#define value(i) ((i)>=3072u ? -3.402823e38f : scores[i])

    uint lane=threadIdx.x;
    for(uint i=lane;i<4096u;i+=256u){
        ids[i]=i;
        if(i<3072u)scores[i]=logits[i]*scale;
    }
    __syncthreads();
    // Each comparator owns both positions. Sorting indices keeps the original
    // vocabulary order available for the final cumulative distribution.
    for(uint size=2u;size<=4096u;size*=2u){
        for(uint stride=size/2u;stride>0u;stride/=2u){
            for(uint i=lane;i<2048u;i+=256u){
                uint a=2u*i-(i%stride);
                uint b=a+stride;
                uint x=ids[a],y=ids[b];
                float u=value(x),v=value(y);
                if(((u<v)||(u==v && x>y)) == ((a&size)==0u)){
                    ids[a]=y;ids[b]=x;
                }
            }
            __syncthreads();
        }
    }
    if(lane==0u){
        token[0]=3072u;
        float peak=value(ids[0]);
        if(!(peak<3.4e38) || !(value(ids[49])>-3.402823e38))return;
        // Top-k retains all ties at the threshold. Only the nucleus boundary
        // needs the CPU policy if it actually splits a group of equal scores.
        uint kept=50u;
        while(kept<128u && value(ids[kept])==value(ids[49]))kept++;
        if(value(ids[kept])==value(ids[49]))return;
        float total=0.;
        for(uint i=0u;i<kept;i++){
            float w=expf(value(ids[i])-peak);
            weights[i]=w;total+=w;
        }
        uint count=kept;
        float prefix=0.;
        for(uint i=0u;i<kept;i++){
            prefix+=weights[i]/total;
            if(fabsf(prefix-top_p)<0.00001)return;
            if(prefix>top_p){
                if(value(ids[i])==value(ids[i+1u]))return;
                count=i+1u;break;
            }
        }
        for(uint i=1u;i<count;i++){
            uint id=ids[i];
            float w=weights[i];
            uint j=i;
            while(j>0u){
                if(ids[j-1u]<id)break;
                ids[j]=ids[j-1u];weights[j]=weights[j-1u];j--;
            }
            ids[j]=id;weights[j]=w;
        }
        total=0.;
        for(uint i=0u;i<count;i++)total+=weights[i];
        prefix=0.;
        if(draw==0.)return;
        for(uint i=0u;i<count;i++){
            prefix+=weights[i]/total;
            if(fabsf(prefix-draw)<0.00001)return;
            if(prefix>=draw){token[0]=ids[i];return;}
        }
    }
}

#undef value

// Row strides in elements. Head and batch prefixes may be views of a larger cache.
struct AttentionLayout {
    size_t batch, head, token;
    __device__ size_t at(size_t batch_idx, size_t group) const {
        return batch_idx * batch + group * head;
    }
};
// One workgroup per query. No warp width assumptions. Each lane computes one
// logit before the group normalizes the row and accumulates one output channel.
template<class T>
__device__ void attention(const T* q,const T* k,const T* v,const float* mask,T* dst,
                          size_t heads,size_t groups,size_t queries,size_t keys,
                          size_t d,size_t dv,size_t causal,float scale, AttentionLayout qs, AttentionLayout ks, AttentionLayout vs) {
    __shared__ float scores[256], tmp[256];
    const size_t row=blockIdx.x, lane=threadIdx.x;
    const size_t batch = row / queries / heads;
    const size_t head = row / queries % heads;
    const size_t group = head / (heads/groups);
    q += qs.at(batch, head) + (row % queries)*qs.token;
    k += ks.at(batch, group);
    v += vs.at(batch, group);
    float s=-INFINITY;
    if(lane<keys && (!causal || lane<=keys-queries+row%queries)){
        s=0.f;
        for(size_t j=0;j<d;j++)s+=float(q[j])*float(k[lane*ks.token+j]);
        s=s*scale+(mask?mask[row*keys+lane]:0.f);
    }
    // A logical 32-lane group keeps the original score and value accumulation
    // order. Wider output rows assign multiple independent channels to a lane.
    if(blockDim.x == 32) {
        float peak=s;
        for(int step=16;step;step/=2) peak=fmaxf(peak,__shfl_down(peak,step,32));
        peak=__shfl(peak,0,32);
        const float weight=peak==-INFINITY?0.f:expf(s-peak);
        float total=weight;
        for(int step=16;step;step/=2) total+=__shfl_down(total,step,32);
        total=__shfl(total,0,32);
        scores[lane]=weight;
        __syncthreads();
        for(size_t c=lane;c<dv;c+=32) {
            float acc=0.f;
            for(size_t j=0;j<keys;j++) acc+=scores[j]*float(v[j*vs.token+c]);
            dst[row*dv+c]=T(total==0.f?0.f:acc/total);
        }
        return;
    }
    tmp[lane]=s;
    __syncthreads();
    for(unsigned step=128;step;step/=2){
        if(lane<step) tmp[lane]=fmaxf(tmp[lane],tmp[lane+step]);
        __syncthreads();
    }
    const float peak=tmp[0];
    __syncthreads();
    scores[lane]=tmp[lane]=peak==-INFINITY?0.f:expf(s-peak);
    __syncthreads();
    for(unsigned step=128;step;step/=2){
        if(lane<step)tmp[lane]+=tmp[lane+step];
        __syncthreads();
    }
    if(lane<dv){
        float acc=0.f;
        for(size_t j=0;j<keys;j++)acc+=scores[j]*float(v[j*vs.token+lane]);
        dst[row*dv+lane]=T(tmp[0]==0.f?0.f:acc/tmp[0]);
    }
}
#define SDPA(T,tag) \
KERNEL(sdpa_##tag)(const T* q,const T* k,const T* v,const float* mask,T* dst, \
    size_t h,size_t g,size_t nq,size_t nk,size_t d,size_t dv,size_t causal,float scale, AttentionLayout qs, AttentionLayout ks, AttentionLayout vs) { \
    attention(q,k,v,mask,dst,h,g,nq,nk,d,dv,causal,scale,qs,ks,vs); }
SDPA(float,f32)
SDPA(__half,f16)
SDPA(hip_bfloat16,bf16)

// Small pointer tables travel as kernel parameters. No per-frame H2D buffer.
template<typename T> struct Inputs { const T* data[32]; };
#define INPUT_SUM(T, tag) \
KERNEL(input_sum_##tag)(size_t n, Inputs<T> inputs, T* out, size_t count) { \
    EACH {float sum=0.f; for(size_t j=0;j<count;j++)sum+=float(inputs.data[j][i]);out[i]=T(sum);} }
INPUT_SUM(float,f32)
INPUT_SUM(__half,f16)
INPUT_SUM(hip_bfloat16,bf16)

template<typename T>
__device__ void residual_norm(const T* x,const T* y,const T* w,T* out,T* norm,size_t width,float eps){
    __shared__ float totals[256];
    const size_t base=blockIdx.x*width;
    const unsigned lane=threadIdx.x;
    float s=0.f;
    for(size_t i=lane;i<width;i+=256){
        const T a=T(float(x[base+i])+float(y[base+i]));
        out[base+i]=a;
        s+=float(a)*float(a);
    }
    totals[lane]=s;
    __syncthreads();
    for(unsigned step=128;step;step/=2){
        if(lane<step)totals[lane]+=totals[lane+step];
        __syncthreads();
    }
    const float inv=1.f/sqrtf(totals[0]/float(width)+eps);
    for(size_t i=lane;i<width;i+=256)norm[base+i]=T(float(out[base+i])*inv*float(w[i]));
}
#define RESIDUAL(T,tag) \
KERNEL(residual_norm_##tag)(const T* x,const T* y,const T* w,T* out,T* norm,size_t width,float eps){ \
    residual_norm(x,y,w,out,norm,width,eps); }
RESIDUAL(float,f32)
RESIDUAL(__half,f16)
RESIDUAL(hip_bfloat16,bf16)
