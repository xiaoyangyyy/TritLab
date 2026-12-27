/*
 * TritLab   CPU-only, one-stream decoder for the three-block character GPT.
 * Host supplies validated buffers. Model preparation is outside the measured loop.
 * Compile for AVX2 + FMA + F16C. No fast-math. Hidden inputs are 96 floats except
 * in the T3A8 diagnostic, which rounds inputs to each compressed GEMV on the fly.
 */
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int D=96, H=24, T=64, V=65;
using u8=uint8_t;
using i8=int8_t;
struct Mat { const void* ptr; const float* gain; };
struct Layer {
    const float *g1, *b1, *g2, *b2;
    Mat qkv, proj, up, down;
};
struct Model {
    const float *pos, *tok, *g, *b;
    Layer block[3];
};
struct Cache {
    float k[3][T][D],v[3][T][D];
};
enum Kind { FP=0, HALF=1, W8=2, T3=3, B1=4, T3A8=5, INT_REF=6, W4=7 };

static inline float sum8(__m256 v){
    auto s=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,0x55)));
}
static inline int isum8(__m256i v){
    auto s=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
    s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0x4e));
    s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0xb1));
    return _mm_cvtsi128_si32(s);
}

template<int mode>
static inline __m256 load8(const void* p,int offset){
    if constexpr(mode==FP)return _mm256_loadu_ps(static_cast<const float*>(p)+offset);
    if constexpr(mode==HALF)return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const uint16_t*>(p)+offset)));
    if constexpr(mode==W8){
        auto b=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(static_cast<const i8*>(p)+offset));
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
    }
    if constexpr(mode==W4){
        int32_t raw;
        std::memcpy(&raw,static_cast<const u8*>(p)+offset/2,4);
        const auto shifts=_mm256_setr_epi32(0,4,8,12,16,20,24,28);
        auto q=_mm256_srlv_epi32(_mm256_set1_epi32(raw),shifts);
        auto c=_mm256_and_si256(q,_mm256_set1_epi32(15));
        return _mm256_cvtepi32_ps(_mm256_sub_epi32(c,_mm256_set1_epi32(7)));
    }
    if constexpr(mode==B1){
        const auto bit=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
        auto word=_mm256_set1_epi32(static_cast<const u8*>(p)[offset/8]);
        const auto vals=_mm256_setr_ps(-1,1,-1,1,-1,1,-1,1);
        return _mm256_permutevar8x32_ps(vals,_mm256_srlv_epi32(word,bit));
    }
    return _mm256_setzero_ps();
}
template<int mode,int n>
static inline float dot(const void* p,int offset,const float *x){
    static_assert(n%32==0);
    __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a;
    for(int j=0;j<n;j+=32){
        __m256 p0,p1,p2,p3;
        if constexpr(mode==T3){
            // 8 bytes, each holds four codes for columns spaced by 8.
            auto q=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(static_cast<const u8*>(p)+(offset+j)/4));
            auto idx=_mm256_cvtepu8_epi32(q);
            const auto vals=_mm256_setr_ps(-1,0,1,0,-1,0,1,0);
            p0=_mm256_permutevar8x32_ps(vals,idx);
            p1=_mm256_permutevar8x32_ps(vals,_mm256_srli_epi32(idx,2));
            p2=_mm256_permutevar8x32_ps(vals,_mm256_srli_epi32(idx,4));
            p3=_mm256_permutevar8x32_ps(vals,_mm256_srli_epi32(idx,6));
        } else {
            p0=load8<mode>(p,offset+j); p1=load8<mode>(p,offset+j+8);
            p2=load8<mode>(p,offset+j+16); p3=load8<mode>(p,offset+j+24);
        }
        a=_mm256_fmadd_ps(_mm256_loadu_ps(x+j),p0,a);
        b=_mm256_fmadd_ps(_mm256_loadu_ps(x+j+8),p1,b);
        c=_mm256_fmadd_ps(_mm256_loadu_ps(x+j+16),p2,c);
        d=_mm256_fmadd_ps(_mm256_loadu_ps(x+j+24),p3,d);
    }
    return sum8(_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d)));
}
template<int n>
static inline int dot_i8(const u8* p,const i8* x){
    auto sum=_mm256_setzero_si256();
    const auto sh=_mm256_setr_epi32(0,0,2,2,4,4,6,6);
    const auto ones=_mm256_set1_epi8(1);
    for(int j=0;j<n;j+=32){
        int64_t word;
        std::memcpy(&word,p+j/4,8);
        auto z=_mm256_srlv_epi32(_mm256_set1_epi64x(word),sh);
        auto q=_mm256_sub_epi8(_mm256_and_si256(z,_mm256_set1_epi8(3)),ones);
        auto s=_mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+j)),q);
        // No 16-bit overflow: per lane at most 254 * (384/32) = 3,048.
        auto r=_mm256_maddubs_epi16(ones,s);
        sum=_mm256_add_epi16(sum,r);
    }
    return isum8(_mm256_madd_epi16(sum,_mm256_set1_epi16(1)));
}

template<int n>
static inline void round_i8(const float* x,float scale,i8* a){
    static_assert(n%32==0);
    const auto s=_mm256_set1_ps(scale);
    const auto order=_mm256_setr_epi32(0,4,1,5,2,6,3,7);
    for(int i=0;i<n;i+=32){
        // IEEE round-to-nearest-even, using division like the scalar reference.
        auto w=_mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(x+i),s));
        auto q=_mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(x+i+8),s));
        auto r=_mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(x+i+16),s));
        auto t=_mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(x+i+24),s));
        auto packed=_mm256_packs_epi16(_mm256_packs_epi32(w,q),_mm256_packs_epi32(r,t));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a+i),_mm256_permutevar8x32_epi32(packed,order));
    }
}

template<int mode,int n,int out>
static inline void gemv(const Mat& w,const float* x,float* y){
    if constexpr(mode==T3A8 || mode==INT_REF){
        float peak=0;
        for(int i=0;i<n;i++)peak=std::max(peak,std::abs(x[i]));
        const float s=std::max(peak/127.f,1e-12f);
        alignas(32) i8 a[n];
        if constexpr(mode==T3A8)round_i8<n>(x,s,a);
        else for(int i=0;i<n;i++)a[i]=static_cast<i8>(std::nearbyint(x[i]/s));
        for(int i=0;i<out;i++){
            int z=0;
            if constexpr(mode==T3A8)z=dot_i8<n>(static_cast<const u8*>(w.ptr)+i*n/4,a);
            else {
                auto row=static_cast<const i8*>(w.ptr)+i*n;
                for(int j=0;j<n;j++)z+=row[j]*int(a[j]);
            }
            y[i]=float(z)*(w.gain[i]*s);
        }
    } else {
        for(int i=0;i<out;i++){
            float z=dot<mode,n>(w.ptr,i*n,x);
            if constexpr(mode!=FP && mode!=HALF)z*=w.gain[i];
            y[i]=z;
        }
    }
}

static void norm(const float *x,const float *g,const float *b,float *y){
    float mean=0,var=0;
    for(int j=0;j<D;j++)mean+=x[j];
    mean/=D;
    for(int j=0;j<D;j++){float t=x[j]-mean;var+=t*t;}
    float s=1/std::sqrt(var/D+1e-5f);
    for(int j=0;j<D;j++)y[j]=(x[j]-mean)*s*g[j]+b[j];
}

static void attention(int t,int l,const float *qkv,Cache& cache,float* y){
    std::memcpy(cache.k[l][t],qkv+D,D*sizeof(float));
    std::memcpy(cache.v[l][t],qkv+D*2,D*sizeof(float));
    for(int h=0;h<D;h+=H){
        float score[T],high=-1e30f;
        for(int s=0;s<=t;s++){
            float dot_=0;
            for(int i=0;i<H;i++)dot_+=qkv[h+i]*cache.k[l][s][h+i];
            score[s]=dot_*(1/std::sqrt(float(H)));
            high=std::max(high,score[s]);
        }
        float total=0;
        for(int s=0;s<=t;s++){
            score[s]=std::exp(score[s]-high); total+=score[s];
        }
        std::fill(y+h,y+h+H,0.f);
        for(int s=0;s<=t;s++){
            float a=score[s]/total;
            for(int i=0;i<H;i++)y[h+i]+=a*cache.v[l][s][h+i];
        }
    }
}

template<int mode>
static void forward(const Model& m,const u8* tokens,int count,float* logits){
    Cache cache;
    alignas(32) float h[D],x[D],a[3*D],z[4*D];
    for(int i=0;i<count;i++){
        const int t=i%T;
        auto emb=m.tok+D*tokens[i];
        for(int j=0;j<D;j++)h[j]=emb[j]+m.pos[t*D+j];
        for(int l=0;l<3;l++){
            auto &b=m.block[l];
            norm(h,b.g1,b.b1,x);
            gemv<mode,D,3*D>(b.qkv,x,a);
            attention(t,l,a,cache,x);
            gemv<mode,D,D>(b.proj,x,a);
            for(int j=0;j<D;j++)h[j]+=a[j];
            norm(h,b.g2,b.b2,x);
            gemv<mode,D,4*D>(b.up,x,z);
            for(float& v:z)v*=.5f*(1.f+std::erf(v*.7071067811865475f));
            gemv<mode,4*D,D>(b.down,z,a);
            for(int j=0;j<D;j++)h[j]+=a[j];
        }
        norm(h,m.g,m.b,x);
        gemv<FP,D,V>({m.tok,nullptr},x,logits+i*V);
    }
}
} // namespace

API int decoder(const Model* m,int mode,const u8* tokens,int count,float* logits){
    if (!m || !tokens || !logits || count<1 || count>1000000)return -1;
    for(int i=0;i<count;i++)if(tokens[i]>=V)return -2;
    switch(mode){
    case FP:forward<FP>(*m,tokens,count,logits);break;
    case HALF:forward<HALF>(*m,tokens,count,logits);break;
    case W8:forward<W8>(*m,tokens,count,logits);break;
    case T3:forward<T3>(*m,tokens,count,logits);break;
    case B1:forward<B1>(*m,tokens,count,logits);break;
    case T3A8:forward<T3A8>(*m,tokens,count,logits);break;
    case INT_REF:forward<INT_REF>(*m,tokens,count,logits);break;
    case W4:forward<W4>(*m,tokens,count,logits);break;
    default:return -3;
    }
    return 0;
}
