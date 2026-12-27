/*
 * TritLab CPU microkernels, fixed [64,64,32,10] for the included experiment.
 * Required ISA: AVX2. No fast-math, no external inference libraries.
 * All inputs are uint8_t in [0,16]. All weights are output-major.
 */
#include <immintrin.h>
#include <cstdint>
#include <algorithm>
#include <cstring>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using u8 = uint8_t;

static inline int reduce_i(__m256i v) {
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v,1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum,0x4e));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum,0xb1));
    return _mm_cvtsi128_si32(sum);
}

static inline float reduce_f(__m256 v) {
    auto sum = _mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    sum = _mm_add_ps(sum,_mm_movehl_ps(sum,sum));
    sum = _mm_add_ss(sum,_mm_shuffle_ps(sum,sum,0x55));
    return _mm_cvtss_f32(sum);
}

template<int N, int M>
static inline void fp_layer(const float* x, const float* w, const float* bias, float* y){
    for(int i=0;i<M;i++){
        auto acc = _mm256_setzero_ps();
        for(int j=0;j<N;j+=8){
            auto a=_mm256_loadu_ps(x+j);
            auto b=_mm256_loadu_ps(w+i*N+j);
            acc=_mm256_add_ps(acc,_mm256_mul_ps(a,b));
        }
        float z=reduce_f(acc)+bias[i];
        y[i]=M==10 ? z*3.f : std::clamp(z,-1.f,1.f);
    }
}

API void infer_fp(const u8* pixels, int count, const float* w, const float* bias, float* y){
    for(int n=0;n<count;n++){
        alignas(32) float a[64], b[64], c[32];
        for(int j=0;j<64;j++) a[j]=float(pixels[n*64+j])*(1.f/16.f);
        fp_layer<64,64>(a,w,bias,b);
        fp_layer<64,32>(b,w+4096,bias+64,c);
        fp_layer<32,10>(c,w+6144,bias+96,y+n*10);
    }
}

// Integer weights in -1,0,+1. Limit of 16 on activations guarantees that
// SSSE3/AVX2 pairwise signed sums cannot saturate. Each partial sum <= 1024.
template<int N>
static inline int dot_sign(const i8* x,const i8* w){
    auto sums=_mm256_setzero_si256();
    auto ones=_mm256_set1_epi8(1);
    for(int j=0;j<N;j+=32){
        auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+j));
        auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+j));
        auto signed_x=_mm256_sign_epi8(a,b);
        sums=_mm256_add_epi16(sums,_mm256_maddubs_epi16(ones,signed_x));
    }
    return reduce_i(_mm256_madd_epi16(sums,_mm256_set1_epi16(1)));
}

template<int N>
static inline int dot_i16(const i16* x,const i16* w){
    auto sums=_mm256_setzero_si256();
    for(int j=0;j<N;j+=16){
        auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+j));
        auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+j));
        sums=_mm256_add_epi32(sums,_mm256_madd_epi16(a,b));
    }
    return reduce_i(sums);
}

// A conventional byte multiply-accumulate with signed inputs. Bias x by 16
// and subtract 16*sum(weights) in the precomputed bias vector.
template<int N>
static inline int dot_i8(const i8* x,const i8* w){
    auto sums=_mm256_setzero_si256();
    for(int j=0;j<N;j+=32){
        auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+j));
        auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+j));
        sums=_mm256_add_epi16(sums,_mm256_maddubs_epi16(a,b));
    }
    return reduce_i(_mm256_madd_epi16(sums,_mm256_set1_epi16(1)));
}

template<int N,int M,int Mode,typename T>
static inline void q_layer(const T* x,const T* w,const i32* bias,
                           int den,int cap,T* next,i32* out){
    for(int i=0;i<M;i++){
        int z=bias[i];
        if constexpr(Mode==0) z+=dot_sign<N>(x,w+i*N);
        if constexpr(Mode==1) z+=dot_i16<N>(x,w+i*N);
        if constexpr(Mode==2) z+=dot_i8<N>(x,w+i*N);
        if constexpr(M==10){
            out[i]=z;
        }else{
            int abs_q=(std::abs(z)*cap+den/2)/den;
            int v=std::min(cap,abs_q);
            next[i]=static_cast<T>((z<0?-v:v)+(Mode==2?16:0));
        }
    }
}

template<int Mode,typename T>
static void integer_mlp(const u8* pixels,int count,const T* w,const i32* bias,
                        int d0,int d1,int cap,i32* out){
    for(int n=0;n<count;n++){
        alignas(32) T a[64],b[64],c[32];
        for(int j=0;j<64;j++) a[j]=static_cast<T>(pixels[n*64+j]+(Mode==2?16:0));
        q_layer<64,64,Mode,T>(a,w,bias,16*d0,cap,b,nullptr);
        q_layer<64,32,Mode,T>(b,w+4096,bias+64,cap*d1,cap,c,nullptr);
        q_layer<32,10,Mode,T>(c,w+6144,bias+96,1,cap,nullptr,out+n*10);
    }
}

API void infer_sign(const u8* x,int n,const i8* w,const i32* bias,int d0,int d1,int cap,i32* out){
    integer_mlp<0>(x,n,w,bias,d0,d1,cap,out);
}
API void infer_i16(const u8* x,int n,const i16* w,const i32* bias,int d0,int d1,int cap,i32* out){
    integer_mlp<1>(x,n,w,bias,d0,d1,cap,out);
}
API void infer_i8(const u8* x,int n,const i8* w,const i32* bias,int d0,int d1,int cap,i32* out){
    integer_mlp<2>(x,n,w,bias,d0,d1,cap,out);
}

// Decode only the current output row, even when the row starts halfway
// through a base-243 byte. The shared table contains 243 * 8 bytes.
template<int N,int M>
static inline void packed_layer(const i8* x,const u8* packed,const i32* bias,
                               int den,int cap,i8* next,i32* out,const i8* table){
    for(int i=0;i<M;i++){
        alignas(32) i8 tmp[N+16];
        int first=i*N/5, offset=i*N%5;
        for(int b=0;b<(N+offset+4)/5;b++){
            std::memcpy(tmp+5*b,table+8*packed[first+b],8);
        }
        int z=bias[i]+dot_sign<N>(x,tmp+offset);
        if constexpr(M==10)out[i]=z;
        else {
            int v=std::min(cap,(std::abs(z)*cap+den/2)/den);
            next[i]=static_cast<i8>(z<0?-v:v);
        }
    }
}
API void infer_packed(const u8* pixels,int count,const u8* w,const i32* bias,
                      int d0,int d1,int cap,i32* out,const i8* table){
    for(int n=0;n<count;n++){
        alignas(32) i8 a[64],b[64],c[32];
        std::memcpy(a,pixels+n*64,64);
        packed_layer<64,64>(a,w,bias,16*d0,cap,b,nullptr,table);
        packed_layer<64,32>(b,w+820,bias+64,cap*d1,cap,c,nullptr,table);
        packed_layer<32,10>(c,w+1230,bias+96,1,cap,nullptr,out+n*10,table);
    }
}

// Equal dynamic work in a loop-carried sum with intentional overflows.
// Return the sum of all intermediate signed results, not just the last one.
API int64_t binary_loop(const i16* values,int n,int repeats){
    int64_t checksum=0;
    int x=0;
    for(int r=0;r<repeats;r++) for(int i=0;i<n;i++){
        x=(((x+values[i])+32768)&65535)-32768;
        checksum+=x;
    }
    return checksum;
}
API int64_t ternary_loop(const i16* values,int n,int repeats){
    int64_t checksum=0;
    int x=0;
    for(int r=0;r<repeats;r++) for(int i=0;i<n;i++){
        int t=x+values[i];
        x=t>9841?t-19683:(t<-9841?t+19683:t);
        checksum+=x;
    }
    return checksum;
}
