#include <cuda_runtime.h>
#include <cuda_bf16.h>

// One warp cooperates on 32 outputs. Rank and gate are folded at cast time.
__global__ void residual(__nv_bfloat16 *logits, const float *latent,
                         const float4 *up, float gain, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const float4 a = up[row*4+j];
        const float4 b = reinterpret_cast<const float4 *>(latent)[j];
        sum += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
    }
    logits[row] = __float2bfloat16_rn(__bfloat162float(logits[row]) +
                  gain * fminf(1.f, fmaxf(-1.f, sum)));
}

extern "C" int apply16(void *logits, const float *latent, const void *up,
                       float gain, int rows, cudaStream_t stream) {
    if (!logits || !latent || !up || rows <= 0 || rows > 1048576 ||
        !(gain >= 0 && gain <= 1)) return cudaErrorInvalidValue;
    residual<<<(rows+127)/128,128,0,stream>>>(
        static_cast<__nv_bfloat16 *>(logits), latent,
        static_cast<const float4 *>(up), gain, rows);
    return cudaGetLastError();
}
