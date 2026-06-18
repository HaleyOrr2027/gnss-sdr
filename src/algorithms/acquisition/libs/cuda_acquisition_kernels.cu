#include "cuda_acquisition_kernels.cuh"
#include <cuda_runtime.h>

__global__ void mult_vectors_batched_kernel(
    const float2* input,
    const float2* wipeoffs,
    float2* dest,
    int fft_size,
    int fft_size_pow2,
    int num_doppler_bins)
{
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    int bin = blockIdx.y * blockDim.y + threadIdx.y;

    if (sample >= fft_size || bin >= num_doppler_bins)
        return;

    int src_index = sample;
    int wipeoff_index = bin * fft_size + sample;
    int dest_index = bin * fft_size_pow2 + sample;

    float2 a = input[src_index];
    float2 b = wipeoffs[wipeoff_index];

    dest[dest_index] = make_float2(
        a.x * b.x - a.y * b.y,
        a.x * b.y + a.y * b.x
    );
}

__global__ void mult_code_batched_kernel(
    const float2* signal_fft,
    const float2* code_fft,
    float2* dest,
    int fft_size_pow2,
    int num_doppler_bins)
{
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    int bin = blockIdx.y * blockDim.y + threadIdx.y;

    if (sample >= fft_size_pow2 || bin >= num_doppler_bins)
        return;

    int idx = bin * fft_size_pow2 + sample;

    float2 a = signal_fft[idx];
    float2 b = code_fft[sample];

    dest[idx] = make_float2(
        a.x * b.x - a.y * b.y,
        a.x * b.y + a.y * b.x
    );
}

__global__ void magnitude_squared_batched_kernel(
    const float2* src,
    float* dest,
    int fft_size,
    int fft_size_pow2,
    int num_doppler_bins)
{
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    int bin = blockIdx.y * blockDim.y + threadIdx.y;

    if (sample >= fft_size || bin >= num_doppler_bins)
        return;

    int src_idx = bin * fft_size_pow2 + sample;
    int dest_idx = bin * fft_size + sample;

    float2 x = src[src_idx];

    dest[dest_idx] = x.x * x.x + x.y * x.y;
}

__global__ void conj_vector_kernel(
    const float2* src,
    float2* dest,
    int size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= size)
        return;

    dest[i] = make_float2(src[i].x, -src[i].y);
}

__global__ void argmax_magnitude_kernel(
    const float* magnitude,
    float* out_mag,
    int* out_bin,
    int* out_idx,
    int fft_size,
    int num_doppler_bins)
{
    extern __shared__ unsigned char shared_mem[];

    float* local_mag = (float*)shared_mem;
    int* local_bin = (int*)&local_mag[blockDim.x];
    int* local_idx = (int*)&local_bin[blockDim.x];

    int lid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = fft_size * num_doppler_bins;

    float best_mag = -1.0f;
    int best_bin = 0;
    int best_idx = 0;

    for (int i = gid; i < total; i += gridDim.x * blockDim.x)
    {
        float m = magnitude[i];

        if (m > best_mag)
        {
            best_mag = m;
            best_bin = i / fft_size;
            best_idx = i % fft_size;
        }
    }

    local_mag[lid] = best_mag;
    local_bin[lid] = best_bin;
    local_idx[lid] = best_idx;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (lid < stride && local_mag[lid + stride] > local_mag[lid])
        {
            local_mag[lid] = local_mag[lid + stride];
            local_bin[lid] = local_bin[lid + stride];
            local_idx[lid] = local_idx[lid + stride];
        }

        __syncthreads();
    }

    if (lid == 0)
    {
        out_mag[blockIdx.x] = local_mag[0];
        out_bin[blockIdx.x] = local_bin[0];
        out_idx[blockIdx.x] = local_idx[0];
    }
}

void launch_mult_vectors_batched(
    const float2* input,
    const float2* wipeoffs,
    float2* dest,
    int fft_size,
    int fft_size_pow2,
    int num_doppler_bins)
{
    dim3 block(32, 8);
    dim3 grid(
        (fft_size + block.x - 1) / block.x,
        (num_doppler_bins + block.y - 1) / block.y);

    mult_vectors_batched_kernel<<<grid, block>>>(
        input, wipeoffs, dest,
        fft_size, fft_size_pow2, num_doppler_bins);
}

void launch_mult_code_batched(
    const float2* signal_fft,
    const float2* code_fft,
    float2* dest,
    int fft_size_pow2,
    int num_doppler_bins)
{
    dim3 block(32, 8);
    dim3 grid(
        (fft_size_pow2 + block.x - 1) / block.x,
        (num_doppler_bins + block.y - 1) / block.y);

    mult_code_batched_kernel<<<grid, block>>>(
        signal_fft, code_fft, dest,
        fft_size_pow2, num_doppler_bins);
}

void launch_magnitude_squared_batched(
    const float2* src,
    float* dest,
    int fft_size,
    int fft_size_pow2,
    int num_doppler_bins)
{
    dim3 block(32, 8);
    dim3 grid(
        (fft_size + block.x - 1) / block.x,
        (num_doppler_bins + block.y - 1) / block.y);

    magnitude_squared_batched_kernel<<<grid, block>>>(
        src, dest,
        fft_size, fft_size_pow2, num_doppler_bins);
}

void launch_conj_vector(
    const float2* src,
    float2* dest,
    int size)
{
    int block = 256;
    int grid = (size + block - 1) / block;

    conj_vector_kernel<<<grid, block>>>(src, dest, size);
}

void launch_argmax_magnitude(
    const float* magnitude,
    float* out_mag,
    int* out_bin,
    int* out_idx,
    int fft_size,
    int num_doppler_bins,
    int num_groups)
{
    int block = 64;
    size_t shared_size = block * (sizeof(float) + 2 * sizeof(int));

    argmax_magnitude_kernel<<<num_groups, block, shared_size>>>(
        magnitude, out_mag, out_bin, out_idx,
        fft_size, num_doppler_bins);
}