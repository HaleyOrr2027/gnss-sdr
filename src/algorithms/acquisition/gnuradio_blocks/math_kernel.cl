#define MUL_RE(a,b) (a.x*b.x - a.y*b.y)
#define MUL_IM(a,b) (a.x*b.y + a.y*b.x)
#define SUM_RE(a,b) (a.x + b.x)
#define SUM_IM(a,b) (a.y + b.y)

__kernel void add_vectors(__global const float2* src1, __global const float2* src2, __global float2* dest)
{
    int gid = get_global_id(0);
    dest[gid] = (float2)(SUM_RE(src1[gid],src2[gid]),SUM_IM(src1[gid],src2[gid]));
}

__kernel void mult_vectors(__global const float2* src1, __global const float2* src2, __global float2* dest)
{
    int gid = get_global_id(0);
    dest[gid] = (float2)(MUL_RE(src1[gid],src2[gid]),MUL_IM(src1[gid],src2[gid]));
}

__kernel void conj_vector(__global const float2* src, __global float2* dest)
{
    int gid = get_global_id(0);
    dest[gid] = ((float2)(1,-1)) * src[gid];
}

__kernel void magnitude_squared(__global const float2* src, __global float* dest)
{
    int gid = get_global_id(0);
    dest[gid] = src[gid].x*src[gid].x + src[gid].y*src[gid].y;
}

__kernel void magnitude_squared_offset(
    __global const float2* src,
    __global float* dest,
    int offset)
{
    int gid = get_global_id(0);

    dest[offset + gid] =
        src[gid].x * src[gid].x +
        src[gid].y * src[gid].y;
}

__kernel void argmax_magnitude(
    __global const float* magnitude,
    __global float* out_mag,
    __global int* out_bin,
    __global int* out_idx,
    int fft_size,
    int num_doppler_bins,
    __local float* local_mag,
    __local int* local_bin,
    __local int* local_idx)
{
    int lid = get_local_id(0);
    int gid = get_global_id(0);
    int total = fft_size * num_doppler_bins;

    float best_mag = -1.0f;
    int best_bin = 0;
    int best_idx = 0;

    for (int i = gid; i < total; i += get_global_size(0))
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

    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = get_local_size(0) / 2; stride > 0; stride >>= 1)
    {
        if (lid < stride && local_mag[lid + stride] > local_mag[lid])
        {
            local_mag[lid] = local_mag[lid + stride];
            local_bin[lid] = local_bin[lid + stride];
            local_idx[lid] = local_idx[lid + stride];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0)
    {
        out_mag[get_group_id(0)] = local_mag[0];
        out_bin[get_group_id(0)] = local_bin[0];
        out_idx[get_group_id(0)] = local_idx[0];
    }
}

__kernel void mult_vectors_batched(
    __global const float2* input,
    __global const float2* wipeoffs,
    __global float2* dest,
    int fft_size,
    int fft_size_pow2)
{
    int sample = get_global_id(0);
    int bin = get_global_id(1);

    int src_index = sample;
    int wipeoff_index = bin * fft_size + sample;
    int dest_index = bin * fft_size_pow2 + sample;

    dest[dest_index] = (float2)(
        input[src_index].x * wipeoffs[wipeoff_index].x - input[src_index].y * wipeoffs[wipeoff_index].y,
        input[src_index].x * wipeoffs[wipeoff_index].y + input[src_index].y * wipeoffs[wipeoff_index].x
    );
}

__kernel void mult_code_batched(
    __global const float2* signal_fft,
    __global const float2* code_fft,
    __global float2* dest,
    int fft_size_pow2)
{
    int sample = get_global_id(0);
    int bin = get_global_id(1);

    int idx = bin * fft_size_pow2 + sample;

    float2 a = signal_fft[idx];
    float2 b = code_fft[sample];

    dest[idx] = (float2)(
        a.x * b.x - a.y * b.y,
        a.x * b.y + a.y * b.x
    );
}

__kernel void magnitude_squared_batched(
    __global const float2* src,
    __global float* dest,
    int fft_size,
    int fft_size_pow2)
{
    int sample = get_global_id(0);
    int bin = get_global_id(1);

    int src_idx = bin * fft_size_pow2 + sample;
    int dest_idx = bin * fft_size + sample;

    float2 x = src[src_idx];

    dest[dest_idx] = x.x * x.x + x.y * x.y;
}