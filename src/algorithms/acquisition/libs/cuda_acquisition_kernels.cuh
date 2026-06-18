#pragma once

#include <cuda_runtime.h>

void launch_mult_vectors_batched(
    const float2* input,
    const float2* wipeoffs,
    float2* dest,
    int fft_size,
    int fft_size_pow2,
    int num_doppler_bins);

void launch_mult_code_batched(
    const float2* signal_fft,
    const float2* code_fft,
    float2* dest,
    int fft_size_pow2,
    int num_doppler_bins);

void launch_magnitude_squared_batched(
    const float2* src,
    float* dest,
    int fft_size,
    int fft_size_pow2,
    int num_doppler_bins);

void launch_conj_vector(
    const float2* src,
    float2* dest,
    int size);

void launch_argmax_magnitude(
    const float* magnitude,
    float* out_mag,
    int* out_bin,
    int* out_idx,
    int fft_size,
    int num_doppler_bins,
    int num_groups);