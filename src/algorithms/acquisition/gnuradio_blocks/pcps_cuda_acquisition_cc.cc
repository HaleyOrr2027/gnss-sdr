/*!
 * \file pcps_cuda_acquisition_cc.cc
 * \brief This class implements a Parallel Code Phase Search Acquisition
 * using CUDA to offload acquisition functions to the GPU.
 */

#include "pcps_cuda_acquisition_cc.h"
#include "cuda_acquisition_kernels.cuh"
#include "MATH_CONSTANTS.h"  // TWO_PI

#include <gnuradio/io_signature.h>
#include <volk/volk.h>
#include <volk_gnsssdr/volk_gnsssdr.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <cufft.h>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <utility>

#if USE_GLOG_AND_GFLAGS
#include <glog/logging.h>
#else
#include <absl/log/log.h>
#endif

namespace
{
int cuda_acq_count = 0;
double cuda_total_time = 0.0;
bool cuda_printed_results = false;

inline void cuda_check(cudaError_t err, const char* what)
{
    if (err != cudaSuccess)
        {
            std::cerr << "CUDA error in " << what << ": "
                      << cudaGetErrorString(err) << '\n';
        }
}

inline void cufft_check(cufftResult err, const char* what)
{
    if (err != CUFFT_SUCCESS)
        {
            std::cerr << "cuFFT error in " << what << ": " << err << '\n';
        }
}
}  // namespace


pcps_cuda_acquisition_cc_sptr pcps_make_cuda_acquisition_cc(const Acq_Conf& conf, uint32_t max_dwells)
{
    return pcps_cuda_acquisition_cc_sptr(new pcps_cuda_acquisition_cc(conf, max_dwells));
}


pcps_cuda_acquisition_cc::pcps_cuda_acquisition_cc(const Acq_Conf& conf, uint32_t max_dwells)
    : acquisition_impl_interface("pcps_cuda_acquisition_cc",
          gr::io_signature::make(1, 1, static_cast<int>(sizeof(gr_complex) * conf.sampled_ms * conf.samples_per_ms)),
          gr::io_signature::make(0, 1, sizeof(Gnss_Synchro))),
      d_cu_buffer_in(nullptr),
      d_cu_buffer_fft_codes(nullptr),
      d_cu_buffer_1(nullptr),
      d_cu_buffer_2(nullptr),
      d_cu_buffer_magnitude(nullptr),
      d_cu_buffer_argmax_mag(nullptr),
      d_cu_buffer_argmax_bin(nullptr),
      d_cu_buffer_argmax_idx(nullptr),
      d_cu_buffer_grid_doppler_wipeoffs(nullptr),
      d_cu_fft_plan(0),
      d_cu_fft_batch_size(1),
      d_acq_params(conf),
      d_gnss_synchro(nullptr),
      d_sample_counter(0ULL),
      d_max_doppler_indexs(nullptr),
      d_mag(0.0),
      d_input_power(0.0),
      d_test_statistics(0.0),
      d_state(0),
      d_cuda(1),
      d_max_dwells(max_dwells),
      d_well_count(0),
      d_fft_size(conf.sampled_ms * conf.samples_per_ms),
      d_fft_size_pow2(static_cast<uint32_t>(std::pow(2, std::ceil(std::log2(2 * d_fft_size))))),
      d_num_doppler_bins(0),
      d_code_phase(0),
      d_channel(0),
      d_in_dwell_count(0),
      d_active(false),
      d_core_working(false),
      d_in_buffer(d_max_dwells, std::vector<gr_complex>(d_fft_size)),
      d_magnitude(d_fft_size),
      d_fft_codes(d_fft_size_pow2),
      d_zero_vector(d_fft_size_pow2 - d_fft_size, gr_complex(0.0, 0.0))
{
    this->message_port_register_out(pmt::mp("events"));

    for (int doppler = d_acq_params.doppler_min;
         doppler <= d_acq_params.doppler_max;
         doppler += d_acq_params.doppler_step)
        {
            d_num_doppler_bins++;
        }

    d_cu_fft_batch_size = static_cast<int>(d_num_doppler_bins);
    d_magnitude.resize(d_fft_size * d_num_doppler_bins);

    d_cuda = init_cuda_environment();

    if (d_cuda != 0)
        {
            d_fft_if = gnss_fft_fwd_make_unique(d_fft_size);
            d_ifft = gnss_fft_rev_make_unique(d_fft_size);
        }

    d_grid_doppler_wipeoffs =
        std::vector<std::vector<gr_complex>>(d_num_doppler_bins, std::vector<gr_complex>(d_fft_size));

    for (uint32_t doppler_index = 0; doppler_index < d_num_doppler_bins; doppler_index++)
        {
            const int doppler = d_acq_params.doppler_min +
                                static_cast<int>(d_acq_params.doppler_step * doppler_index);

            const float phase_step_rad =
                static_cast<float>(TWO_PI) * doppler / static_cast<float>(d_acq_params.fs_in);

            std::array<float, 1> phase{};
            volk_gnsssdr_s32f_sincos_32fc(
                d_grid_doppler_wipeoffs[doppler_index].data(),
                -phase_step_rad,
                phase.data(),
                d_fft_size);

            if (d_cuda == 0)
                {
                    cuda_check(cudaMemcpy(
                                   d_cu_buffer_grid_doppler_wipeoffs + (doppler_index * d_fft_size),
                                   reinterpret_cast<const float2*>(d_grid_doppler_wipeoffs[doppler_index].data()),
                                   sizeof(float2) * d_fft_size,
                                   cudaMemcpyHostToDevice),
                        "copy Doppler wipeoff grid");
                }
        }

    if (d_cuda == 0)
        {
            cuda_check(cudaMemset(
                           d_cu_buffer_1,
                           0,
                           sizeof(float2) * d_fft_size_pow2 * d_num_doppler_bins),
                "zero padded CUDA FFT input buffer");
        }
}


pcps_cuda_acquisition_cc::~pcps_cuda_acquisition_cc()
{
    if (!cuda_printed_results && cuda_acq_count > 0)
        {
            cuda_printed_results = true;

            std::cout << std::fixed << std::setprecision(6);
            std::cout << "\nCUDA ACQUISITION SPEED / BENCHMARK\n";
            std::cout << "Attempts: " << cuda_acq_count << "\n";
            std::cout << "Total time: " << cuda_total_time << " s\n";
            std::cout << "Average time: " << cuda_total_time / cuda_acq_count << " s\n";
        }

    if (d_cuda == 0)
        {
            cufftDestroy(d_cu_fft_plan);

            cudaFree(d_cu_buffer_in);
            cudaFree(d_cu_buffer_fft_codes);
            cudaFree(d_cu_buffer_1);
            cudaFree(d_cu_buffer_2);
            cudaFree(d_cu_buffer_magnitude);
            cudaFree(d_cu_buffer_argmax_mag);
            cudaFree(d_cu_buffer_argmax_bin);
            cudaFree(d_cu_buffer_argmax_idx);
            cudaFree(d_cu_buffer_grid_doppler_wipeoffs);
        }

    try
        {
            if (d_acq_params.dump)
                {
                    d_dump_file.close();
                }
        }
    catch (const std::ofstream::failure& e)
        {
            std::cerr << "Problem closing Acquisition dump file: "
                      << d_acq_params.dump_filename << '\n';
        }
    catch (const std::exception& e)
        {
            std::cerr << e.what() << '\n';
        }
}


int pcps_cuda_acquisition_cc::init_cuda_environment()
{
    cudaError_t cuda_err = cudaSetDevice(0);
    if (cuda_err != cudaSuccess)
        {
            std::cout << "Error selecting CUDA device: "
                      << cudaGetErrorString(cuda_err) << '\n';
            return 1;
        }

    d_cu_fft_batch_size = static_cast<int>(d_num_doppler_bins);

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_in),
        sizeof(float2) * d_fft_size);
    if (cuda_err != cudaSuccess) return 2;

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_grid_doppler_wipeoffs),
        sizeof(float2) * d_fft_size * d_num_doppler_bins);
    if (cuda_err != cudaSuccess) return 3;

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_fft_codes),
        sizeof(float2) * d_fft_size_pow2);
    if (cuda_err != cudaSuccess) return 4;

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_1),
        sizeof(float2) * d_fft_size_pow2 * d_num_doppler_bins);
    if (cuda_err != cudaSuccess) return 5;

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_2),
        sizeof(float2) * d_fft_size_pow2 * d_num_doppler_bins);
    if (cuda_err != cudaSuccess) return 6;

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_magnitude),
        sizeof(float) * d_fft_size * d_num_doppler_bins);
    if (cuda_err != cudaSuccess) return 7;

    const int local_size = 64;
    const int total = static_cast<int>(d_fft_size * d_num_doppler_bins);
    const int num_groups = (total + local_size - 1) / local_size;

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_argmax_mag),
        sizeof(float) * num_groups);
    if (cuda_err != cudaSuccess) return 8;

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_argmax_bin),
        sizeof(int) * num_groups);
    if (cuda_err != cudaSuccess) return 9;

    cuda_err = cudaMalloc(reinterpret_cast<void**>(&d_cu_buffer_argmax_idx),
        sizeof(int) * num_groups);
    if (cuda_err != cudaSuccess) return 10;

    int n[1] = {static_cast<int>(d_fft_size_pow2)};

    cufftResult cufft_err = cufftPlanMany(
        &d_cu_fft_plan,
        1,
        n,
        nullptr,
        1,
        static_cast<int>(d_fft_size_pow2),
        nullptr,
        1,
        static_cast<int>(d_fft_size_pow2),
        CUFFT_C2C,
        static_cast<int>(d_num_doppler_bins));

    if (cufft_err != CUFFT_SUCCESS)
        {
            std::cout << "Error creating CUDA FFT plan.\n";
            return 11;
        }

    return 0;
}


void pcps_cuda_acquisition_cc::set_local_code(std::complex<float>* code)
{
    if (d_cuda == 0)
        {
            std::vector<gr_complex> code_padded(d_fft_size_pow2, gr_complex(0.0, 0.0));

            std::copy(code, code + d_fft_size, code_padded.begin());

            if (d_fft_size_pow2 >= 2 * d_fft_size)
                {
                    std::copy(code, code + d_fft_size,
                        code_padded.begin() + (d_fft_size_pow2 - d_fft_size));
                }

            cuda_check(cudaMemcpy(
                           d_cu_buffer_2,
                           reinterpret_cast<const float2*>(code_padded.data()),
                           sizeof(float2) * d_fft_size_pow2,
                           cudaMemcpyHostToDevice),
                "copy local code to CUDA");

            cufft_check(cufftExecC2C(
                            d_cu_fft_plan,
                            reinterpret_cast<cufftComplex*>(d_cu_buffer_2),
                            reinterpret_cast<cufftComplex*>(d_cu_buffer_2),
                            CUFFT_FORWARD),
                "FFT local code");

            launch_conj_vector(
                d_cu_buffer_2,
                d_cu_buffer_fft_codes,
                static_cast<int>(d_fft_size_pow2));

            cuda_check(cudaDeviceSynchronize(), "synchronize local code setup");
        }
    else
        {
            std::copy(code, code + d_fft_size, d_fft_if->get_inbuf());

            d_fft_if->execute();

            volk_32fc_conjugate_32fc(d_fft_codes.data(), d_fft_if->get_outbuf(), d_fft_size);
        }
}


void pcps_cuda_acquisition_cc::acquisition_core_volk()
{
    int doppler;
    uint32_t indext = 0;
    float magt = 0.0;
    float fft_normalization_factor = static_cast<float>(d_fft_size) * static_cast<float>(d_fft_size);
    uint64_t samplestamp = d_sample_counter_buffer[d_well_count];

    d_input_power = 0.0;
    d_mag = 0.0;

    d_well_count++;

    DLOG(INFO) << "Channel: " << d_channel
               << " , doing acquisition of satellite: " << d_gnss_synchro->System << " " << d_gnss_synchro->PRN
               << " ,sample stamp: " << d_sample_counter
               << ", threshold: " << d_acq_params.threshold
               << ", doppler_max: " << d_acq_params.doppler_max
               << ", doppler_step: " << d_acq_params.doppler_step;

    volk_32fc_magnitude_squared_32f(d_magnitude.data(), d_in_buffer[d_well_count].data(), d_fft_size);
    volk_32f_accumulator_s32f(&d_input_power, d_magnitude.data(), d_fft_size);
    d_input_power /= static_cast<float>(d_fft_size);

    for (uint32_t doppler_index = 0; doppler_index < d_num_doppler_bins; doppler_index++)
        {
            doppler = d_acq_params.doppler_min + d_acq_params.doppler_step * doppler_index;

            volk_32fc_x2_multiply_32fc(d_fft_if->get_inbuf(), d_in_buffer[d_well_count].data(),
                d_grid_doppler_wipeoffs[doppler_index].data(), d_fft_size);

            d_fft_if->execute();

            volk_32fc_x2_multiply_32fc(d_ifft->get_inbuf(),
                d_fft_if->get_outbuf(), d_fft_codes.data(), d_fft_size);

            d_ifft->execute();

            volk_32fc_magnitude_squared_32f(d_magnitude.data(), d_ifft->get_outbuf(), d_fft_size);
            volk_gnsssdr_32f_index_max_32u(&indext, d_magnitude.data(), d_fft_size);

            magt = d_magnitude[indext] / (fft_normalization_factor * fft_normalization_factor);

            if (d_mag < magt)
                {
                    d_mag = magt;

                    if (d_test_statistics < (d_mag / d_input_power) || !d_acq_params.bit_transition_flag)
                        {
                            d_gnss_synchro->Acq_delay_samples =
                                static_cast<double>(indext % static_cast<int32_t>(d_acq_params.samples_per_code));
                            d_gnss_synchro->Acq_doppler_hz = static_cast<double>(doppler);
                            d_gnss_synchro->Acq_samplestamp_samples = samplestamp;
                            d_gnss_synchro->Acq_doppler_step = d_acq_params.doppler_step;
                            d_test_statistics = d_mag / d_input_power;
                        }
                }

            if (d_acq_params.dump)
                {
                    std::stringstream filename;
                    std::streamsize nbytes = 2 * sizeof(float) * d_fft_size;
                    filename << "./test_statistics_" << d_gnss_synchro->System
                             << "_" << d_gnss_synchro->Signal[0] << d_gnss_synchro->Signal[1]
                             << "_sat_" << d_gnss_synchro->PRN
                             << "_doppler_" << doppler << ".dat";
                    d_dump_file.open(filename.str().c_str(), std::ios::out | std::ios::binary);
                    d_dump_file.write(reinterpret_cast<char*>(d_ifft->get_outbuf()), nbytes);
                    d_dump_file.close();
                }
        }

    if (!d_acq_params.bit_transition_flag)
        {
            if (d_test_statistics > d_acq_params.threshold)
                {
                    d_state = 2;
                }
            else if (d_well_count == d_max_dwells)
                {
                    d_state = 3;
                }
        }
    else
        {
            if (d_well_count == d_max_dwells)
                {
                    d_state = (d_test_statistics > d_acq_params.threshold) ? 2 : 3;
                }
        }

    d_core_working = false;
}


void pcps_cuda_acquisition_cc::acquisition_core_cuda()
{
    int doppler;
    float fft_normalization_factor = static_cast<float>(d_fft_size);
    uint32_t current_well = d_well_count;
    uint64_t samplestamp = d_sample_counter_buffer[current_well];

    d_input_power = 0.0;
    d_mag = 0.0;

    cuda_check(cudaMemcpy(
                   d_cu_buffer_in,
                   reinterpret_cast<const float2*>(d_in_buffer[current_well].data()),
                   sizeof(float2) * d_fft_size,
                   cudaMemcpyHostToDevice),
        "copy acquisition input to CUDA");

    d_well_count++;

    DLOG(INFO) << "Channel: " << d_channel
               << " , doing CUDA acquisition of satellite: "
               << d_gnss_synchro->System << " " << d_gnss_synchro->PRN
               << " , sample stamp: " << d_sample_counter
               << ", threshold: " << d_acq_params.threshold
               << ", doppler_min: " << d_acq_params.doppler_min
               << ", doppler_max: " << d_acq_params.doppler_max
               << ", doppler_step: " << d_acq_params.doppler_step;

    volk_32fc_magnitude_squared_32f(
        d_magnitude.data(),
        d_in_buffer[current_well].data(),
        d_fft_size);

    volk_32f_accumulator_s32f(
        &d_input_power,
        d_magnitude.data(),
        d_fft_size);

    d_input_power /= static_cast<float>(d_fft_size);

    auto start = std::chrono::steady_clock::now();

    launch_mult_vectors_batched(
        d_cu_buffer_in,
        d_cu_buffer_grid_doppler_wipeoffs,
        d_cu_buffer_1,
        static_cast<int>(d_fft_size),
        static_cast<int>(d_fft_size_pow2),
        static_cast<int>(d_num_doppler_bins));

    cufft_check(cufftExecC2C(
                    d_cu_fft_plan,
                    reinterpret_cast<cufftComplex*>(d_cu_buffer_1),
                    reinterpret_cast<cufftComplex*>(d_cu_buffer_2),
                    CUFFT_FORWARD),
        "batched forward FFT");

    launch_mult_code_batched(
        d_cu_buffer_2,
        d_cu_buffer_fft_codes,
        d_cu_buffer_2,
        static_cast<int>(d_fft_size_pow2),
        static_cast<int>(d_num_doppler_bins));

    cufft_check(cufftExecC2C(
                    d_cu_fft_plan,
                    reinterpret_cast<cufftComplex*>(d_cu_buffer_2),
                    reinterpret_cast<cufftComplex*>(d_cu_buffer_2),
                    CUFFT_INVERSE),
        "batched inverse FFT");

    launch_magnitude_squared_batched(
        d_cu_buffer_2,
        d_cu_buffer_magnitude,
        static_cast<int>(d_fft_size),
        static_cast<int>(d_fft_size_pow2),
        static_cast<int>(d_num_doppler_bins));

    const int local_size = 64;
    const int total = static_cast<int>(d_fft_size * d_num_doppler_bins);
    const int num_groups = (total + local_size - 1) / local_size;

    launch_argmax_magnitude(
        d_cu_buffer_magnitude,
        d_cu_buffer_argmax_mag,
        d_cu_buffer_argmax_bin,
        d_cu_buffer_argmax_idx,
        static_cast<int>(d_fft_size),
        static_cast<int>(d_num_doppler_bins),
        num_groups);

    cuda_check(cudaDeviceSynchronize(), "CUDA acquisition synchronize");

    std::vector<float> h_mag(num_groups);
    std::vector<int> h_bin(num_groups);
    std::vector<int> h_idx(num_groups);

    cuda_check(cudaMemcpy(
                   h_mag.data(),
                   d_cu_buffer_argmax_mag,
                   sizeof(float) * num_groups,
                   cudaMemcpyDeviceToHost),
        "copy argmax magnitudes");

    cuda_check(cudaMemcpy(
                   h_bin.data(),
                   d_cu_buffer_argmax_bin,
                   sizeof(int) * num_groups,
                   cudaMemcpyDeviceToHost),
        "copy argmax bins");

    cuda_check(cudaMemcpy(
                   h_idx.data(),
                   d_cu_buffer_argmax_idx,
                   sizeof(int) * num_groups,
                   cudaMemcpyDeviceToHost),
        "copy argmax indices");

    float best_mag = -1.0f;
    int best_bin = 0;
    int best_idx = 0;

    for (int i = 0; i < num_groups; i++)
        {
            if (h_mag[i] > best_mag)
                {
                    best_mag = h_mag[i];
                    best_bin = h_bin[i];
                    best_idx = h_idx[i];
                }
        }

    d_mag = best_mag / (fft_normalization_factor * fft_normalization_factor);

    doppler = d_acq_params.doppler_min +
              d_acq_params.doppler_step * best_bin;

    d_gnss_synchro->Acq_delay_samples =
        static_cast<double>(
            best_idx % static_cast<int32_t>(d_acq_params.samples_per_code));

    d_gnss_synchro->Acq_doppler_hz = static_cast<double>(doppler);
    d_gnss_synchro->Acq_samplestamp_samples = samplestamp;
    d_gnss_synchro->Acq_doppler_step = d_acq_params.doppler_step;

    d_test_statistics = d_mag / d_input_power;

    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    cuda_acq_count++;
    cuda_total_time += elapsed;

    if (!d_acq_params.bit_transition_flag)
        {
            if (d_test_statistics > d_acq_params.threshold)
                {
                    d_state = 2;
                }
            else if (d_well_count == d_max_dwells)
                {
                    d_state = 3;
                }
        }
    else
        {
            if (d_well_count == d_max_dwells)
                {
                    d_state = (d_test_statistics > d_acq_params.threshold) ? 2 : 3;
                }
        }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "CUDA acquisition attempt "
              << cuda_acq_count
              << " time: "
              << elapsed
              << " s, average: "
              << cuda_total_time / cuda_acq_count
              << " s\n";

    d_core_working = false;
}


int pcps_cuda_acquisition_cc::general_work(int noutput_items,
    gr_vector_int& ninput_items,
    gr_vector_const_void_star& input_items,
    gr_vector_void_star& output_items)
{
    int acquisition_message = -1;  // 0=STOP_CHANNEL 1=ACQ_SUCCEES 2=ACQ_FAIL
    switch (d_state)
        {
        case 0:
            {
                if (d_active)
                    {
                        d_gnss_synchro->Acq_delay_samples = 0.0;
                        d_gnss_synchro->Acq_doppler_hz = 0.0;
                        d_gnss_synchro->Acq_samplestamp_samples = 0ULL;
                        d_gnss_synchro->Acq_doppler_step = 0U;
                        d_well_count = 0;
                        d_mag = 0.0;
                        d_input_power = 0.0;
                        d_test_statistics = 0.0;
                        d_in_dwell_count = 0;
                        d_sample_counter_buffer.clear();

                        d_state = 1;
                    }

                d_sample_counter += static_cast<uint64_t>(d_fft_size) * ninput_items[0];

                break;
            }

        case 1:
            {
                if (d_in_dwell_count < d_max_dwells)
                    {
                        uint32_t num_dwells =
                            std::min(static_cast<int>(d_max_dwells - d_in_dwell_count), ninput_items[0]);

                        for (uint32_t i = 0; i < num_dwells; i++)
                            {
                                const auto* in = reinterpret_cast<const gr_complex*>(input_items[0]);
                                std::copy(in, in + d_fft_size, d_in_buffer[d_in_dwell_count++].data());
                                d_sample_counter += static_cast<uint64_t>(d_fft_size);
                                d_sample_counter_buffer.push_back(d_sample_counter);
                            }

                        if (ninput_items[0] > static_cast<int>(num_dwells))
                            {
                                d_sample_counter += static_cast<uint64_t>(d_fft_size * (ninput_items[0] - num_dwells));
                            }
                    }
                else
                    {
                        d_sample_counter += static_cast<uint64_t>(d_fft_size) * ninput_items[0];
                    }

                if ((d_well_count < d_in_dwell_count) && !d_core_working && d_state == 1)
                    {
                        d_core_working = true;

                        if (d_cuda == 0)
                            {
                                boost::thread(&pcps_cuda_acquisition_cc::acquisition_core_cuda, this);
                            }
                        else
                            {
                                boost::thread(&pcps_cuda_acquisition_cc::acquisition_core_volk, this);
                            }
                    }

                break;
            }

        case 2:
            {
                DLOG(INFO) << "positive acquisition";
                DLOG(INFO) << "satellite " << d_gnss_synchro->System << " " << d_gnss_synchro->PRN;
                DLOG(INFO) << "sample_stamp " << d_sample_counter;
                DLOG(INFO) << "test statistics value " << d_test_statistics;
                DLOG(INFO) << "test statistics threshold " << d_acq_params.threshold;
                DLOG(INFO) << "code phase " << d_gnss_synchro->Acq_delay_samples;
                DLOG(INFO) << "doppler " << d_gnss_synchro->Acq_doppler_hz;
                DLOG(INFO) << "magnitude " << d_mag;
                DLOG(INFO) << "input signal power " << d_input_power;

                d_active = false;
                d_state = 0;

                d_sample_counter += static_cast<uint64_t>(d_fft_size) * ninput_items[0];

                acquisition_message = 1;
                this->message_port_pub(pmt::mp("events"), pmt::from_long(acquisition_message));
                LOG(INFO) << "Successful acquisition in channel " << d_channel
                          << " for satellite " << d_gnss_synchro->System << " " << d_gnss_synchro->PRN;

                if (d_acq_params.enable_monitor_output)
                    {
                        auto** out = reinterpret_cast<Gnss_Synchro**>(&output_items[0]);
                        Gnss_Synchro current_synchro_data = Gnss_Synchro();
                        current_synchro_data = *d_gnss_synchro;
                        *out[0] = std::move(current_synchro_data);
                        noutput_items = 1;
                    }

                break;
            }

        case 3:
            {
                DLOG(INFO) << "negative acquisition";
                DLOG(INFO) << "satellite " << d_gnss_synchro->System << " " << d_gnss_synchro->PRN;
                DLOG(INFO) << "sample_stamp " << d_sample_counter;
                DLOG(INFO) << "test statistics value " << d_test_statistics;
                DLOG(INFO) << "test statistics threshold " << d_acq_params.threshold;
                DLOG(INFO) << "code phase " << d_gnss_synchro->Acq_delay_samples;
                DLOG(INFO) << "doppler " << d_gnss_synchro->Acq_doppler_hz;
                DLOG(INFO) << "magnitude " << d_mag;
                DLOG(INFO) << "input signal power " << d_input_power;

                d_active = false;
                d_state = 0;

                d_sample_counter += static_cast<uint64_t>(d_fft_size) * ninput_items[0];

                acquisition_message = 2;
                this->message_port_pub(pmt::mp("events"), pmt::from_long(acquisition_message));

                break;
            }
        }

    consume_each(ninput_items[0]);

    return noutput_items;
}
