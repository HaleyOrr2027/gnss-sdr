/*!
 * \file pcps_opencl_acquisition_cc.cc
 * \brief This class implements a Parallel Code Phase Search Acquisition
 * using OpenCL to offload some functions to the GPU.
 *
 *  Acquisition strategy (Kay Borre book + CFAR threshold).
 *  <ol>
 *  <li> Compute the input signal power estimation
 *  <li> Doppler serial search loop
 *  <li> Perform the FFT-based circular convolution (parallel time search)
 *  <li> Record the maximum peak and the associated synchronization parameters
 *  <li> Compute the test statistics and compare to the threshold
 *  <li> Declare positive or negative acquisition using a message port
 *  </ol>
 *
 * Kay Borre book: K.Borre, D.M.Akos, N.Bertelsen, P.Rinder, and S.H.Jensen,
 * "A Software-Defined GPS and Galileo Receiver. A Single-Frequency
 * Approach", Birkhauser, 2007. pp 81-84
 *
 * \authors <ul>
 *          <li> Javier Arribas, 2011. jarribas(at)cttc.es
 *          <li> Luis Esteve, 2012. luis(at)epsilon-formacion.com
 *          <li> Marc Molina, 2013. marc.molina.pena@gmail.com
 *          </ul>
 *
 * -----------------------------------------------------------------------------
 *
 * GNSS-SDR is a Global Navigation Satellite System software-defined receiver.
 * This file is part of GNSS-SDR.
 *
 * Copyright (C) 2010-2020  (see AUTHORS file for a list of contributors)
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * -----------------------------------------------------------------------------
 */

#include "pcps_opencl_acquisition_cc.h"
#include "MATH_CONSTANTS.h"  // TWO_PI
#include "opencl/fft_base_kernels.h"
#include "opencl/fft_internal.h"
#include <gnuradio/io_signature.h>
#include <volk/volk.h>
#include <volk_gnsssdr/volk_gnsssdr.h>
#include <algorithm>
#include <array>
#include <exception>
#include <fstream>
#include <iostream>
#include <sstream>
#include <utility>
#include <chrono>
#include <iomanip> //lets you print clean decimal numbers

#if USE_GLOG_AND_GFLAGS
#include <glog/logging.h>
#else
#include <absl/log/log.h>
#endif

int opencl_acq_count = 0;
double opencl_total_time = 0.0;
bool opencl_printed_results = false;


pcps_opencl_acquisition_cc_sptr pcps_make_opencl_acquisition_cc(const Acq_Conf &conf, uint32_t max_dwells)
{
    return pcps_opencl_acquisition_cc_sptr(new pcps_opencl_acquisition_cc(conf, max_dwells));
}


pcps_opencl_acquisition_cc::pcps_opencl_acquisition_cc(const Acq_Conf &conf, uint32_t max_dwells)
    : acquisition_impl_interface("pcps_opencl_acquisition_cc",
          gr::io_signature::make(1, 1, static_cast<int>(sizeof(gr_complex) * conf.sampled_ms * conf.samples_per_ms)),
          gr::io_signature::make(0, 1, sizeof(Gnss_Synchro))),
      d_acq_params(conf),
      d_cl_fft_batch_size(1),
      d_sample_counter(0ULL),
      d_mag(0),
      d_input_power(0.0),
      d_state(0),
      d_max_dwells(max_dwells),
      d_well_count(0),
      d_fft_size(conf.sampled_ms * conf.samples_per_ms),
      d_fft_size_pow2(pow(2, ceil(log2(2 * d_fft_size)))),
      d_num_doppler_bins(0),
      d_in_dwell_count(0),
      d_active(false),
      d_core_working(false),
      d_in_buffer(d_max_dwells, std::vector<gr_complex>(d_fft_size)),
      d_magnitude(d_fft_size),
      d_fft_codes(d_fft_size_pow2),
      d_zero_vector(d_fft_size_pow2 - d_fft_size, 0.0)
{
    this->message_port_register_out(pmt::mp("events"));

    // Count the number of Doppler bins using the configured min/max range
    for (int doppler = d_acq_params.doppler_min;
        doppler <= d_acq_params.doppler_max;
        doppler += d_acq_params.doppler_step)
    {
        d_num_doppler_bins++;
    }

    d_cl_fft_batch_size = d_num_doppler_bins;
    d_magnitude.resize(d_fft_size * d_num_doppler_bins);
    d_opencl = init_opencl_environment("math_kernel.cl");

    if (d_opencl != 0)
        {
            // Direct FFT
            d_fft_if = gnss_fft_fwd_make_unique(d_fft_size);

            // Inverse FFT
            d_ifft = gnss_fft_rev_make_unique(d_fft_size);
        }

    // Create the carrier Doppler wipeoff signals
    d_grid_doppler_wipeoffs = std::vector<std::vector<gr_complex>>(d_num_doppler_bins, std::vector<gr_complex>(d_fft_size));
    if (d_opencl == 0)
        {
            d_cl_buffer_grid_doppler_wipeoffs = new cl::Buffer *[d_num_doppler_bins];
        }

    for (uint32_t doppler_index = 0; doppler_index < d_num_doppler_bins; doppler_index++)
        {
            int doppler = d_acq_params.doppler_min + d_acq_params.doppler_step * doppler_index;
            float phase_step_rad = static_cast<float>(TWO_PI) * doppler / static_cast<float>(d_acq_params.fs_in);
            std::array<float, 1> _phase{};
            volk_gnsssdr_s32f_sincos_32fc(d_grid_doppler_wipeoffs[doppler_index].data(), -phase_step_rad, _phase.data(), d_fft_size);

            if (d_opencl == 0)
                {
                    d_cl_buffer_grid_doppler_wipeoffs[doppler_index] =
                        new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE, sizeof(gr_complex) * d_fft_size);

                    d_cl_queue->enqueueWriteBuffer(*(d_cl_buffer_grid_doppler_wipeoffs[doppler_index]),
                        CL_TRUE, 0, sizeof(gr_complex) * d_fft_size,
                        d_grid_doppler_wipeoffs[doppler_index].data());

                    d_cl_queue->enqueueWriteBuffer(
                        *d_cl_buffer_grid_doppler_wipeoffs_batched,
                        CL_TRUE,
                        sizeof(gr_complex) * d_fft_size * doppler_index,
                        sizeof(gr_complex) * d_fft_size,
                        d_grid_doppler_wipeoffs[doppler_index].data());
                }
        }

    // zero padding for the entire batched FFT input buffer
    if (d_opencl == 0)
        {
            std::vector<gr_complex> zero_big(
                d_fft_size_pow2 * d_num_doppler_bins,
                gr_complex(0.0, 0.0));

            d_cl_queue->enqueueWriteBuffer(
                *d_cl_buffer_1,
                CL_TRUE,
                0,
                sizeof(gr_complex) * zero_big.size(),
                zero_big.data());
        }
}


pcps_opencl_acquisition_cc::~pcps_opencl_acquisition_cc()
{
    if (!opencl_printed_results && opencl_acq_count > 0)
        {
            opencl_printed_results = true;

            std::cout << std::fixed << std::setprecision(6);
            std::cout << "\nOPENCL ACQUISITION SPEED / BENCHMARK\n";
            std::cout << "Attempts: " << opencl_acq_count << "\n";
            std::cout << "Total time: " << opencl_total_time << " s\n";
            std::cout << "Average time: " << opencl_total_time / opencl_acq_count << " s\n";
        }
        
    if (d_opencl == 0)
        {
            delete d_cl_queue;
            delete d_cl_buffer_in;
            delete d_cl_buffer_1;
            delete d_cl_buffer_2;
            delete d_cl_buffer_magnitude;
            delete d_cl_buffer_argmax_mag;
            delete d_cl_buffer_argmax_bin;
            delete d_cl_buffer_argmax_idx;
            delete d_cl_buffer_fft_codes;
            delete d_cl_buffer_grid_doppler_wipeoffs_batched;

            if (d_num_doppler_bins > 0)
                {
                    delete[] d_cl_buffer_grid_doppler_wipeoffs;
                }

            clFFT_DestroyPlan(d_cl_fft_plan);
        }

    try
        {
            if (d_acq_params.dump)
                {
                    d_dump_file.close();
                }
        }
    catch (const std::ofstream::failure &e)
        {
            std::cerr << "Problem closing Acquisition dump file: " << d_acq_params.dump_filename << '\n';
        }
    catch (const std::exception &e)
        {
            std::cerr << e.what() << '\n';
        }
    
    
}


int pcps_opencl_acquisition_cc::init_opencl_environment(const std::string &kernel_filename)
{
    // get all platforms (drivers)
    std::vector<cl::Platform> all_platforms;
    cl::Platform::get(&all_platforms);

    if (all_platforms.empty())
        {
            std::cout << "No OpenCL platforms found. Check OpenCL installation!\n";
            return 1;
        }

    d_cl_platform = all_platforms[0];  // get default platform
    std::cout << "Using platform: " << d_cl_platform.getInfo<CL_PLATFORM_NAME>()
              << '\n';

    // get default GPU device of the default platform
    std::vector<cl::Device> gpu_devices;
    d_cl_platform.getDevices(CL_DEVICE_TYPE_GPU, &gpu_devices);

    if (gpu_devices.empty())
        {
            std::cout << "No GPU devices found. Check OpenCL installation!\n";
            return 2;
        }

    d_cl_device = gpu_devices[0];

    std::vector<cl::Device> device;
    device.push_back(d_cl_device);
    std::cout << "Using device: " << d_cl_device.getInfo<CL_DEVICE_NAME>() << '\n';

    cl::Context context(device);
    d_cl_context = context;

    // build the program from the source in the file
    std::ifstream kernel_file(kernel_filename, std::ifstream::in);
    std::string kernel_code(std::istreambuf_iterator<char>(kernel_file),
        (std::istreambuf_iterator<char>()));
    kernel_file.close();

    cl::Program::Sources sources;

    sources.push_back({kernel_code.c_str(), kernel_code.length()});

    cl::Program program(context, sources);
    if (program.build(device) != CL_SUCCESS)
        {
            std::cout << " Error building: "
                      << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device[0])
                      << '\n';
            return 3;
        }
    d_cl_program = program;
    d_kernel_mult_vectors = cl::Kernel(d_cl_program, "mult_vectors");
    d_kernel_mult_vectors_batched = cl::Kernel(d_cl_program, "mult_vectors_batched");
    d_kernel_magnitude_squared_offset = cl::Kernel(d_cl_program, "magnitude_squared_offset");
    d_kernel_argmax_magnitude = cl::Kernel(d_cl_program, "argmax_magnitude");
    d_kernel_mult_code_batched = cl::Kernel(d_cl_program, "mult_code_batched");
d_kernel_magnitude_squared_batched = cl::Kernel(d_cl_program, "magnitude_squared_batched");

    // create buffers on the device
    d_cl_buffer_in = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE, sizeof(gr_complex) * d_fft_size);
    d_cl_buffer_grid_doppler_wipeoffs_batched = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE, sizeof(gr_complex) * d_fft_size * d_num_doppler_bins);
    d_cl_buffer_fft_codes = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE, sizeof(gr_complex) * d_fft_size_pow2);
    d_cl_buffer_1 = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE, sizeof(gr_complex) * d_fft_size_pow2 * d_num_doppler_bins);
    d_cl_buffer_2 = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE, sizeof(gr_complex) * d_fft_size_pow2 * d_num_doppler_bins);
    d_cl_buffer_magnitude = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE, sizeof(float) * d_fft_size * d_num_doppler_bins);
    const int local_size = 64;
    const int total = d_fft_size * d_num_doppler_bins;
    const int num_groups = (total + local_size - 1) / local_size;

    d_cl_buffer_argmax_mag = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE,
        sizeof(float) * num_groups);

    d_cl_buffer_argmax_bin = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE,
        sizeof(int) * num_groups);

    d_cl_buffer_argmax_idx = new cl::Buffer(d_cl_context, CL_MEM_READ_WRITE,
        sizeof(int) * num_groups);

    // create queue to which we will push commands for the device.
    d_cl_queue = new cl::CommandQueue(d_cl_context, d_cl_device);

    // create FFT plan
    cl_int err;
    clFFT_Dim3 dim = {d_fft_size_pow2, 1, 1};

    d_cl_fft_plan = clFFT_CreatePlan(d_cl_context(), dim, clFFT_1D,
        clFFT_InterleavedComplexFormat, &err);

    

    if (err != 0)
        {
            delete d_cl_queue;
            delete d_cl_buffer_in;
            delete d_cl_buffer_1;
            delete d_cl_buffer_2;
            delete d_cl_buffer_magnitude;
            delete d_cl_buffer_fft_codes;

            std::cout << "Error creating OpenCL FFT plan.\n";
            return 4;
        }

    return 0;
}


void pcps_opencl_acquisition_cc::set_local_code(std::complex<float> *code)
{
    if (d_opencl == 0)
        {
            d_cl_queue->enqueueWriteBuffer(*d_cl_buffer_2, CL_TRUE, 0,
                sizeof(gr_complex) * d_fft_size, code);

            d_cl_queue->enqueueWriteBuffer(*d_cl_buffer_2, CL_TRUE, sizeof(gr_complex) * d_fft_size,
                sizeof(gr_complex) * (d_fft_size_pow2 - 2 * d_fft_size),
                d_zero_vector.data());

            d_cl_queue->enqueueWriteBuffer(*d_cl_buffer_2, CL_TRUE, sizeof(gr_complex) * (d_fft_size_pow2 - d_fft_size),
                sizeof(gr_complex) * d_fft_size, code);

            clFFT_ExecuteInterleaved((*d_cl_queue)(), d_cl_fft_plan, 1,
                clFFT_Forward, (*d_cl_buffer_2)(), (*d_cl_buffer_2)(),
                0, nullptr, nullptr);

            // Conjucate the local code
            cl::Kernel kernel = cl::Kernel(d_cl_program, "conj_vector");
            kernel.setArg(0, *d_cl_buffer_2);          // input
            kernel.setArg(1, *d_cl_buffer_fft_codes);  // output
            d_cl_queue->enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(d_fft_size_pow2), cl::NullRange);
        }
    else
        {
            std::copy(code, code + d_fft_size, d_fft_if->get_inbuf());

            d_fft_if->execute();  // We need the FFT of local code

            // Conjugate the local code
            volk_32fc_conjugate_32fc(d_fft_codes.data(), d_fft_if->get_outbuf(), d_fft_size);
        }
}


void pcps_opencl_acquisition_cc::acquisition_core_volk()
{
    // initialize acquisition algorithm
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

    // 1- Compute the input signal power estimation
    volk_32fc_magnitude_squared_32f(d_magnitude.data(), d_in_buffer[d_well_count].data(), d_fft_size);
    volk_32f_accumulator_s32f(&d_input_power, d_magnitude.data(), d_fft_size);
    d_input_power /= static_cast<float>(d_fft_size);

    auto start = std::chrono::steady_clock::now();

    // Batched Doppler wipeoff for all Doppler bins at once
    

    // 2- Doppler frequency search loop
    for (uint32_t doppler_index = 0; doppler_index < d_num_doppler_bins; doppler_index++)
        {
            // doppler search steps
            doppler = -d_acq_params.doppler_max + d_acq_params.doppler_step * doppler_index;

            volk_32fc_x2_multiply_32fc(d_fft_if->get_inbuf(), d_in_buffer[d_well_count].data(),
                d_grid_doppler_wipeoffs[doppler_index].data(), d_fft_size);

            // 3- Perform the FFT-based convolution  (parallel time search)
            // Compute the FFT of the carrier wiped--off incoming signal
            d_fft_if->execute();

            // Multiply carrier wiped--off, Fourier transformed incoming signal
            // with the local FFT'd code reference using SIMD operations with VOLK library
            volk_32fc_x2_multiply_32fc(d_ifft->get_inbuf(),
                d_fft_if->get_outbuf(), d_fft_codes.data(), d_fft_size);

            // compute the inverse FFT
            d_ifft->execute();

            // Search maximum
            volk_32fc_magnitude_squared_32f(d_magnitude.data(), d_ifft->get_outbuf(), d_fft_size);
            volk_gnsssdr_32f_index_max_32u(&indext, d_magnitude.data(), d_fft_size);

            // Normalize the maximum value to correct the scale factor introduced by FFTW
            magt = d_magnitude[indext] / (fft_normalization_factor * fft_normalization_factor);

            

            // 4- record the maximum peak and the associated synchronization parameters
            if (d_mag < magt)
                {
                    d_mag = magt;

                    // In case that d_bit_transition_flag = true, we compare the potentially
                    // new maximum test statistics (d_mag/d_input_power) with the value in
                    // d_test_statistics. When the second dwell is being processed, the value
                    // of d_mag/d_input_power could be lower than d_test_statistics (i.e,
                    // the maximum test statistics in the previous dwell is greater than
                    // current d_mag/d_input_power). Note that d_test_statistics is not
                    // restarted between consecutive dwells in multidwell operation.
                    if (d_test_statistics < (d_mag / d_input_power) || !d_acq_params.bit_transition_flag)
                        {
                            d_gnss_synchro->Acq_delay_samples = static_cast<double>(indext % static_cast<int32_t>(d_acq_params.samples_per_code));
                            d_gnss_synchro->Acq_doppler_hz = static_cast<double>(doppler);
                            d_gnss_synchro->Acq_samplestamp_samples = samplestamp;
                            d_gnss_synchro->Acq_doppler_step = d_acq_params.doppler_step;

                            // 5- Compute the test statistics and compare to the threshold
                            // d_test_statistics = 2 * d_fft_size * d_mag / d_input_power;
                            d_test_statistics = d_mag / d_input_power;
                        }
                }

            // Record results to file if required
            if (d_acq_params.dump)
                {
                    std::stringstream filename;
                    std::streamsize n = 2 * sizeof(float) * (d_fft_size);  // complex file write
                    filename.str("");
                    filename << "./test_statistics_" << d_gnss_synchro->System
                             << "_" << d_gnss_synchro->Signal[0] << d_gnss_synchro->Signal[1] << "_sat_"
                             << d_gnss_synchro->PRN << "_doppler_" << doppler << ".dat";
                    d_dump_file.open(filename.str().c_str(), std::ios::out | std::ios::binary);
                    d_dump_file.write(reinterpret_cast<char *>(d_ifft->get_outbuf()), n);  // write directly |abs(x)|^2 in this Doppler bin?
                    d_dump_file.close();
                }
        }

    if (!d_acq_params.bit_transition_flag)
        {
            if (d_test_statistics > d_acq_params.threshold)
                {
                    d_state = 2;  // Positive acquisition
                }
            else if (d_well_count == d_max_dwells)
                {
                    d_state = 3;  // Negative acquisition
                }
        }
    else
        {
            if (d_well_count == d_max_dwells)  // d_max_dwells = 2
                {
                    if (d_test_statistics > d_acq_params.threshold)
                        {
                            d_state = 2;  // Positive acquisition
                        }
                    else
                        {
                            d_state = 3;  // Negative acquisition
                        }
                }
        }

    d_core_working = false;
}


void pcps_opencl_acquisition_cc::acquisition_core_opencl()
{
    int doppler;
    float fft_normalization_factor = static_cast<float>(d_fft_size);
    uint32_t current_well = d_well_count;
    uint64_t samplestamp = d_sample_counter_buffer[current_well];

    d_input_power = 0.0;
    d_mag = 0.0;

    d_cl_queue->enqueueWriteBuffer(
        *d_cl_buffer_in,
        CL_TRUE,
        0,
        sizeof(gr_complex) * d_fft_size,
        d_in_buffer[current_well].data());

    d_well_count++;

    DLOG(INFO) << "Channel: " << d_channel
               << " , doing acquisition of satellite: "
               << d_gnss_synchro->System << " " << d_gnss_synchro->PRN
               << " , sample stamp: " << d_sample_counter
               << ", threshold: " << d_acq_params.threshold
               << ", doppler_max: " << d_acq_params.doppler_max
               << ", doppler_step: " << d_acq_params.doppler_step;

    // 1. Compute input power on CPU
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

    cl::Kernel kernel;

    // 2. Batched Doppler wipeoff
    kernel = d_kernel_mult_vectors_batched;
    kernel.setArg(0, *d_cl_buffer_in);
    kernel.setArg(1, *d_cl_buffer_grid_doppler_wipeoffs_batched);
    kernel.setArg(2, *d_cl_buffer_1);
    kernel.setArg(3, static_cast<int>(d_fft_size));
    kernel.setArg(4, static_cast<int>(d_fft_size_pow2));

    d_cl_queue->enqueueNDRangeKernel(
        kernel,
        cl::NullRange,
        cl::NDRange(d_fft_size, d_num_doppler_bins),
        cl::NullRange);

    // 3. Batched forward FFT
    clFFT_ExecuteInterleaved(
        (*d_cl_queue)(),
        d_cl_fft_plan,
        d_cl_fft_batch_size,
        clFFT_Forward,
        (*d_cl_buffer_1)(),
        (*d_cl_buffer_2)(),
        0,
        nullptr,
        nullptr);

    // 4. Batched multiply by FFT'd local code
    kernel = d_kernel_mult_code_batched;
    kernel.setArg(0, *d_cl_buffer_2);
    kernel.setArg(1, *d_cl_buffer_fft_codes);
    kernel.setArg(2, *d_cl_buffer_2);
    kernel.setArg(3, static_cast<int>(d_fft_size_pow2));

    d_cl_queue->enqueueNDRangeKernel(
        kernel,
        cl::NullRange,
        cl::NDRange(d_fft_size_pow2, d_num_doppler_bins),
        cl::NullRange);

    // 5. Batched inverse FFT
    clFFT_ExecuteInterleaved(
        (*d_cl_queue)(),
        d_cl_fft_plan,
        d_cl_fft_batch_size,
        clFFT_Inverse,
        (*d_cl_buffer_2)(),
        (*d_cl_buffer_2)(),
        0,
        nullptr,
        nullptr);

    // 6. Batched magnitude for all Doppler bins
    kernel = d_kernel_magnitude_squared_batched;
    kernel.setArg(0, *d_cl_buffer_2);
    kernel.setArg(1, *d_cl_buffer_magnitude);
    kernel.setArg(2, static_cast<int>(d_fft_size));
    kernel.setArg(3, static_cast<int>(d_fft_size_pow2));

    d_cl_queue->enqueueNDRangeKernel(
        kernel,
        cl::NullRange,
        cl::NDRange(d_fft_size, d_num_doppler_bins),
        cl::NullRange);

    // 7. GPU argmax over the full Doppler/code-phase grid
    const int local_size = 64;
    const int total = d_fft_size * d_num_doppler_bins;
    const int num_groups = (total + local_size - 1) / local_size;

    cl::Kernel k_argmax = d_kernel_argmax_magnitude;

    k_argmax.setArg(0, *d_cl_buffer_magnitude);
    k_argmax.setArg(1, *d_cl_buffer_argmax_mag);
    k_argmax.setArg(2, *d_cl_buffer_argmax_bin);
    k_argmax.setArg(3, *d_cl_buffer_argmax_idx);
    k_argmax.setArg(4, static_cast<int>(d_fft_size));
    k_argmax.setArg(5, static_cast<int>(d_num_doppler_bins));
    k_argmax.setArg(6, cl::Local(local_size * sizeof(float)));
    k_argmax.setArg(7, cl::Local(local_size * sizeof(int)));
    k_argmax.setArg(8, cl::Local(local_size * sizeof(int)));

    d_cl_queue->enqueueNDRangeKernel(
        k_argmax,
        cl::NullRange,
        cl::NDRange(num_groups * local_size),
        cl::NDRange(local_size));

    // 8. Read only the small argmax result arrays back to CPU
    std::vector<float> h_mag(num_groups);
    std::vector<int> h_bin(num_groups);
    std::vector<int> h_idx(num_groups);

    d_cl_queue->enqueueReadBuffer(
        *d_cl_buffer_argmax_mag,
        CL_TRUE,
        0,
        sizeof(float) * num_groups,
        h_mag.data());

    d_cl_queue->enqueueReadBuffer(
        *d_cl_buffer_argmax_bin,
        CL_TRUE,
        0,
        sizeof(int) * num_groups,
        h_bin.data());

    d_cl_queue->enqueueReadBuffer(
        *d_cl_buffer_argmax_idx,
        CL_TRUE,
        0,
        sizeof(int) * num_groups,
        h_idx.data());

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

    // 9. Convert best result into GNSS-SDR acquisition values
    d_mag = best_mag / (fft_normalization_factor * fft_normalization_factor);

    doppler = d_acq_params.doppler_min + d_acq_params.doppler_step * best_bin;

    d_gnss_synchro->Acq_delay_samples =
        static_cast<double>(
            best_idx % static_cast<int32_t>(d_acq_params.samples_per_code));

    d_gnss_synchro->Acq_doppler_hz =
        static_cast<double>(doppler);

    d_gnss_synchro->Acq_samplestamp_samples = samplestamp;
    d_gnss_synchro->Acq_doppler_step = d_acq_params.doppler_step;

    d_test_statistics = d_mag / d_input_power;

    d_cl_queue->finish();

    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    opencl_acq_count++;
    opencl_total_time += elapsed;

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
                    if (d_test_statistics > d_acq_params.threshold)
                        {
                            d_state = 2;
                        }
                    else
                        {
                            d_state = 3;
                        }
                }
        }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "OpenCL acquisition attempt "
              << opencl_acq_count
              << " time: "
              << elapsed
              << " s, average: "
              << opencl_total_time / opencl_acq_count
              << " s\n";

    d_core_working = false;
}


int pcps_opencl_acquisition_cc::general_work(int noutput_items,
    gr_vector_int &ninput_items, gr_vector_const_void_star &input_items,
    gr_vector_void_star &output_items)
{
    int acquisition_message = -1;  // 0=STOP_CHANNEL 1=ACQ_SUCCEES 2=ACQ_FAIL
    switch (d_state)
        {
        case 0:
            {
                if (d_active)
                    {
                        // restart acquisition variables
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

                d_sample_counter += static_cast<uint64_t>(d_fft_size) * ninput_items[0];  // sample counter

                break;
            }

        case 1:
            {
                if (d_in_dwell_count < d_max_dwells)
                    {
                        // Fill internal buffer with d_max_dwells signal blocks. This step ensures that
                        // consecutive signal blocks will be processed in multi-dwell operation. This is
                        // essential when d_bit_transition_flag = true.
                        uint32_t num_dwells = std::min(static_cast<int>(d_max_dwells - d_in_dwell_count), ninput_items[0]);
                        for (uint32_t i = 0; i < num_dwells; i++)
                            {
                                const auto *in = reinterpret_cast<const gr_complex *>(input_items[0]);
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
                        // We already have d_max_dwells consecutive blocks in the internal buffer,
                        // just skip input blocks.
                        d_sample_counter += static_cast<uint64_t>(d_fft_size) * ninput_items[0];
                    }

                // We create a new thread to process next block if the following
                // conditions are fulfilled:
                //   1. There are new blocks in d_in_buffer that have not been processed yet
                //      (d_well_count < d_in_dwell_count).
                //   2. No other acquisition_core thead is working (!d_core_working).
                //   3. d_state==1. We need to check again d_state because it can be modified at any
                //      moment by the external thread (may have changed since checked in the switch()).
                //      If the external thread has already declared positive (d_state=2) or negative
                //      (d_state=3) acquisition, we don't have to process next block!!
                if ((d_well_count < d_in_dwell_count) && !d_core_working && d_state == 1)
                    {
                        d_core_working = true;
                        if (d_opencl == 0)
                            {  // Use OpenCL implementation
                                boost::thread(&pcps_opencl_acquisition_cc::acquisition_core_opencl, this);
                            }
                        else
                            {  // Use Volk implementation
                                boost::thread(&pcps_opencl_acquisition_cc::acquisition_core_volk, this);
                            }
                    }

                break;
            }

        case 2:
            {
                // Declare positive acquisition using a message port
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

                d_sample_counter += static_cast<uint64_t>(d_fft_size) * ninput_items[0];  // sample counter

                acquisition_message = 1;
                this->message_port_pub(pmt::mp("events"), pmt::from_long(acquisition_message));
                LOG(INFO) << "Successful acquisition in channel " << d_channel
                          << " for satellite " << d_gnss_synchro->System << " " << d_gnss_synchro->PRN;

                // Copy and push current Gnss_Synchro to monitor queue
                if (d_acq_params.enable_monitor_output)
                    {
                        auto **out = reinterpret_cast<Gnss_Synchro **>(&output_items[0]);
                        Gnss_Synchro current_synchro_data = Gnss_Synchro();
                        current_synchro_data = *d_gnss_synchro;
                        *out[0] = std::move(current_synchro_data);
                        noutput_items = 1;  // Number of Gnss_Synchro objects produced
                    }

                break;
            }

        case 3:
            {
                // Declare negative acquisition using a message port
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

                d_sample_counter += static_cast<uint64_t>(d_fft_size) * ninput_items[0];  // sample counter

                acquisition_message = 2;
                this->message_port_pub(pmt::mp("events"), pmt::from_long(acquisition_message));

                break;
            }
        }

    consume_each(ninput_items[0]);

    return noutput_items;
}
