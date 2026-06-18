/*!
 * \file pcps_cuda_acquisition_cc.h
 * \brief This class implements a Parallel Code Phase Search Acquisition
 * using CUDA to offload acquisition functions to the GPU.
 */

#ifndef GNSS_SDR_PCPS_CUDA_ACQUISITION_CC_H
#define GNSS_SDR_PCPS_CUDA_ACQUISITION_CC_H

#include "acq_conf.h"
#include "acquisition_impl_interface.h"
#include "channel_fsm.h"
#include "gnss_block_interface.h"
#include "gnss_sdr_fft.h"
#include "gnss_synchro.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <gnuradio/block.h>
#include <gnuradio/gr_complex.h>

#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

/** \addtogroup Acquisition
 * \{ */
/** \addtogroup Acq_gnuradio_blocks
 * \{ */

class pcps_cuda_acquisition_cc;

using pcps_cuda_acquisition_cc_sptr = gnss_shared_ptr<pcps_cuda_acquisition_cc>;

pcps_cuda_acquisition_cc_sptr pcps_make_cuda_acquisition_cc(
    const Acq_Conf& conf,
    uint32_t max_dwells);

class pcps_cuda_acquisition_cc : public acquisition_impl_interface
{
public:
    ~pcps_cuda_acquisition_cc();

    inline void set_gnss_synchro(Gnss_Synchro* p_gnss_synchro) override
    {
        d_gnss_synchro = p_gnss_synchro;
    }

    inline uint32_t mag() const override
    {
        return d_mag;
    }

    void set_local_code(std::complex<float>* code) override;

    inline void set_active(bool active) override
    {
        if (!active)
            {
                d_state = 0;
            }

        d_active = active;
    }

    inline void set_channel(uint32_t channel) override
    {
        d_channel = channel;
    }

    inline void set_channel_fsm(std::weak_ptr<ChannelFsm> channel_fsm) override
    {
        d_channel_fsm = channel_fsm;
    }

    inline bool cuda_ready() const
    {
        return d_cuda == 0;
    }

    void acquisition_core_volk();

    void acquisition_core_cuda();

    int general_work(int noutput_items,
        gr_vector_int& ninput_items,
        gr_vector_const_void_star& input_items,
        gr_vector_void_star& output_items) override;

private:
    friend pcps_cuda_acquisition_cc_sptr
    pcps_make_cuda_acquisition_cc(const Acq_Conf& conf, uint32_t max_dwells);

    explicit pcps_cuda_acquisition_cc(const Acq_Conf& conf, uint32_t max_dwells);

    void calculate_magnitudes(gr_complex* fft_begin, int doppler_shift, int doppler_offset);

    int init_cuda_environment();

    // CUDA device buffers
    float2* d_cu_buffer_in;
    float2* d_cu_buffer_fft_codes;
    float2* d_cu_buffer_1;
    float2* d_cu_buffer_2;
    float* d_cu_buffer_magnitude;

    float* d_cu_buffer_argmax_mag;
    int* d_cu_buffer_argmax_bin;
    int* d_cu_buffer_argmax_idx;

    float2* d_cu_buffer_grid_doppler_wipeoffs;

    cufftHandle d_cu_fft_plan;
    int d_cu_fft_batch_size;

    std::string d_satellite_str;
    const Acq_Conf d_acq_params;

    std::ofstream d_dump_file;

    Gnss_Synchro* d_gnss_synchro;

    uint64_t d_sample_counter;

    int* d_max_doppler_indexs;

    float d_mag;
    float d_input_power;
    float d_test_statistics;

    int d_state;
    int d_cuda;

    uint32_t d_max_dwells;
    uint32_t d_well_count;
    const uint32_t d_fft_size;
    uint32_t d_fft_size_pow2;
    uint32_t d_num_doppler_bins;
    uint32_t d_code_phase;
    uint32_t d_channel;
    uint32_t d_in_dwell_count;

    bool d_active;
    bool d_core_working;

    std::weak_ptr<ChannelFsm> d_channel_fsm;

    // CPU fallback FFT path
    std::unique_ptr<gnss_fft_complex_fwd> d_fft_if;
    std::unique_ptr<gnss_fft_complex_rev> d_ifft;

    std::vector<std::vector<gr_complex>> d_grid_doppler_wipeoffs;
    std::vector<std::vector<gr_complex>> d_in_buffer;
    std::vector<gr_complex> d_fft_codes;
    std::vector<gr_complex> d_zero_vector;
    std::vector<uint64_t> d_sample_counter_buffer;
    std::vector<float> d_magnitude;
};

/** \} */
/** \} */

#endif  // GNSS_SDR_PCPS_CUDA_ACQUISITION_CC_H
EOF