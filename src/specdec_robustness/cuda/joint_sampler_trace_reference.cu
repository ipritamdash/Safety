// Isolated diagnostic copies of FlashInfer 0.6.18 sampling.cuh, Apache-2.0.
// Copyright (c) 2024 FlashInfer team. Added trace stores are delimited for auditing.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <flashinfer/sampling.cuh>
namespace flashinfer { namespace sampling {
// NATIVE_COPY_BEGIN
template <uint32_t BLOCK_THREADS, BlockScanAlgorithm SCAN_ALGORITHM,
          BlockReduceAlgorithm REDUCE_ALGORITHM, uint32_t VEC_SIZE, bool DETERMINISTIC,
          typename DType, typename IdType>
__global__ FLASHINFER_SAMPLING_LAUNCH_BOUNDS(BLOCK_THREADS) void JointNativeCopyKernel(
    DType* probs, IdType* top_k_arr, float* top_p_arr, IdType* output, bool* valid, IdType* indices,
    IdType top_k_val, float top_p_val, uint32_t d, uint64_t* seed_arr, uint64_t seed_val,
    uint64_t* offset_arr, uint64_t offset_val) {
  const uint32_t batch_size = gridDim.x;
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;

  // Resolve seed/offset from tensor or scalar
  uint64_t philox_seed = seed_arr ? seed_arr[0] : seed_val;
  uint64_t philox_offset = offset_arr ? offset_arr[0] : offset_val;

  curandStatePhilox4_32_10_t state;
  curand_init(philox_seed, bx, philox_offset, &state);
  const uint32_t row_idx = indices == nullptr ? bx : indices[bx];
  const uint32_t k = top_k_arr == nullptr ? top_k_val : top_k_arr[row_idx];
  const float p = top_p_arr == nullptr ? top_p_val : top_p_arr[row_idx];

  extern __shared__ __align__(
      alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
      uint8_t smem_sampling[];
  auto& temp_storage =
      reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(
          smem_sampling);

  vec_t<float, VEC_SIZE> probs_vec;
  float aggregate;
  float q = 1;
  float low = 0, high = 1.f;
  int sampled_id;
  do {
    temp_storage.sampled_id = d;
    temp_storage.last_valid_id = -1;
    __syncthreads();
    float u = curand_uniform(&state) * q;
    aggregate = 0;
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
      probs_vec.fill(0);
      if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
        probs_vec.cast_load(probs + row_idx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
      }

      DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM,
                             DETERMINISTIC>(
          i, d, [&](float x) { return x > low; }, u, probs_vec, aggregate, &temp_storage);
      if (aggregate > u) {
        break;
      }
    }
    __syncthreads();
    sampled_id = temp_storage.sampled_id;
    if (sampled_id == d) {
      // NOTE(Zihao): this would happen when u is very close to 1
      // and the sum of probabilities is smaller than u
      // In this case, we use the last valid index as the sampled id
      sampled_id = temp_storage.last_valid_id;
      if (temp_storage.last_valid_id == -1) {
        if (tx == 0) {
          output[bx] = 0;
          valid[bx] = false;
        }
        return;
      }
    }
    // IEEE-754 arithmetic (no FTZ) for pivot computation.  See #769 / #774.
    float pivot_0 = probs[row_idx * d + sampled_id];
    float pivot_1 = ieee_mul(ieee_add(pivot_0, high), 0.5f);

    ValueCount<float> aggregate_gt_pivot_0{0, 0}, aggregate_gt_pivot_1{0, 0};
    ValueCount<float> threadlocal_aggregate_gt_pivot_0{0, 0};
    ValueCount<float> threadlocal_aggregate_gt_pivot_1{0, 0};
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
      probs_vec.fill(0);
      if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
        probs_vec.cast_load(probs + row_idx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
      }

      ValueCount<float> probs_gt_pivot_0[VEC_SIZE], probs_gt_pivot_1[VEC_SIZE];
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        probs_gt_pivot_0[j] = {
            (probs_vec[j] > pivot_0) ? probs_vec[j] : 0,
            (probs_vec[j] > pivot_0 && (i * BLOCK_THREADS + tx) * VEC_SIZE + j < d)};
        probs_gt_pivot_1[j] = {
            (probs_vec[j] > pivot_1) ? probs_vec[j] : 0,
            (probs_vec[j] > pivot_1 && (i * BLOCK_THREADS + tx) * VEC_SIZE + j < d)};
        threadlocal_aggregate_gt_pivot_0 += probs_gt_pivot_0[j];
        threadlocal_aggregate_gt_pivot_1 += probs_gt_pivot_1[j];
      }
    }
    aggregate_gt_pivot_0 +=
        BlockReduce<ValueCount<float>, BLOCK_THREADS>(temp_storage.block_prim.reduce_value_count)
            .Sum(threadlocal_aggregate_gt_pivot_0);
    if (tx == 0) {
      temp_storage.block_aggregate.pair = aggregate_gt_pivot_0;
    }
    __syncthreads();
    aggregate_gt_pivot_0 = temp_storage.block_aggregate.pair;

    aggregate_gt_pivot_1 +=
        BlockReduce<ValueCount<float>, BLOCK_THREADS>(temp_storage.block_prim.reduce_value_count)
            .Sum(threadlocal_aggregate_gt_pivot_1);
    if (tx == 0) {
      temp_storage.block_aggregate.pair = aggregate_gt_pivot_1;
    }
    __syncthreads();
    aggregate_gt_pivot_1 = temp_storage.block_aggregate.pair;
    if (aggregate_gt_pivot_0.count < k && aggregate_gt_pivot_0.value < p) {
      // case 1: pivot_0 accepted
      break;
    }
    if (aggregate_gt_pivot_1.count < k && aggregate_gt_pivot_1.value < p) {
      // case 2: pivot_0 rejected, pivot_1 accepted
      low = pivot_0;
      high = pivot_1;
      q = aggregate_gt_pivot_0.value;
    } else {
      // case 3: pivot_0 rejected, pivot_1 rejected
      low = pivot_1;
      q = aggregate_gt_pivot_1.value;
    }
  } while (low < high);
  __syncthreads();
  if (tx == 0) {
    output[bx] = sampled_id;
    valid[bx] = true;
  }
}
// NATIVE_COPY_END
// TRACED_COPY_BEGIN
template <uint32_t BLOCK_THREADS, BlockScanAlgorithm SCAN_ALGORITHM,
          BlockReduceAlgorithm REDUCE_ALGORITHM, uint32_t VEC_SIZE, bool DETERMINISTIC,
          typename DType, typename IdType>
__global__ FLASHINFER_SAMPLING_LAUNCH_BOUNDS(BLOCK_THREADS) void JointTracedKernel(
    DType* probs, IdType* top_k_arr, float* top_p_arr, IdType* output, bool* valid, IdType* indices,
    IdType top_k_val, float top_p_val, uint32_t d, uint64_t* seed_arr, uint64_t seed_val,
    uint64_t* offset_arr, uint64_t offset_val
/* TRACE_BEGIN */
, int64_t* trace, int64_t* summary, uint32_t capacity
/* TRACE_END */
) {
  const uint32_t batch_size = gridDim.x;
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;

  // Resolve seed/offset from tensor or scalar
  uint64_t philox_seed = seed_arr ? seed_arr[0] : seed_val;
  uint64_t philox_offset = offset_arr ? offset_arr[0] : offset_val;

  curandStatePhilox4_32_10_t state;
  curand_init(philox_seed, bx, philox_offset, &state);
  const uint32_t row_idx = indices == nullptr ? bx : indices[bx];
  const uint32_t k = top_k_arr == nullptr ? top_k_val : top_k_arr[row_idx];
  const float p = top_p_arr == nullptr ? top_p_val : top_p_arr[row_idx];

  extern __shared__ __align__(
      alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
      uint8_t smem_sampling[];
  auto& temp_storage =
      reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(
          smem_sampling);

  vec_t<float, VEC_SIZE> probs_vec;
  float aggregate;
  float q = 1;
  float low = 0, high = 1.f;
  int sampled_id;
/* TRACE_BEGIN */
  uint64_t trace_iteration = 0;
  uint32_t trace_branch = 0;
/* TRACE_END */
  do {
    temp_storage.sampled_id = d;
    temp_storage.last_valid_id = -1;
    __syncthreads();
    float u = curand_uniform(&state) * q;
/* TRACE_BEGIN */
    if (tx == 0 && trace_iteration < capacity) {
      auto r = trace + (uint64_t(bx) * capacity + trace_iteration) * 26;
      r[0] = trace_iteration; r[1] = row_idx; r[2] = k; r[3] = __float_as_uint(p);
      r[4] = __float_as_uint(q); r[5] = __float_as_uint(low); r[6] = __float_as_uint(high);
      r[7] = __float_as_uint(u);
    }
/* TRACE_END */
    aggregate = 0;
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
      probs_vec.fill(0);
      if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
        probs_vec.cast_load(probs + row_idx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
      }

      DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM,
                             DETERMINISTIC>(
          i, d, [&](float x) { return x > low; }, u, probs_vec, aggregate, &temp_storage);
      if (aggregate > u) {
        break;
      }
    }
    __syncthreads();
    sampled_id = temp_storage.sampled_id;
/* TRACE_BEGIN */
    if (tx == 0 && trace_iteration < capacity) {
      auto r = trace + (uint64_t(bx) * capacity + trace_iteration) * 26;
      r[8] = __float_as_uint(aggregate); r[9] = sampled_id;
      r[10] = temp_storage.last_valid_id; r[11] = sampled_id == d;
    }
/* TRACE_END */
    if (sampled_id == d) {
      // NOTE(Zihao): this would happen when u is very close to 1
      // and the sum of probabilities is smaller than u
      // In this case, we use the last valid index as the sampled id
      sampled_id = temp_storage.last_valid_id;
      if (temp_storage.last_valid_id == -1) {
        if (tx == 0) {
          output[bx] = 0;
          valid[bx] = false;
/* TRACE_BEGIN */
          if (trace_iteration < capacity) {
            auto r = trace + (uint64_t(bx) * capacity + trace_iteration) * 26;
            r[12] = sampled_id; r[25] = 0;
          }
          summary[bx * 3] = trace_iteration + 1;
          summary[bx * 3 + 1] = trace_iteration >= capacity;
          summary[bx * 3 + 2] = 3;
/* TRACE_END */
        }
        return;
      }
    }
    // IEEE-754 arithmetic (no FTZ) for pivot computation.  See #769 / #774.
    float pivot_0 = probs[row_idx * d + sampled_id];
    float pivot_1 = ieee_mul(ieee_add(pivot_0, high), 0.5f);
/* TRACE_BEGIN */
    if (tx == 0 && trace_iteration < capacity) {
      auto r = trace + (uint64_t(bx) * capacity + trace_iteration) * 26;
      r[12] = sampled_id; r[13] = __float_as_uint(pivot_0); r[14] = __float_as_uint(pivot_1);
      r[25] = 1;
    }
/* TRACE_END */

    ValueCount<float> aggregate_gt_pivot_0{0, 0}, aggregate_gt_pivot_1{0, 0};
    ValueCount<float> threadlocal_aggregate_gt_pivot_0{0, 0};
    ValueCount<float> threadlocal_aggregate_gt_pivot_1{0, 0};
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
      probs_vec.fill(0);
      if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
        probs_vec.cast_load(probs + row_idx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
      }

      ValueCount<float> probs_gt_pivot_0[VEC_SIZE], probs_gt_pivot_1[VEC_SIZE];
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        probs_gt_pivot_0[j] = {
            (probs_vec[j] > pivot_0) ? probs_vec[j] : 0,
            (probs_vec[j] > pivot_0 && (i * BLOCK_THREADS + tx) * VEC_SIZE + j < d)};
        probs_gt_pivot_1[j] = {
            (probs_vec[j] > pivot_1) ? probs_vec[j] : 0,
            (probs_vec[j] > pivot_1 && (i * BLOCK_THREADS + tx) * VEC_SIZE + j < d)};
        threadlocal_aggregate_gt_pivot_0 += probs_gt_pivot_0[j];
        threadlocal_aggregate_gt_pivot_1 += probs_gt_pivot_1[j];
      }
    }
    aggregate_gt_pivot_0 +=
        BlockReduce<ValueCount<float>, BLOCK_THREADS>(temp_storage.block_prim.reduce_value_count)
            .Sum(threadlocal_aggregate_gt_pivot_0);
    if (tx == 0) {
      temp_storage.block_aggregate.pair = aggregate_gt_pivot_0;
    }
    __syncthreads();
    aggregate_gt_pivot_0 = temp_storage.block_aggregate.pair;

    aggregate_gt_pivot_1 +=
        BlockReduce<ValueCount<float>, BLOCK_THREADS>(temp_storage.block_prim.reduce_value_count)
            .Sum(threadlocal_aggregate_gt_pivot_1);
    if (tx == 0) {
      temp_storage.block_aggregate.pair = aggregate_gt_pivot_1;
    }
    __syncthreads();
    aggregate_gt_pivot_1 = temp_storage.block_aggregate.pair;
/* TRACE_BEGIN */
    if (tx == 0 && trace_iteration < capacity) {
      auto r = trace + (uint64_t(bx) * capacity + trace_iteration) * 26;
      r[15] = __float_as_uint(aggregate_gt_pivot_0.value); r[16] = aggregate_gt_pivot_0.count;
      r[17] = __float_as_uint(aggregate_gt_pivot_1.value); r[18] = aggregate_gt_pivot_1.count;
      r[19] = aggregate_gt_pivot_0.count < k && aggregate_gt_pivot_0.value < p;
      r[20] = aggregate_gt_pivot_1.count < k && aggregate_gt_pivot_1.value < p;
    }
/* TRACE_END */
    if (aggregate_gt_pivot_0.count < k && aggregate_gt_pivot_0.value < p) {
      // case 1: pivot_0 accepted
/* TRACE_BEGIN */
      if (tx == 0) {
        if (trace_iteration < capacity) {
          auto r = trace + (uint64_t(bx) * capacity + trace_iteration) * 26;
          r[21] = 1; r[22] = __float_as_uint(q); r[23] = __float_as_uint(low);
          r[24] = __float_as_uint(high);
        }
        summary[bx * 3] = trace_iteration + 1;
        summary[bx * 3 + 1] = trace_iteration >= capacity;
        summary[bx * 3 + 2] = 1;
      }
/* TRACE_END */
      break;
    }
    if (aggregate_gt_pivot_1.count < k && aggregate_gt_pivot_1.value < p) {
      // case 2: pivot_0 rejected, pivot_1 accepted
/* TRACE_BEGIN */
      trace_branch = 2;
/* TRACE_END */
      low = pivot_0;
      high = pivot_1;
      q = aggregate_gt_pivot_0.value;
    } else {
      // case 3: pivot_0 rejected, pivot_1 rejected
/* TRACE_BEGIN */
      trace_branch = 3;
/* TRACE_END */
      low = pivot_1;
      q = aggregate_gt_pivot_1.value;
/* TRACE_BEGIN */

/* TRACE_END */
    }
/* TRACE_BEGIN */
    if (tx == 0) {
      if (trace_iteration < capacity) {
        auto r = trace + (uint64_t(bx) * capacity + trace_iteration) * 26;
        r[21] = trace_branch; r[22] = __float_as_uint(q); r[23] = __float_as_uint(low);
        r[24] = __float_as_uint(high);
      }
      summary[bx * 3] = trace_iteration + 1;
      summary[bx * 3 + 1] = trace_iteration >= capacity;
      summary[bx * 3 + 2] = low < high ? 0 : 2;
    }
    ++trace_iteration;
/* TRACE_END */
  } while (low < high);
  __syncthreads();
  if (tx == 0) {
    output[bx] = sampled_id;
    valid[bx] = true;
  }
}
// TRACED_COPY_END

} }
std::vector<torch::Tensor> joint_trace_cuda(torch::Tensor probs, int64_t k, double p,
 uint64_t seed, uint64_t offset, int64_t capacity, bool traced) {
 TORCH_CHECK(probs.is_cuda() && probs.scalar_type() == torch::kFloat32 &&
 probs.dim() == 2 && probs.is_contiguous(), "requires contiguous FP32 CUDA matrix");
 TORCH_CHECK(probs.size(0)>0 && probs.size(1)>0 && probs.size(1)<=INT_MAX &&
 k>0 && k<=INT_MAX && capacity>0 && capacity<=4096, "diagnostic size bounds");
 c10::cuda::CUDAGuard guard(probs.device());
 auto output=torch::empty({probs.size(0)},probs.options().dtype(torch::kInt32));
 auto valid=torch::empty({probs.size(0)},probs.options().dtype(torch::kBool));
 auto trace=torch::full({probs.size(0),capacity,26},-1,probs.options().dtype(torch::kInt64));
 auto summary=torch::zeros({probs.size(0),3},probs.options().dtype(torch::kInt64));
 uint32_t d=probs.size(1); int kval=k; float pval=p;
 uint32_t vec_size=std::gcd(16/sizeof(float),d);
 auto compute_capacity=flashinfer::GetCudaComputeCapability();
 auto stream=at::cuda::getCurrentCUDAStream(probs.get_device());
 DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity,BLOCK_THREADS,{
 DISPATCH_ALIGNED_VEC_SIZE(vec_size,VEC_SIZE,{
 using Storage=flashinfer::sampling::SamplingTempStorage<BLOCK_THREADS,
 flashinfer::sampling::SCAN_ALGO,flashinfer::sampling::REDUCE_ALGO>;
 if (traced) {
 auto kernel=flashinfer::sampling::JointTracedKernel<BLOCK_THREADS,
 flashinfer::sampling::SCAN_ALGO,flashinfer::sampling::REDUCE_ALGO,VEC_SIZE,true,float,int>;
 C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)));
 kernel<<<probs.size(0),BLOCK_THREADS,sizeof(Storage),stream.stream()>>>(
 probs.data_ptr<float>(),nullptr,nullptr,output.data_ptr<int>(),valid.data_ptr<bool>(),
 nullptr,kval,pval,d,nullptr,seed,nullptr,offset,trace.data_ptr<int64_t>(),
 summary.data_ptr<int64_t>(),capacity);
 } else {
 auto kernel=flashinfer::sampling::JointNativeCopyKernel<BLOCK_THREADS,
 flashinfer::sampling::SCAN_ALGO,flashinfer::sampling::REDUCE_ALGO,VEC_SIZE,true,float,int>;
 C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)));
 kernel<<<probs.size(0),BLOCK_THREADS,sizeof(Storage),stream.stream()>>>(
 probs.data_ptr<float>(),nullptr,nullptr,output.data_ptr<int>(),valid.data_ptr<bool>(),
 nullptr,kval,pval,d,nullptr,seed,nullptr,offset);
 }
 });});
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return {output,valid,trace,summary};
}

std::vector<int64_t> joint_trace_build_metadata() {
 int runtime, driver;
 C10_CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
 C10_CUDA_CHECK(cudaDriverGetVersion(&driver));
 return {CUB_VERSION,CUDART_VERSION,__CUDACC_VER_MAJOR__,__CUDACC_VER_MINOR__,
 __CUDACC_VER_BUILD__,runtime,driver};
}
