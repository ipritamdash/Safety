// Experimental support diagnostic; adapted from FlashInfer sampling.cuh
// Apache-2.0, Copyright (c) 2024 FlashInfer team, lines 1272-1300.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <flashinfer/sampling.cuh>

using flashinfer::sampling::ValueCount;

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE>
__global__ void greater_kernel(const float* probs, const float* pivots, float* masses,
                               int* counts, uint32_t d) {
  const uint32_t tx = threadIdx.x;
  const float pivot = pivots[blockIdx.x];
  using Storage = flashinfer::sampling::SamplingTempStorage<
      BLOCK_THREADS, flashinfer::sampling::SCAN_ALGO, flashinfer::sampling::REDUCE_ALGO>;
  extern __shared__ __align__(alignof(Storage)) unsigned char smem[];
  auto& temp_storage = reinterpret_cast<Storage&>(smem);
  flashinfer::vec_t<float, VEC_SIZE> probs_vec;
  ValueCount<float> threadlocal{0, 0};
#pragma unroll 2
  for (uint32_t i = 0; i < flashinfer::ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    probs_vec.fill(0);
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
      probs_vec.cast_load(probs + (i * BLOCK_THREADS + tx) * VEC_SIZE);
    }
    ValueCount<float> probs_gt_pivot[VEC_SIZE];
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      probs_gt_pivot[j] = {
          (probs_vec[j] > pivot) ? probs_vec[j] : 0,
          (probs_vec[j] > pivot && (i * BLOCK_THREADS + tx) * VEC_SIZE + j < d)};
      threadlocal += probs_gt_pivot[j];
    }
  }
  ValueCount<float> aggregate{0, 0};
  aggregate += cub::BlockReduce<ValueCount<float>, BLOCK_THREADS>(
      temp_storage.block_prim.reduce_value_count).Sum(threadlocal);
  if (tx == 0) {
    masses[blockIdx.x] = aggregate.value;
    counts[blockIdx.x] = aggregate.count;
  }
}

std::vector<torch::Tensor> greater_value_counts_cuda(torch::Tensor probs, torch::Tensor pivots) {
  TORCH_CHECK(probs.is_cuda() && pivots.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(probs.scalar_type() == torch::kFloat32 && pivots.scalar_type() == torch::kFloat32,
              "FP32 tensors required");
  TORCH_CHECK(probs.dim() == 1 && pivots.dim() == 1 && probs.is_contiguous() &&
              pivots.is_contiguous() && probs.device() == pivots.device(), "invalid tensor layout");
  TORCH_CHECK(probs.numel() > 0 && probs.numel() <= INT_MAX && pivots.numel() <= 64,
              "diagnostic size limit");
  c10::cuda::CUDAGuard guard(probs.device());
  auto masses = torch::empty_like(pivots);
  auto counts = torch::empty(pivots.sizes(), pivots.options().dtype(torch::kInt32));
  if (pivots.numel() == 0) return {masses, counts};
  const uint32_t d = probs.numel();
  const uint32_t vec_size = std::gcd(16 / sizeof(float), d);
  auto compute_capacity = flashinfer::GetCudaComputeCapability();
  const auto stream = at::cuda::getCurrentCUDAStream(probs.get_device());
  DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
    DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
      using Storage = flashinfer::sampling::SamplingTempStorage<
          BLOCK_THREADS, flashinfer::sampling::SCAN_ALGO, flashinfer::sampling::REDUCE_ALGO>;
      auto kernel = greater_kernel<BLOCK_THREADS, VEC_SIZE>;
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         sizeof(Storage)));
      kernel<<<pivots.numel(), BLOCK_THREADS, sizeof(Storage), stream.stream()>>>(
          probs.data_ptr<float>(), pivots.data_ptr<float>(), masses.data_ptr<float>(),
          counts.data_ptr<int>(), d);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {masses, counts};
}

std::vector<int64_t> joint_support_build_metadata() {
  int runtime, driver;
  C10_CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  C10_CUDA_CHECK(cudaDriverGetVersion(&driver));
  return {CUB_VERSION, CUDART_VERSION, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__,
          __CUDACC_VER_BUILD__, runtime, driver};
}
