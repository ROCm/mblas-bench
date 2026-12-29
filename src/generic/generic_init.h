#pragma once

#include <complex>
#include <cstdint>
#include <iostream>
#include <random>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <string>
#include <cmath>
#include <omp.h>

#include "mblas_data_type.h"

namespace mblas_init_detail {
#ifdef MBLAS_TEST_SEED
int seed();  // Defined only in the host initialization test.
#else
inline int seed() { return std::random_device{}(); }
#endif
}  // namespace mblas_init_detail

// Throws if the OpenMP runtime that runs a parallel region is not the one answering
// omp_get_thread_num(). That happens when code compiled by one compiler is linked against
// another compiler's OpenMP runtime (for example clang code on libomp with omp_* bound to
// libgomp). Every thread then reports id 0, the per-thread generators get identical seeds,
// and the generated matrix is silently T copies of one block.
// Check with: readelf -d <lib> | grep NEEDED ; objdump -T <lib> | grep omp_get_thread_num
// This is `static inline`, not plain `inline`, on purpose: each translation unit must be
// tested with its own compiler's OpenMP lowering. A plain inline function would let the
// linker keep a single copy and test the wrong translation unit.
static inline void check_openmp_runtime() {
  static bool checked = false;  // once per translation unit
  if (checked) return;
  checked = true;
  long entered = 0;
  long id_sum = 0;
  #pragma omp parallel reduction(+ : entered, id_sum)
  {
    entered += 1;
    id_sum += omp_get_thread_num();
  }
  // With n threads the ids must be 0..n-1, so they sum to n*(n-1)/2.
  if (entered > 1 && id_sum != entered * (entered - 1) / 2) {
    throw std::runtime_error(
        "OpenMP runtime mismatch: a parallel region ran " + std::to_string(entered) +
        " threads but omp_get_thread_num() ids summed to " + std::to_string(id_sum) +
        " (expected " + std::to_string(entered * (entered - 1) / 2) +
        "). Two OpenMP runtimes (libgomp and libomp) are in use and the omp_* calls are bound "
        "to a different one than the runtime executing the parallel region. Random "
        "initialization would produce duplicated data, so this is treated as an error.");
  }
}

// Fills each buffer with packed device-format codes of an OCP E4M3, E5M2, E3M2,
// E2M3, or E2M1 type, every finite encoding equally likely. The buffers must be
// copied to the device without conversion. Throws for any other type.
void fill_host_uniform_native(const mblas_data_type &type, void **ptr_array, long x, long y, int batch,
                              long long stride, int flush_batch_count);

// Rand int gen
template <typename T>
inline T rand_int_gen(std::uniform_int_distribution<int> &idist,
                    std::mt19937 &gen, T &dummy) {
  return T(idist(gen));
}

template <typename T>
inline std::complex<T> rand_int_gen(std::uniform_int_distribution<int> &idist,
                             std::mt19937 &gen, std::complex<T> &dummy) {
  //return {T(idist(gen)), T(idist(gen))};
  return std::complex<T>(idist(gen), idist(gen));
}

template <typename T>
inline T rand_int_gen_negative(std::uniform_int_distribution<int> &idist,
                     std::mt19937 &gen, T &dummy) {
  return -T(idist(gen));
}

template <typename T>
inline std::complex<T> rand_int_gen_negative(std::uniform_int_distribution<int> &idist,
                              std::mt19937 &gen, std::complex<T> &dummy) {
  //return {-T(idist(gen)), -T(idist(gen))};
  return std::complex<T>(-idist(gen), -idist(gen));
}

template <typename T>
inline T normal_float_gen(std::normal_distribution<double> &ndist,
                        std::mt19937 &gen, T &dummy) {
  return T(ndist(gen));
}

template <typename T>
void fill_rand_host_blasgemm(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                          long long int stride, int flush_batch_count) {
  int a = 1;
  for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
    T *A = (T *)ptr_array[flush_idx];
    for (size_t i = 0; i < rows_A * cols_A * batch; i++) {
      A[i] = (T)rand() / (T)(RAND_MAX / a);
    }
  }
}

template <typename T>
void fill_rand_host_constant(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                            long long int stride, int flush_batch_count, float constant) {
  #pragma omp parallel for collapse(4)
  for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
    for (size_t i_batch = 0; i_batch < batch; i_batch++) {
      for (size_t j = 0; j < cols_A; ++j) {
        for (size_t i = 0; i < rows_A; ++i) {
          T *A = (T *)ptr_array[flush_idx];
          A[i + j * ld + i_batch * stride] = (T)(constant);
        }
      }
    }
  }
}

template <typename T>
void fill_rand_host_rand_int_alternating(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                           long long int stride, int flush_batch_count, bool alternating, int random_dev_seed) {
  check_openmp_runtime();
  #pragma omp parallel
  {
    std::seed_seq seed{random_dev_seed, omp_get_thread_num()};
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> uniform_dist(1, 10);
    T dummy;
    #pragma omp for collapse(4) 
    for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
      for (size_t i_batch = 0; i_batch < batch; i_batch++) {
        for (size_t j = 0; j < cols_A; ++j) {
          for (size_t i = 0; i < rows_A; ++i) {
            T *A = (T *)ptr_array[flush_idx];
            if ((!alternating) || (j % 2 ^ i % 2)) {
              A[i + j * ld + i_batch * stride] = rand_int_gen(uniform_dist, gen, dummy);
            } else {
              A[i + j * ld + i_batch * stride] = rand_int_gen_negative(uniform_dist, gen, dummy);
            }
          }
        }
      }
    }
  }
}

template <typename T>
void fill_rand_host_normal_float(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                             long long int stride, int flush_batch_count, float mean = 0.0f, float std_dev = 1.0f) {
  const int random_dev_seed = mblas_init_detail::seed();
  check_openmp_runtime();
  #pragma omp parallel
  {
    std::seed_seq seed{random_dev_seed, omp_get_thread_num()};
    std::mt19937 gen(seed);
    std::normal_distribution<T> normal_dist(mean, std_dev);
    #pragma omp for collapse(4) 
    for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
      for (size_t i_batch = 0; i_batch < batch; i_batch++) {
        for (size_t j = 0; j < cols_A; ++j) {
          for (size_t i = 0; i < rows_A; ++i) {
            T *A = (T *)ptr_array[flush_idx];
            A[i + j * ld + i_batch * stride] = normal_dist(gen);
          }
        }
      }
    }
  }
}

template <typename T>
void fill_rand_host_uniform(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                           long long int stride, int flush_batch_count, float min_val = 0.0f, float max_val = 1.0f) {
  const int random_dev_seed = mblas_init_detail::seed();
  check_openmp_runtime();
  #pragma omp parallel
  {
    std::seed_seq seed{random_dev_seed, omp_get_thread_num()};
    std::mt19937 gen(seed);
    std::uniform_real_distribution<T> uniform_dist(min_val, max_val);
    #pragma omp for collapse(4) 
    for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
      for (size_t i_batch = 0; i_batch < batch; i_batch++) {
        for (size_t j = 0; j < cols_A; ++j) {
          for (size_t i = 0; i < rows_A; ++i) {
            T *A = (T *)ptr_array[flush_idx];
            A[i + j * ld + i_batch * stride] = uniform_dist(gen);
          }
        }
      }
    }
  }
}

// Reference implementation of pow2_binomial, kept for validation. Not called.
template <typename T>
void fill_rand_host_pow2_binomial_reference(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                                            long long int stride, int flush_batch_count, int n = 10,
                                            int center = 0) {
  const int random_dev_seed = mblas_init_detail::seed();
  check_openmp_runtime();
  #pragma omp parallel
  {
    std::seed_seq seed{random_dev_seed, omp_get_thread_num()};
    std::mt19937 gen(seed);
    std::binomial_distribution<int> binomial_dist(2 * n + 1, 0.5);
    #pragma omp for collapse(4) 
    for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
      for (size_t i_batch = 0; i_batch < batch; i_batch++) {
        for (size_t j = 0; j < cols_A; ++j) {
          for (size_t i = 0; i < rows_A; ++i) {
            T *A = (T *)ptr_array[flush_idx];
            int binomial_value = binomial_dist(gen);
            int offset_value = binomial_value - (n + 1) + center;
            A[i + j * ld + i_batch * stride] = T(std::ldexp(T(1), offset_value));
          }
        }
      }
    }
  }
}

// Binomial(trials, 0.5) sample: the number of set bits in `trials` fair random bits.
// Exact, and much cheaper than std::binomial_distribution, which uses a
// log/exp rejection sampler when trials * p >= 8.
inline int binomial_half(std::mt19937 &gen, int trials) {
  int count = 0;
  for (; trials >= 32; trials -= 32) {
    count += __builtin_popcount(static_cast<uint32_t>(gen()));
  }
  if (trials > 0) {
    count += __builtin_popcount(static_cast<uint32_t>(gen()) & ((1u << trials) - 1u));
  }
  return count;
}

// Same distribution as fill_rand_host_pow2_binomial_reference, but samples with
// binomial_half and a lookup table of the 2n+2 possible values. For a given seed
// the random sequence differs from the reference.
template <typename T>
void fill_rand_host_pow2_binomial(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                                   long long int stride, int flush_batch_count, int n = 10, int center = 0) {
  const int trials = 2 * n + 1;
  if (trials < 0) {
    throw std::invalid_argument("Error: pow2_binomial requires n >= 0");
  }
  std::vector<T> pow2_values(trials + 1);
  for (int k = 0; k <= trials; k++) {
    pow2_values[k] = T(std::ldexp(T(1), k - (n + 1) + center));
  }
  const int random_dev_seed = mblas_init_detail::seed();
  check_openmp_runtime();
  #pragma omp parallel
  {
    std::seed_seq seed{random_dev_seed, omp_get_thread_num()};
    std::mt19937 gen(seed);
    #pragma omp for collapse(4) 
    for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
      for (size_t i_batch = 0; i_batch < batch; i_batch++) {
        for (size_t j = 0; j < cols_A; ++j) {
          for (size_t i = 0; i < rows_A; ++i) {
            T *A = (T *)ptr_array[flush_idx];
            A[i + j * ld + i_batch * stride] = pow2_values[binomial_half(gen, trials)];
          }
        }
      }
    }
  }
}

template <typename T>
void fill_rand_host_trig_float(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                           long long int stride, int flush_batch_count, bool isSin, float scaling) {
  const long long int matrix_size = rows_A * cols_A * batch;
  #pragma omp parallel
  {
    #pragma omp for collapse(4)
    for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
      for (size_t i_batch = 0; i_batch < batch; i_batch++) {
        for (size_t j = 0; j < cols_A; ++j) {
          // size_t offset = j * ld + i_batch * stride;
          for (size_t i = 0; i < rows_A; ++i) {
            T *A = (T *)ptr_array[flush_idx];
            // Add offset based on flush_idx to ensure different matrices for each rotating tensor
            long long int flush_offset = flush_idx * matrix_size;
            if (isSin) {
              A[i + j * ld + i_batch * stride] = T(scaling * sin(flush_offset + i + j * ld + i_batch * stride));
            } else {
              A[i + j * ld + i_batch * stride] = T(scaling * cos(flush_offset + i + j * ld + i_batch * stride));
            }
          }
        }
      }
    }
  }
}

// Draw a uniform value in [0, rows*cols) and store sin or cos of it.
// isSin selects sin for A and cos for B, the same split as trig_float.
// Each rotating copy uses an independent draw.
template <typename T>
void fill_rand_host_uniform_trig(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                                 long long int stride, int flush_batch_count,
                                 bool isSin) {
  const int random_dev_seed = mblas_init_detail::seed();
  const long long span = static_cast<long long>(rows_A) * static_cast<long long>(cols_A);
  check_openmp_runtime();
  #pragma omp parallel
  {
    std::seed_seq seed{random_dev_seed, omp_get_thread_num()};
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(0.0f, static_cast<float>(span));
    #pragma omp for collapse(4)
    for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
      for (size_t i_batch = 0; i_batch < batch; i_batch++) {
        for (size_t j = 0; j < cols_A; ++j) {
          for (size_t i = 0; i < rows_A; ++i) {
            T *A = (T *)ptr_array[flush_idx];
            T x = T(dist(gen));
            T val = isSin ? std::sin(x) : std::cos(x);
            A[i + j * ld + i_batch * stride] = val;
          }
        }
      }
    }
  }
}

template <typename T>
void fill_rand_host_csv(void **ptr_array, long rows_A, long cols_A, long ld, int batch,
                         long long int stride, int flush_batch_count, std::string filename) {
  std::ifstream file(filename);
  std::vector<std::vector<T>> result;

  for (std::string line; std::getline(file, line, '\n'); ) {
    result.push_back(std::vector<T>());
    std::istringstream ss(line);
    for (std::string field; std::getline(ss, field, ','); ) {
      result.back().push_back((T)std::stod(field));
    }
    if (result.back().empty()) {
      std::cout << "warning: empty row in csv file" << std::endl;
    }
  }
  if (result.empty()) {
    std::cout << "warning: csv file is empty" << std::endl;
  }

  size_t n_rows = result.size();
  for (int flush_idx = 0; flush_idx < flush_batch_count; flush_idx++) {
    T *A = (T *)ptr_array[flush_idx];
    for (size_t i_batch = 0; i_batch < batch; i_batch++) {
      for (size_t j = 0; j < cols_A; ++j) {
        size_t offset = j * ld + i_batch * stride;
        for (size_t i = 0; i < rows_A; ++i) {
          size_t n_cols = result[i % n_rows].size();
          A[i + offset] = result[i % n_rows][j % n_cols];
        }
      }
    }
  }
}


template <typename T>
struct initHost {
  void operator()(mblas_data_type type, std::string initialization, void **ptr_array, long rows_A, long cols_A,
                  long ld, int batch, long long int stride, int flush_batch_count,
                  bool control = false, float constant = 0.f, std::string filename = "");
};

// Generic helper function to detect and parse parameterized initialization patterns
template<typename... Args>
bool parse_parameterized_init(const std::string& initialization, 
                           const std::vector<std::string>& patterns,
                           Args&... default_and_output_params);

template <typename T>
void initHost<T>::operator()(mblas_data_type type, std::string initialization, void **ptr_array, long rows_A,
                             long cols_A, long ld, int batch,
                             long long int stride, int flush_batch_count, bool control,
                             float constant, std::string filename) {
  // Norm defaults
  float mean = 0.0;
  float std_dev = 1.0;
  // Uniform defaults
  float min_val = 0.0;
  float max_val = 1.0;
  // Pow2 binomial defaults
  int pow2_n = 10;
  int pow2_center = 0;
  
  if (initialization == "uniform_native") {
    fill_host_uniform_native(type, ptr_array, ld, cols_A, batch, stride, flush_batch_count);
  } else if (!filename.empty()) {
    fill_rand_host_csv<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count, filename);
  } else if (initialization == "rand_int") {
    fill_rand_host_rand_int_alternating<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count,
                                           control, mblas_init_detail::seed());
  } else if (initialization == "trig_float") {
    if constexpr (std::is_floating_point_v<T>) {
      fill_rand_host_trig_float<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count, control, constant);
    } else {
      std::string error_string = "Error: trig_float not supported for non-floating-point types";
      throw std::invalid_argument(error_string);
    }
  } else if (initialization == "uniform_trig") {
    if constexpr (std::is_floating_point_v<T>) {
      fill_rand_host_uniform_trig<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count, control);
    } else {
      std::string error_string = "Error: uniform_trig not supported for non-floating-point types";
      throw std::invalid_argument(error_string);
    }
  } else if (parse_parameterized_init(initialization, 
            {"normal_float", "norm_float", "norm_dist"}, mean, std_dev)) {
    // Can be "normal_float", "norm_float", or "norm_dist"
    if constexpr (std::is_floating_point_v<T>) {
      //std::cout << "mean: " << mean << " std_dev: " << std_dev << std::endl;
      fill_rand_host_normal_float<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count, mean, std_dev);
    } else {
      std::string error_string = "Error: normal distribution not supported for non-floating-point types";
      throw std::invalid_argument(error_string);
    }
  } else if (parse_parameterized_init(initialization, 
            {"uniform_dist", "uniform"}, min_val, max_val)) {
    // Can be "uniform_dist" or "uniform"
    if constexpr (std::is_floating_point_v<T>) {
      //std::cout << "min_val: " << min_val << " max_val: " << max_val << std::endl;
      fill_rand_host_uniform<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count, min_val, max_val);
    } else {
      std::string error_string = "Error: uniform distribution not supported for non-floating-point types";
      throw std::invalid_argument(error_string);
    }
  } else if (parse_parameterized_init(initialization, 
            {"pow2_binomial"}, pow2_n, pow2_center)) {
    if constexpr (std::is_floating_point_v<T>) {
      fill_rand_host_pow2_binomial<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count, pow2_n, pow2_center);
    } else {
      std::string error_string = "Error: pow2_binomial distribution not supported for non-floating-point types";
      throw std::invalid_argument(error_string);
    }
  } else if (initialization == "hpl") {
    // HPL initialization not yet implemented for rotating tensors
  } else if (initialization == "blasgemm") {
    fill_rand_host_blasgemm<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count);
  } else if (initialization == "constant") {
    fill_rand_host_constant<T>(ptr_array, rows_A, cols_A, ld, batch, stride, flush_batch_count, constant);
  } else {
    std::string error_string = "Error: \"" + initialization + "\" not supported";
    throw std::invalid_argument(error_string);
  }
}

// Helper function to parse a single parameter from string to the target type
template<typename T>
bool parse_parameter(const std::string& param_str, T& value) {
  try {
    if constexpr (std::is_same_v<T, float>) {
      value = std::stof(param_str);
    } else if constexpr (std::is_same_v<T, double>) {
      value = std::stod(param_str);
    } else if constexpr (std::is_same_v<T, int>) {
      value = std::stoi(param_str);
    } else if constexpr (std::is_same_v<T, long>) {
      value = std::stol(param_str);
    } else if constexpr (std::is_same_v<T, long long>) {
      value = std::stoll(param_str);
    } else {
      // For other types, try to use assignment from double
      value = static_cast<T>(std::stod(param_str));
    }
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// Generic helper function to detect and parse parameterized initialization patterns
template<typename... Args>
bool parse_parameterized_init(const std::string& initialization, 
                             const std::vector<std::string>& patterns,
                             Args&... default_and_output_params) {
  for (const auto& pattern : patterns) {
    if (initialization.find(pattern) == 0) {
      // Pattern found, now check for parameters
      if (initialization.length() > pattern.length() && initialization[pattern.length()] == '_') {
        // Parse additional parameters like "pattern_param1_param2_param3"
        std::string params = initialization.substr(pattern.length() + 1);
        std::istringstream ss(params);
        std::vector<std::string> param_strs;
        std::string param;
        
        // Split parameters by underscore
        while (std::getline(ss, param, '_')) {
          if (!param.empty()) {
            param_strs.push_back(param);
          }
        }
        
        // Parse parameters using fold expression (C++17)
        size_t index = 0;
        ((index < param_strs.size() ? parse_parameter(param_strs[index++], default_and_output_params) : false), ...);
      }
      // Pattern matched (with or without parameters)
      return true;
    }
  }
  return false;
}
