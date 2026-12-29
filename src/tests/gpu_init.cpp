#include "generic_init.h"

#include <iostream>

#ifdef MBLAS_TEST_HIP
#include <hip/hip_runtime_api.h>
#define GPU(name) hip##name
#else
#include <cuda_runtime_api.h>
#define GPU(name) cuda##name
#endif

static bool check(GPU(Error_t) status, const char *operation) {
  if (status == GPU(Success)) return true;
  std::cerr << operation << ": " << GPU(GetErrorString)(status) << '\n';
  return false;
}

int main() {
  int count = 0;
  const auto status = GPU(GetDeviceCount)(&count);
  if (status == GPU(ErrorNoDevice) || status == GPU(ErrorInsufficientDriver) ||
      (status == GPU(Success) && count == 0)) {
    std::cout << "No GPU or compatible driver available\n";
    return 77;
  }
  if (!check(status, "device discovery")) return 1;

  constexpr float expected = 3.5f;
  float input[6]{};
  float output[6]{};
  void *buffers[] = {input};
  fill_rand_host_constant<float>(buffers, 2, 3, 2, 1, 6, 1, expected);

  void *device = nullptr;
  if (!check(GPU(Malloc)(&device, sizeof(input)), "allocation")) return 1;
  const bool copied =
      check(GPU(Memcpy)(device, input, sizeof(input), GPU(MemcpyHostToDevice)), "upload") &&
      check(GPU(Memcpy)(output, device, sizeof(output), GPU(MemcpyDeviceToHost)), "download");
  if (!check(GPU(Free)(device), "free") || !copied) return 1;

  for (float value : output) {
    if (value != expected) {
      std::cerr << "Expected " << expected << " after GPU round trip, got " << value << '\n';
      return 1;
    }
  }
  return 0;
}
