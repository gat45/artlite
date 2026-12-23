#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "shim_xrt/xclbin.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/experimental/xrt_xclbin.h"
#include "xrt/experimental/xrt_ini.h"

int main(int argc, char** argv) {
  try {
    xrtIniStringSet("Runtime.disable_residency_controller", "true");
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<uint8_t> pdi((std::istreambuf_iterator<char>(in)), {});
    std::printf("pdi=%zu\n", pdi.size()); std::fflush(stdout);
    std::vector<char> xb = shim_xdna::pdi_xclbin(pdi);
    std::printf("xclbin=%zu\n", xb.size()); std::fflush(stdout);
    { std::ofstream o(argv[2], std::ios::binary); o.write(xb.data(), xb.size()); }
    xrt::device dev(0);
    std::printf("device ok\n"); std::fflush(stdout);
    xrt::xclbin x(xb);
    std::printf("parsed\n"); std::fflush(stdout);
    auto uuid = dev.register_xclbin(x);
    std::printf("registered\n"); std::fflush(stdout);
    xrt::hw_context ctx(dev, uuid);
    std::printf("hw_context ok\n"); std::fflush(stdout);
  } catch (const std::exception& e) {
    std::printf("EXC: %s\n", e.what());
    return 1;
  }
  return 0;
}
