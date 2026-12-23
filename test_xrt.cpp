#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_xclbin.h"
#include "xrt/experimental/xrt_ini.h"

int main(int argc, char** argv) {
  try {
    int rc = xrtIniStringSet("Runtime.disable_residency_controller", "true");
    std::printf("ini rc=%d\n", rc);
    std::fflush(stdout);
    xrt::device dev(0);
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(in)), {});
    std::printf("read %zu bytes\n", data.size());
    std::fflush(stdout);
    xrt::xclbin x(data);
    std::printf("parsed via vector\n");
    std::fflush(stdout);
    auto uuid = dev.register_xclbin(x);
    std::printf("registered\n");
    xrt::hw_context ctx(dev, uuid);
    std::printf("hw_context ok\n");
  } catch (const std::exception& e) {
    std::printf("EXC: %s\n", e.what());
    return 1;
  }
  return 0;
}
