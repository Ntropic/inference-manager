#include "loop_adapter.hpp"
#include <iostream>
int main(int argc, char **argv) {
    std::string summary, error;
    if (argc != 2 || !basalt::kernels::loop_adapter_load(argv[1], 2, 0, 48, 2560, 4, summary, error)) {
        std::cerr << error << '\n';
        return 1;
    }
    const auto schedule = basalt::kernels::build_loop_schedule(48, 4, 0, 48);
    std::cout << summary << "\nvisits=" << schedule.size() << '\n';
    return schedule.size() != 64;
}
