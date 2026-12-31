// Idle workers sleep and always wake up again.
//   g++ -std=c++17 -O2 -mavx2 -mfma -mf16c -DNC_IDLE_SPIN_MS=0 -I engine tests/cpu_idle.cpp engine/nc_cpu.cpp -o build/cpu_idle0 -lpthread   (every wait may sleep)
//   the same without -DNC_IDLE_SPIN_MS: the real 50 ms, with pauses around it
#include <chrono>
#include <cstdio>
#include <random>
#include <sys/resource.h>
#include "nc_cpu.hpp"
static double cpu_s() { rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec + r.ru_stime.tv_sec + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) * 1e-6; }
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const int n = 6; std::mt19937 rng(3); long bad = 0, calls = 0; double worst = 0;
    nc::CpuExperts cpu(n, {}); std::vector<long> hits(n * 64, 0);
    const std::function<void(int)> f = [&](int id) { ++hits[(size_t) id * 64]; };
    const double end = now_s() + 20;
    while (now_s() < end) {
        const int wait_us = nc::IDLE_SPIN_MS ? 49000 + (int) (rng() % 4000) : (int) (rng() % 30);   // right where the workers fall asleep
        if (nc::IDLE_SPIN_MS || calls % 3) std::this_thread::sleep_for(std::chrono::microseconds(wait_us));
        const double t = now_s(); cpu.run_fn(f); worst = std::max(worst, now_s() - t); ++calls;
        for (int i = 0; i < n; ++i) bad += hits[(size_t) i * 64] != calls;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const double c0 = cpu_s(), t0 = now_s(); std::this_thread::sleep_for(std::chrono::seconds(3));
    const double load = (cpu_s() - c0) / (now_s() - t0);
    std::printf("spin %d ms: %ld rounds, %ld wrong, slowest round %.2f ms, idle load %.3f cores\n", nc::IDLE_SPIN_MS, calls, bad, worst * 1e3, load);
    return bad || load > 0.05;
}
