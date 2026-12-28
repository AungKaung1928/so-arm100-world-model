// Slice 6b: run the exported world model in C++ ONNX Runtime, one row per call, 1 thread.
// Checks every prediction against the PyTorch float64 reference and times each call.
// Usage: wm_infer <model.onnx> <ref.bin> ; prints one JSON line.
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 3) { std::fprintf(stderr, "usage: wm_infer model.onnx ref.bin\n"); return 2; }
  std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
  const size_t n = static_cast<size_t>(f.tellg()) / (18 * sizeof(float));
  std::vector<float> ref(n * 18);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float));

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "wm");
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(1);
  so.SetInterOpNumThreads(1);
  Ort::Session sess(env, argv[1], so);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const char* in_names[] = {"s", "a"};
  const char* out_names[] = {"s1"};
  const std::array<int64_t, 2> shape{1, 6};

  auto run = [&](size_t i, float* out) {
    std::array<Ort::Value, 2> in{
        Ort::Value::CreateTensor<float>(mem, &ref[i * 18], 6, shape.data(), 2),
        Ort::Value::CreateTensor<float>(mem, &ref[i * 18 + 6], 6, shape.data(), 2)};
    auto o = sess.Run(Ort::RunOptions{nullptr}, in_names, in.data(), 2, out_names, 1);
    std::copy_n(o[0].GetTensorData<float>(), 6, out);
  };

  float out[6];
  for (size_t i = 0; i < 100; ++i) run(i % n, out);  // warm-up
  double max_abs = 0.0;
  std::vector<double> us(n);
  for (size_t i = 0; i < n; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    run(i, out);
    us[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    for (int j = 0; j < 6; ++j) {
      const double d = std::fabs(double(out[j]) - ref[i * 18 + 12 + j]);
      max_abs = std::max(max_abs, std::isnan(d) ? INFINITY : d);  // std::max alone drops a NaN
    }
  }
  std::sort(us.begin(), us.end());
  std::printf("{\"rows\": %zu, \"max_abs_deg\": %.3g, \"p50_us\": %.1f, \"p99_us\": %.1f}\n", n, max_abs,
              us[n / 2], us[(n * 99) / 100]);
  return max_abs < 1e-3 ? 0 : 1;
}
