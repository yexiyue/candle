#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml-vulkan-types.h" // pinned ggml's Vulkan-Hpp dispatch table, for untimed audit
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(bool ok, const char *msg) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}

constexpr int reps = 20;
static void enqueue(ggml_backend_t backend, ggml_cgraph *graph) {
    for (int i = 0; i < reps; ++i)
        check(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS, "async graph");
}

// Forward every call to the loader. Restore the table before collecting timings.
// Single-threaded benchmark, no keepalive or scheduler.
static void audit(ggml_backend_t backend, ggml_cgraph *graph) {
    auto &d = ggml_vk_default_dispatcher();
    static const auto dispatch = d.vkCmdDispatch;
    static const auto submit = d.vkQueueSubmit;
    static const auto status = d.vkGetFenceStatus;
    static const auto wait = d.vkWaitForFences;
    static int calls, submits, done, waits;
    calls = submits = done = waits = 0;
    d.vkCmdDispatch = [](VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
        if (++calls == 1) std::printf("grid=%ux%ux%u ", x, y, z);
        dispatch(cmd, x, y, z);
    };
    d.vkQueueSubmit = [](VkQueue q, uint32_t count, const VkSubmitInfo *info, VkFence f) {
        auto result = submit(q, count, info, f);
        if (count && result == VK_SUCCESS) ++submits;
        return result;
    };
    d.vkGetFenceStatus = [](VkDevice dev, VkFence f) {
        auto result = status(dev, f);
        if (result == VK_SUCCESS) ++done;
        return result;
    };
    d.vkWaitForFences = [](VkDevice dev, uint32_t n, const VkFence *f, VkBool32 all, uint64_t ns) {
        ++waits;
        return wait(dev, n, f, all, ns);
    };
    enqueue(backend, graph);
    const int early = done + waits;
    ggml_backend_synchronize(backend);
    d.vkCmdDispatch = dispatch;
    d.vkQueueSubmit = submit;
    d.vkGetFenceStatus = status;
    d.vkWaitForFences = wait;
    std::printf("audit vkCmdDispatch=%d nonempty_submit=%d early_wait_or_completion=%d fence_success=%d\n",
                calls, submits, early, done);
    check(calls == reps && submits > 0 && !early && done > 0, "Vulkan dispatch/fence audit");
}

static void run(ggml_backend_t backend, int m, int n, int k) {
    std::printf("M=%d N=%d K=%d ", m, n, k);
    auto *ctx = ggml_init({1024 * 1024, nullptr, true});
    check(ctx, "ggml_init");
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, m);
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
    auto *y = ggml_mul_mat(ctx, w, x); // ggml ne[0] is the fastest axis
    check(ggml_prec_set_acc(y, GGML_PREC_F32) && ggml_prec_get_acc(y) == GGML_PREC_F32, "F32 acc");
    check(y->type == GGML_TYPE_F32 && y->ne[0] == n && y->ne[1] == m, "Y layout");
    auto *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    check(ggml_graph_n_nodes(graph) == 1 && ggml_graph_node(graph, 0) == y, "single MUL_MAT");

    auto buft = ggml_backend_vk_buffer_type(0);
    check(buft && buft == ggml_backend_get_default_buffer_type(backend) &&
          ggml_backend_supports_buft(backend, buft) && !ggml_backend_buft_is_host(buft), "Vulkan device buffer type");
    auto buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    check(buf && ggml_backend_buffer_get_type(buf) == buft, "Vulkan allocation");
    for (auto *t : {x, w, y}) check(t->buffer == buf && ggml_is_contiguous(t), "resident contiguous tensor");
    check(ggml_backend_supports_op(backend, y), "unsupported Vulkan MUL_MAT");
    std::printf("buffer=%s W=F16 X=F16 acc=F32 Y=F32 ", ggml_backend_buffer_name(buf));
    std::vector<ggml_fp16_t> hx(m*k), hw(n*k);
    for (int i = 0; i < m*k; ++i) hx[i] = ggml_fp32_to_fp16(((i*7 + i/127)%97 - 48)/128.0f);
    for (int i = 0; i < n*k; ++i) hw[i] = ggml_fp32_to_fp16(((i*13 + i/101)%101 - 50)/128.0f);
    ggml_backend_tensor_set(x, hx.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(w, hw.data(), 0, ggml_nbytes(w));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "compile/warmup");
    audit(backend, graph);

    std::array<double, 7> ms;
    using Clock = std::chrono::steady_clock;
    for (auto &sample : ms) {
        auto start = Clock::now();
        enqueue(backend, graph);
        ggml_backend_synchronize(backend);
        sample = std::chrono::duration<double, std::milli>(Clock::now()-start).count()/reps;
    }
    std::printf("batches_ms_per_op");
    for (double sample : ms) std::printf(" %.7f", sample);
    std::puts("");
    std::sort(ms.begin(), ms.end());
    std::vector<float> hy(m*n);
    ggml_backend_tensor_get(y, hy.data(), 0, ggml_nbytes(y));
    float worst = 0;
    const int points[][2] = {{0,0},{m/2,n/2},{m-1,n-1},{0,n-1}};
    for (auto [r,c] : points) {
        float ref = 0;
        for (int j = 0; j < k; ++j)
            ref += ggml_fp16_to_fp32(hx[r*k+j])*ggml_fp16_to_fp32(hw[c*k+j]);
        float gpu = hy[r*n+c], err = std::abs(gpu-ref);
        std::printf("  (%d,%d) ref=%.9g gpu=%.9g abs=%.9g\n", r, c, ref, gpu, err);
        check(std::isfinite(err), "non-finite output");
        worst = std::max(worst, err);
    }
    std::printf("RESULT %d %d %d median_ms=%.7f max_abs=%.9g\n", m,n,k,ms[3],worst);
    check(worst <= 1e-4f, "sample mismatch");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    std::setbuf(stdout, nullptr);
    check(ggml_backend_vk_get_device_count() > 0, "no Vulkan GPU");
    auto backend = ggml_backend_vk_init(0);
    check(backend && ggml_backend_is_vk(backend), "Vulkan backend");
    auto dev = ggml_backend_get_device(backend);
    auto type = ggml_backend_dev_type(dev);
    auto desc = ggml_backend_dev_description(dev);
    std::printf("backend=%s device=%s\n", ggml_backend_name(backend), desc);
    check((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
          std::strstr(desc, "Apple M4 Pro"), "expected Apple M4 Pro Vulkan GPU");
    for (auto [m,n,k] : {std::array{1,1024,1024}, {22,2048,1024}, {126,6144,1024},
                         {126,1024,3072}, {126,8200,1024}}) run(backend,m,n,k);
    ggml_backend_free(backend);
}
