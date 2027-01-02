/**
 * Graphs that read and write memory of the program, and the same through the two interfaces. Prints what each
 * launch gives: the output must be the one of the native execution.
 *   g++ graph_host_memory.cpp -I$CUDA/include -L$CUDA/lib64 -lcudart -lcuda
 */
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define OK(call)                                                       \
    do {                                                               \
        const int e_ = static_cast<int>(call);                         \
        if (e_ != 0) printf("line %d: %s -> %d\n", __LINE__, #call, e_); \
    } while (0)

static const int N = 4096;
static long sum(const std::vector<int> &v) {
    long s = 0;
    for (const int x : v) s += x;
    return s;
}
static CUdeviceptr P(const void *p) { return reinterpret_cast<CUdeviceptr>(p); }
static void count(void *data) { ++*static_cast<int *>(data); }

struct Program {
    std::vector<int> in = std::vector<int>(N), out = std::vector<int>(N), other = std::vector<int>(N);
    CUcontext context;
    CUdeviceptr device, second;
    CUstream stream;
    int calls = 0;

    void fill(int k) {
        for (int i = 0; i < N; i++) in[i] = i % 7 + k, other[i] = i % 5 - k, out[i] = -1;
    }
    void run(const char *name, CUgraphExec exec, bool wait = true) {
        for (int k = 1; k < 4; k++) {
            fill(k);
            OK(cuGraphLaunch(exec, stream));
            if (wait) OK(cuStreamSynchronize(stream));
            printf("%s %d: %ld %d\n", name, k, sum(out), out[N - 1]);
        }
    }
    CUDA_MEMCPY3D copy(void *host, CUdeviceptr address, bool upload, bool unified = false) {
        CUDA_MEMCPY3D p{};
        p.WidthInBytes = N * 4, p.Height = p.Depth = 1;
        p.srcMemoryType = upload ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
        p.dstMemoryType = upload ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
        if (upload) p.srcHost = host, p.dstDevice = address;
        else p.dstHost = host, p.srcDevice = address;
        if (unified) {
            p.srcMemoryType = p.dstMemoryType = CU_MEMORYTYPE_UNIFIED;
            if (upload) p.srcDevice = P(host);
            else p.dstDevice = P(host);
        }
        return p;
    }

    void captured() {
        CUgraph graph;
        CUgraphExec exec;
        OK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
        OK(cuMemcpyHtoDAsync(device, in.data(), N * 4, stream));
        OK(cuMemcpyAsync(second, P(other.data()), N * 4, stream));
        CUDA_MEMCPY2D p{};  // rows of 100 numbers, inside both
        p.srcMemoryType = CU_MEMORYTYPE_HOST, p.srcHost = other.data(), p.srcPitch = 256 * 4, p.srcXInBytes = 16, p.srcY = 2;
        p.dstMemoryType = CU_MEMORYTYPE_DEVICE, p.dstDevice = device, p.dstPitch = 512 * 4, p.dstXInBytes = 32, p.dstY = 1;
        p.WidthInBytes = 400, p.Height = 5;
        OK(cuMemcpy2DAsync(&p, stream));
        OK(cuMemcpyDtoHAsync(out.data(), device, N * 4, stream));
        OK(cuMemcpyAsync(P(out.data()), second, 64, stream));
        OK(cuLaunchHostFunc(stream, count, &calls));
        OK(cuStreamEndCapture(stream, &graph));
        size_t nodes = 0;
        OK(cuGraphGetNodes(graph, nullptr, &nodes));
        printf("captured nodes %zu\n", nodes);
        std::vector<CUgraphNode> all(nodes);
        OK(cuGraphGetNodes(graph, all.data(), &nodes));
        for (const auto node : all) {
            CUgraphNodeType type;
            OK(cuGraphNodeGetType(node, &type));
            if (type != CU_GRAPH_NODE_TYPE_MEMCPY) continue;
            CUDA_MEMCPY3D q{};
            OK(cuGraphMemcpyNodeGetParams(node, &q));
            const auto known = [&](CUdeviceptr a, const void *h) {
                for (const auto *v : {&in, &out, &other})
                    if (a == P(v->data()) || h == v->data()) return true;
                return false;
            };
            printf("copy %zu x %zu x %zu: %s%s\n", q.WidthInBytes, q.Height, q.Depth,
                   known(q.srcDevice, q.srcHost) ? "from the host " : "", known(q.dstDevice, q.dstHost) ? "to the host" : "");
        }
        OK(cuGraphInstantiate(&exec, graph, 0));
        OK(cuGraphDestroy(graph));  // the executable graph still needs the memory
        run("captured", exec);
        printf("calls of a function: %d\n", calls);
        OK(cuGraphExecDestroy(exec));
    }

    void nodes() {
        CUgraph graph, clone, parent;
        CUgraphExec exec;
        CUgraphNode up, down, child;
        OK(cuGraphCreate(&graph, 0));
        CUDA_MEMCPY3D a = copy(in.data(), device, true), b = copy(out.data(), device, false, true);
        OK(cuGraphAddMemcpyNode(&up, graph, nullptr, 0, &a, context));
        OK(cuGraphAddMemcpyNode(&down, graph, &up, 1, &b, context));
        CUDA_MEMCPY3D q{};
        OK(cuGraphMemcpyNodeGetParams(up, &q));
        printf("the same address: %d\n", q.srcHost == in.data());
        OK(cuGraphInstantiate(&exec, graph, 0));
        run("nodes", exec);
        a = copy(other.data(), device, true);
        OK(cuGraphMemcpyNodeSetParams(up, &a));
        CUgraphExecUpdateResultInfo info{};
        run("unchanged", exec);
        printf("update %d", static_cast<int>(cuGraphExecUpdate(exec, graph, &info)));
        printf(" %d\n", static_cast<int>(info.result));
        run("updated", exec);
        OK(cuGraphExecDestroy(exec));

        OK(cuGraphClone(&clone, graph));
        OK(cuGraphCreate(&parent, 0));
        OK(cuGraphAddChildGraphNode(&child, parent, nullptr, 0, clone));
        OK(cuGraphDestroy(graph));
        OK(cuGraphDestroy(clone));
        OK(cuGraphInstantiate(&exec, parent, 0));
        run("child", exec);
        OK(cuGraphExecDestroy(exec));
        OK(cuGraphDestroy(parent));
    }

    void between_interfaces() {  // built by the runtime, launched by the driver
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cudaGraphNode_t up, down;
        void *const address = reinterpret_cast<void *>(device);
        OK(cudaGraphCreate(&graph, 0));
        OK(cudaGraphAddMemcpyNode1D(&up, graph, nullptr, 0, address, in.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_MEMCPY3D b = copy(out.data(), device, false);
        OK(cuGraphAddMemcpyNode(&down, graph, &up, 1, &b, context));
        OK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        run("mixed", exec);
        for (int k = 1; k < 3; k++) {
            fill(k);
            OK(cudaGraphLaunch(exec, stream));
            OK(cudaStreamSynchronize(stream));
            printf("runtime %d: %ld\n", k, sum(out));
        }
        cudaGraph_t outer;
        OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        printf("launched during a capture: %d\n", static_cast<int>(cudaGraphLaunch(exec, stream)));
        printf("end: %d\n", static_cast<int>(cudaStreamEndCapture(stream, &outer)));
        OK(cudaGraphExecDestroy(exec));
        OK(cudaGraphDestroy(graph));
    }

    void through_the_host() {
        CUgraph graph;
        CUgraphExec exec;
        CUgraphNode nodes[4];
        OK(cuGraphCreate(&graph, 0));
        const CUDA_MEMCPY3D list[] = {copy(in.data(), device, true), copy(other.data(), device, false),
                                      copy(other.data(), second, true), copy(out.data(), second, false)};
        for (int i = 0; i < 4; i++)
            OK(cuGraphAddMemcpyNode(&nodes[i], graph, i ? &nodes[i - 1] : nullptr, i != 0, &list[i], context));
        OK(cuGraphInstantiate(&exec, graph, 0));
        run("through the host", exec);
        OK(cuGraphExecDestroy(exec));
        OK(cuGraphDestroy(graph));
    }

    void pinned() {
        int *p;
        OK(cuMemHostAlloc(reinterpret_cast<void **>(&p), N * 4, 0));
        CUgraph graph;
        CUgraphExec exec;
        CUgraphNode up, down;
        OK(cuGraphCreate(&graph, 0));
        CUDA_MEMCPY3D a = copy(p, device, true), b = copy(out.data(), device, false);
        OK(cuGraphAddMemcpyNode(&up, graph, nullptr, 0, &a, context));
        OK(cuGraphAddMemcpyNode(&down, graph, &up, 1, &b, context));
        CUDA_MEMCPY3D q{};
        OK(cuGraphMemcpyNodeGetParams(up, &q));
        printf("the same pinned address: %d\n", q.srcHost == p);
        OK(cuGraphInstantiate(&exec, graph, 0));
        for (int k = 1; k < 4; k++) {
            for (int i = 0; i < N; i++) p[i] = i * k;
            OK(cuGraphLaunch(exec, stream));
            OK(cuStreamSynchronize(stream));
            printf("pinned %d: %ld\n", k, sum(out));
        }
        OK(cuGraphExecDestroy(exec));
        OK(cuGraphDestroy(graph));
        OK(cuMemFreeHost(p));
    }

#if CUDA_VERSION >= 13000
    void conditional() {  // the bodies of conditional nodes can only have pinned memory
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        int *from, *to;
        OK(cudaMallocHost(reinterpret_cast<void **>(&from), N * 4));
        OK(cudaMallocHost(reinterpret_cast<void **>(&to), N * 4));
        OK(cudaGraphCreate(&graph, 0));
        cudaGraphConditionalHandle handle;
        OK(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams p = {cudaGraphNodeTypeConditional};
        p.conditional.handle = handle, p.conditional.type = cudaGraphCondTypeIf, p.conditional.size = 1;
        cudaGraphNode_t node, up, down;
        OK(cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &p));
        const cudaGraph_t body = p.conditional.phGraph_out[0];
        void *const address = reinterpret_cast<void *>(device);
        OK(cudaGraphAddMemcpyNode1D(&up, body, nullptr, 0, address, from, N * 4, cudaMemcpyHostToDevice));
        OK(cudaGraphAddMemcpyNode1D(&down, body, &up, 1, to, address, N * 4, cudaMemcpyDeviceToHost));
        OK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        for (int k = 1; k < 4; k++) {
            for (int i = 0; i < N; i++) from[i] = i * k, to[i] = -1;
            OK(cudaGraphLaunch(exec, stream));
            OK(cudaStreamSynchronize(stream));
            long total = 0;
            for (int i = 0; i < N; i++) total += to[i];
            printf("conditional %d: %ld\n", k, total);
        }
        OK(cudaGraphExecDestroy(exec));
        OK(cudaGraphDestroy(graph));
        OK(cudaFreeHost(from));
        OK(cudaFreeHost(to));
    }
#endif

#if CUDA_VERSION >= 13050
    void batch(bool driver) {
        const size_t sizes[] = {N * 2, N * 2, 0, 128};
        size_t first[] = {N * 4, 0}, index = 0;
        CUgraph graph;
        CUgraphExec exec;
        CUgraphNode up, down;
        OK(cuGraphCreate(&graph, 0));
        CUdeviceptr to[] = {device, device + N * 2, device, second}, from[] = {P(in.data()), P(other.data()), P(in.data()), device};
        CUmemcpyAttributes attribute{};
        attribute.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
        const auto add = [&](CUgraphNode *node, CUgraphNode *after, CUdeviceptr *d, CUdeviceptr *s, size_t *n, size_t count) {
            if (driver) {
                CUgraphNodeParams p{};
                p.type = CU_GRAPH_NODE_TYPE_MEMCPY_BATCH;
                p.memcpyBatch.count = count, p.memcpyBatch.dsts = d, p.memcpyBatch.srcs = s, p.memcpyBatch.sizes = n;
                p.memcpyBatch.attrs = &attribute, p.memcpyBatch.attrsIdxs = &index, p.memcpyBatch.numAttrs = 1;
                p.memcpyBatch.ctx = context;
                return static_cast<int>(cuGraphAddNode(node, graph, after, nullptr, after != nullptr, &p));
            }
            cudaGraphNodeParams p = {cudaGraphNodeTypeMemcpyBatch};
            cudaMemcpyAttributes attribute{};
            attribute.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            p.memcpyBatch.count = count, p.memcpyBatch.dsts = reinterpret_cast<void **>(d);
            p.memcpyBatch.srcs = reinterpret_cast<void **>(s), p.memcpyBatch.sizes = n;
            p.memcpyBatch.attrs = &attribute, p.memcpyBatch.attrsIdxs = &index, p.memcpyBatch.numAttrs = 1;
            return static_cast<int>(cudaGraphAddNode(node, graph, after, nullptr, after != nullptr, &p));
        };
        const int added = add(&up, nullptr, to, from, const_cast<size_t *>(sizes), 4);
        printf("batch of 4: %d\n", added);
        if (added != 0) {
            OK(cuGraphDestroy(graph));
            return;
        }
        CUdeviceptr back = P(out.data()), start = device;
        printf("batch of 1: %d\n", add(&down, &up, &back, &start, first, 1));
        CUgraphNodeParams q{};
        OK(cuGraphNodeGetParams(up, &q));
        printf("type %d, %zu copies, %zu attributes:", static_cast<int>(q.type), q.memcpyBatch.count, q.memcpyBatch.numAttrs);
        for (size_t i = 0; i < q.memcpyBatch.count; i++)
            printf(" %d%d %zu", q.memcpyBatch.dsts[i] == to[i], q.memcpyBatch.srcs[i] == from[i], q.memcpyBatch.sizes[i]);
        printf(" order %d\n", q.memcpyBatch.numAttrs ? static_cast<int>(q.memcpyBatch.attrs[0].srcAccessOrder) : -1);
        cudaGraphNodeParams r = {cudaGraphNodeTypeEmpty};
        OK(cudaGraphNodeGetParams(up, &r));
        printf("for the runtime: type %d, %zu copies, source %d\n", static_cast<int>(r.type), r.memcpyBatch.count,
               r.memcpyBatch.srcs != nullptr && P(r.memcpyBatch.srcs[1]) == from[1]);
        OK(cuGraphInstantiate(&exec, graph, 0));
        run("batch", exec);
        from[1] = P(in.data());
        CUgraphNodeParams p{};
        p.type = CU_GRAPH_NODE_TYPE_MEMCPY_BATCH;
        p.memcpyBatch.count = 4, p.memcpyBatch.dsts = to, p.memcpyBatch.srcs = from;
        p.memcpyBatch.sizes = const_cast<size_t *>(sizes);
        p.memcpyBatch.attrs = &attribute, p.memcpyBatch.attrsIdxs = &index, p.memcpyBatch.numAttrs = 1;
        p.memcpyBatch.ctx = context;
        printf("changed: %d\n", static_cast<int>(cuGraphExecNodeSetParams(exec, up, &p)));
        run("batch", exec);
        OK(cuGraphExecDestroy(exec));
        OK(cuGraphDestroy(graph));
    }
#endif
};

int main() {
    Program p;
    OK(cudaSetDevice(0));
    void *q;
    OK(cudaMalloc(&q, 64));
    OK(cuCtxGetCurrent(&p.context));
    OK(cuMemAlloc(&p.device, N * 4));
    OK(cuMemAlloc(&p.second, N * 4));
    OK(cuMemsetD8(p.device, 0, N * 4));
    OK(cuStreamCreate(&p.stream, 0));
    p.captured();
    p.nodes();
    p.between_interfaces();
    p.through_the_host();
    p.pinned();
#if CUDA_VERSION >= 13000
    p.conditional();
#endif
#if CUDA_VERSION >= 13050
    p.batch(true);
    p.batch(false);
#endif
    puts("end");
}
