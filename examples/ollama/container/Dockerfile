# Ollama for ARM64 or x86-64 with the client of GVirtuS, on a machine without an NVIDIA GPU: a Mac with Docker, a board,
# a laptop. Nothing of NVIDIA is installed or needed here except what Ollama itself brings.
#
#     docker build -t gvirtus-ollama -f examples/ollama/container/Dockerfile \
#         --build-context cuda=CUDA_INCLUDE --build-context exports=EXPORTS .
#
# CUDA_INCLUDE is a copy of the headers of the toolkit, EXPORTS one of $GVIRTUS_HOME/share/gvirtus, both of the server.
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ make python3 pkg-config \
    libssl-dev liblog4cplus-dev ca-certificates curl zstd
ARG OLLAMA=0.40.26
ARG TARGETARCH
RUN mkdir /ollama && curl -fsSL \
    https://github.com/ollama/ollama/releases/download/v$OLLAMA/ollama-linux-$TARGETARCH.tar.zst | \
    tar --zstd -x -C /ollama --exclude='*cuda_v13*' --exclude='*cuda_jetpack*' --exclude='*vulkan*'
COPY --from=cuda . /cuda-include
COPY --from=exports . /exports
COPY CMakeLists.txt /src/
COPY cmake /src/cmake
COPY etc /src/etc
COPY include /src/include
COPY src /src/src
COPY plugins /src/plugins
COPY tools /src/tools
ENV GVIRTUS_HOME=/opt/gvirtus
RUN cmake -S /src -B /b -DGVIRTUS_FRONTEND_ONLY=ON -DGVIRTUS_BUILD_TESTS=OFF \
    -DGVIRTUS_CUDA_INCLUDE=/cuda-include -DGVIRTUS_CUDA_EXPORTS=/exports && \
    cmake --build /b -j 8 && cmake --install /b

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends liblog4cplus-2.0.5t64 libssl3t64 python3 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/gvirtus /opt/gvirtus
COPY --from=build /ollama /ollama
ENV GVIRTUS_HOME=/opt/gvirtus OLLAMA_LLM_LIBRARY=cuda_v12 OLLAMA_NO_CLOUD=1 OLLAMA_HOST=0.0.0.0:11434
CMD ["/opt/gvirtus/bin/gvirtus-run", "/ollama/bin/ollama", "serve"]
