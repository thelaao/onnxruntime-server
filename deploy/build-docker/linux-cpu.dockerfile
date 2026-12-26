FROM ubuntu:24.04 AS builder
ARG TARGETPLATFORM

RUN apt update && apt install -y curl wget unzip python3 git build-essential cmake pkg-config libboost-all-dev libssl-dev
RUN mkdir -p /app/source/onnxruntime-server

WORKDIR /app/source/onnxruntime-server
COPY deploy/build-docker/download-onnxruntime.sh deploy/build-docker/release-assets.sh deploy/build-docker/VERSION ./

RUN sed -i 's/\r$//' download-onnxruntime.sh release-assets.sh VERSION && \
    case ${TARGETPLATFORM} in \
         "linux/amd64")  ./download-onnxruntime.sh linux x64 ;; \
         "linux/arm64")  ./download-onnxruntime.sh linux aarch64 ;; \
    esac

# OpenVINO Execution Provider plugin (ONNX Runtime plugin EP). The prebuilt wheel bundles the
# plugin shared library plus the matching OpenVINO and TBB runtime libraries. It is x86_64 only;
# arm64 CPU images keep the plain CPU EP. Get the downloads cached independently of source edits.
ARG OPENVINO_EP_WHEEL_URL=https://files.pythonhosted.org/packages/d8/01/456c195870a76af4e035046042910b4974d52ea5a8fb268765eea14e1766/onnxruntime_ep_openvino-1.9.0-py3-none-manylinux_2_28_x86_64.whl
ARG OPENVINO_EP_WHEEL_SHA256=dc354a128868312a98bce8adf2540b8eb4c40190f307d55f2227d8979b28bc40
RUN mkdir -p /opt/openvino-ep && \
    case ${TARGETPLATFORM} in \
         "linux/amd64") \
             curl -fsSL -o /tmp/openvino-ep.whl "${OPENVINO_EP_WHEEL_URL}" && \
             echo "${OPENVINO_EP_WHEEL_SHA256}  /tmp/openvino-ep.whl" | sha256sum -c - && \
             unzip -q /tmp/openvino-ep.whl 'onnxruntime_ep_openvino/*' -d /tmp/openvino-ep && \
             cp -a /tmp/openvino-ep/onnxruntime_ep_openvino/. /opt/openvino-ep/ ;; \
         "linux/arm64") ;; \
    esac && \
    if [ -f /opt/openvino-ep/libonnxruntime_providers_openvino_plugin.so ]; then \
        cp -a /opt/openvino-ep/. /usr/local/onnxruntime/lib/; \
    fi

# Source last so source edits do not invalidate ORT/OpenVINO download layers.
COPY src/ /app/source/onnxruntime-server/
COPY cmake/ /app/source/onnxruntime-server/cmake/

ARG BUILD_JOBS=8
RUN cmake -DBoost_USE_STATIC_LIBS=ON -DOPENSSL_USE_STATIC_LIBS=ON -B build -S . -DCMAKE_BUILD_TYPE=Release
RUN cmake --build build --parallel ${BUILD_JOBS} --target onnxruntime_server_standalone
RUN cmake --install build --prefix /app/onnxruntime-server

# target
FROM ubuntu:24.04 AS target
COPY --from=builder /app/onnxruntime-server /app
COPY --from=builder /usr/local/onnxruntime /usr/local/onnxruntime

WORKDIR /app
RUN mkdir -p models logs certs

ENV ONNX_SERVER_CONFIG_PRIORITY=env
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/onnxruntime/lib
ENTRYPOINT ["/app/bin/onnxruntime_server", "--model-dir", "models", "--log-file", "logs/app.log", "--access-log-file", "logs/access.log", "--tcp-port", "6432", "--http-port", "80"]
