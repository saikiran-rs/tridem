# Tridem in one image: both CPU builds of the engine and the server.
#   docker build -f docker/Dockerfile -t tridem .
# .github/workflows/image.yml publishes it for every release, so what it holds from others must come with its license.
# Both base images are named by their exact content (@sha256), so a build gets what was tested.  To update: change tag and checksum together
# (docker pull IMAGE:TAG prints it) and run the tests.
ARG CUDA=13.4.3-devel-ubuntu24.04@sha256:5626a7d0ecafe3e7c115a452f6b05f20f214f8509346196a7835b205dc5b7fd9
ARG PYTHON=3.13-slim-trixie@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534

FROM nvidia/cuda:${CUDA} AS build
ARG CUDA_ARCH=86
COPY engine /src/engine
# the two CPU builds share nothing, so they compile side by side
RUN cd /src/engine && (make CPU=avx512 CUDA_ARCH=${CUDA_ARCH} -j2 & a=$!; make CPU=avx2 CUDA_ARCH=${CUDA_ARCH} -j2 && wait $a) \
    && ls -la tridem-engine.avx512 tridem-engine.avx2

FROM python:${PYTHON}
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin tridem
COPY server/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --root-user-action ignore --require-hashes --only-binary :all: -r /tmp/requirements.txt && rm /tmp/requirements.txt
COPY --from=build /src/engine/tridem-engine.avx512 /src/engine/tridem-engine.avx2 /opt/tridem/engine/
COPY server/tridem_server /opt/tridem/server/tridem_server
COPY server/expert-profile.txt LICENSE NOTICE /opt/tridem/
# NVIDIA's license, with the notices of others in it, for the CUDA runtime and cuBLAS that are linked into the engine
COPY --from=build /usr/share/doc/libcublas-dev-13-4/copyright /opt/tridem/CUDA-LICENSE
# the only thing kept between runs: the lifetime token counts (a volume here keeps them)
RUN install -d -o tridem -g tridem /data
ENV PYTHONPATH=/opt/tridem/server PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER tridem
EXPOSE 8080
ENTRYPOINT ["python", "-m", "tridem_server", "--engine", "/opt/tridem/engine", "--expert-profile", "/opt/tridem/expert-profile.txt", "--totals-file", "/data/totals.json"]
