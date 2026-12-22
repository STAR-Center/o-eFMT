# o-eFMT (Jiang, Li, Cao, Schwertfeger, IROS 2023): image_main built on Ubuntu 20.04, plus an ATE evaluation.
#
# Build:   docker build -t oefmt .
#
# Default demo: the two bundled simulated sequences (circle, 200 frames; analemma, 300 frames), CPU only:
#          docker run --rm oefmt
#
# With the authors' real flight as well (Table I). Download and unpack
# https://robotics.shanghaitech.edu.cn/static/datasets/eFMT/ShanghaiTech_Campus.zip (2.2 GB), then:
#          docker run --rm -v <data>/ShanghaiTech_Campus:/data/campus:ro oefmt
#
# Keep the trajectories (the folder must be writable by uid 1000):
#          docker run --rm -v <out>:/out -e OEFMT_OUT=/out oefmt
#
# Your own images, as in the README:
#          docker run --rm -v <data>:/data/mine:ro -v <out>:/out oefmt /opt/oefmt/build/image_main /data/mine /out

FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive

# Ubuntu 20.04 has OpenCV 4.2, the version the README asks for. spdlog is needed too, but the README does not list it.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake libceres-dev libeigen3-dev libfftw3-dev \
        libopencv-dev libspdlog-dev python3-numpy \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/oefmt
COPY CMakeLists.txt ./
COPY include include
COPY src src

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -- -j3

COPY dataset dataset
COPY docker docker

RUN useradd --create-home --uid 1000 demo
USER demo
WORKDIR /home/demo

CMD ["python3", "/opt/oefmt/docker/run_demo.py"]
