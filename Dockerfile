# ──────────────────────────────────────────────────────────────────────────────
# ORB-SLAM3  —  Docker image
# Base: Ubuntu 20.04 (Focal)
# Tested against the UZ-SLAMLab/ORB_SLAM3 master branch
# ──────────────────────────────────────────────────────────────────────────────
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# ── 1. System packages ──────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # build essentials
    build-essential \
    cmake \
    git \
    wget \
    curl \
    unzip \
    pkg-config \
    # C++11 / threading
    gcc \
    g++ \
    # Eigen3
    libeigen3-dev \
    # OpenCV dependencies
    libgtk-3-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    # Pangolin dependencies
    libgl1-mesa-dev \
    libglew-dev \
    libboost-dev \
    libboost-thread-dev \
    libboost-filesystem-dev \
    libboost-system-dev \
    # Python (for trajectory evaluation + Pangolin headers)
    python3 \
    python3-dev \
    python3-pip \
    python3-numpy \
    # virtual display (headless Pangolin)
    xvfb \
    # misc
    libssl-dev \
    libusb-1.0-0-dev \
    libudev-dev \
    ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# ── 2. OpenCV 4.4.0 (matches tested version in README) ─────────────────────
WORKDIR /opt
RUN wget -q https://github.com/opencv/opencv/archive/4.4.0.zip -O opencv.zip \
 && wget -q https://github.com/opencv/opencv_contrib/archive/4.4.0.zip -O opencv_contrib.zip \
 && unzip -q opencv.zip \
 && unzip -q opencv_contrib.zip \
 && mkdir -p opencv-4.4.0/build \
 && cd opencv-4.4.0/build \
 && cmake .. \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DOPENCV_EXTRA_MODULES_PATH=/opt/opencv_contrib-4.4.0/modules \
      -DBUILD_TESTS=OFF \
      -DBUILD_PERF_TESTS=OFF \
      -DBUILD_EXAMPLES=OFF \
      -DWITH_GTK=ON \
 && make -j$(nproc) \
 && make install \
 && ldconfig \
 && cd /opt && rm -rf opencv.zip opencv_contrib.zip opencv-4.4.0 opencv_contrib-4.4.0

# ── 3. Pangolin ─────────────────────────────────────────────────────────────
WORKDIR /opt
RUN git clone --depth 1 --branch v0.6 https://github.com/stevenlovegrove/Pangolin.git \
 && mkdir -p Pangolin/build \
 && cd Pangolin/build \
 && cmake .. \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_PANGOLIN_PYTHON=OFF \
      -DBUILD_EXAMPLES=OFF \
      -DBUILD_TESTS=OFF \
 && make -j$(nproc) \
 && make install \
 && ldconfig \
 && rm -rf /opt/Pangolin

# ── 4. Clone ORB-SLAM3 ──────────────────────────────────────────────────────
WORKDIR /ORB_SLAM3
RUN git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git /ORB_SLAM3

# ── 5. Build ORB-SLAM3 (Thirdparty + library + examples) ───────────────────
RUN chmod +x build.sh \
 && ./build.sh

# ── 6. Runtime directories for dataset / results ────────────────────────────
RUN mkdir -p /dataset /results

WORKDIR /ORB_SLAM3
CMD ["/bin/bash"]