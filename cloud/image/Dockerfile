FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive NVIDIA_DRIVER_CAPABILITIES=all NVIDIA_VISIBLE_DEVICES=all
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils python3 python3-numpy \
    libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libegl1 libxkbcommon0 libsm6 libice6 libgomp1 libwayland-client0 libdecor-0-0 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/b.tar.xz https://mirrors.ocf.berkeley.edu/blender/release/Blender5.2/blender-5.2.6-linux-x64.tar.xz \
 && echo "cb46b4a3f2cb033e4a1813d024ca5b184bd8738194e5aca8e6d313cd8a4cde4e  /tmp/b.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/blender && tar -xJf /tmp/b.tar.xz -C /opt/blender --strip-components=1 && rm /tmp/b.tar.xz
COPY worker.py /opt/worker.py
ENTRYPOINT ["python3","/opt/worker.py"]
