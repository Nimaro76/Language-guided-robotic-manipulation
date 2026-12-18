# MuJoCo + NumPy + OpenCV + Gymnasium + PyTorch (CUDA) + Stable-Baselines3
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MUJOCO_GL=egl \
    NVIDIA_DRIVER_CAPABILITIES=all

# Python + system libs for MuJoCo rendering (GLFW/EGL/OSMesa) and OpenCV GUI
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv python3-dev \
        build-essential git wget ca-certificates sudo \
        libgl1 libglu1-mesa libegl1 libgles2 libosmesa6 libglfw3 \
        libglew2.2 libglvnd0 libglx0 mesa-utils \
        libglib2.0-0 libsm6 libxext6 libxrender1 libx11-6 \
        libxrandr2 libxinerama1 libxcursor1 libxi6 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Let NVIDIA's EGL be found for headless GPU rendering
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# Isolated Python virtual environment
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

RUN pip install --upgrade pip setuptools wheel

# PyTorch with CUDA 12.4
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Remaining Python packages
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Non-root user (UID/GID overridable at build time to match the host user)
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid $USER_GID $USERNAME && \
    useradd --uid $USER_UID --gid $USER_GID -m -s /bin/bash $USERNAME && \
    echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/$USERNAME && \
    chown -R $USER_UID:$USER_GID $VIRTUAL_ENV

USER $USERNAME
WORKDIR /workspace

CMD ["bash"]
