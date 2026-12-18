#!/usr/bin/env bash
# Run the MuJoCo RL container with GPU, X11 display (for viewers / cv2.imshow),
# and the project directory mounted at /workspace.
#
# Usage:
#   ./run_docker.sh                 # interactive bash shell
#   ./run_docker.sh python train.py # run a command inside the container
#
# Build the image first:
#   docker build -t mujoco-rl:latest \
#     --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) .
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-mujoco-rl:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-mujoco-rl}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "Image '$IMAGE_NAME' not found. Build it first:" >&2
    echo "  docker build -t $IMAGE_NAME --build-arg USER_UID=\$(id -u) --build-arg USER_GID=\$(id -g) $PROJECT_DIR" >&2
    exit 1
fi

# GPU support if the NVIDIA runtime is available
GPU_ARGS=()
if command -v nvidia-smi >/dev/null 2>&1 && docker info 2>/dev/null | grep -qi nvidia; then
    GPU_ARGS=(--gpus all)
else
    echo "Warning: NVIDIA container runtime not detected; running on CPU." >&2
fi

# X11 forwarding for on-screen rendering (mujoco.viewer, cv2.imshow, human render mode)
X11_ARGS=()
if [[ -n "${DISPLAY:-}" ]]; then
    xhost +local:docker >/dev/null 2>&1 || true
    X11_ARGS=(
        -e DISPLAY="$DISPLAY"
        -e QT_X11_NO_MITSHM=1
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw
    )
    [[ -f "$HOME/.Xauthority" ]] && X11_ARGS+=(-e XAUTHORITY=/tmp/.Xauthority -v "$HOME/.Xauthority:/tmp/.Xauthority:ro")
    # With a display, GLFW gives an interactive window; otherwise default (EGL) is headless
    X11_ARGS+=(-e MUJOCO_GL="${MUJOCO_GL:-glfw}")
fi

# Default to an interactive shell
if [[ $# -eq 0 ]]; then
    set -- bash
fi

TTY_ARGS=(-i)
[[ -t 0 ]] && TTY_ARGS=(-it)

exec docker run --rm "${TTY_ARGS[@]}" \
    --name "$CONTAINER_NAME" \
    "${GPU_ARGS[@]}" \
    "${X11_ARGS[@]}" \
    --ipc=host \
    --network host \
    -v "$PROJECT_DIR":/workspace \
    -w /workspace \
    "$IMAGE_NAME" "$@"
