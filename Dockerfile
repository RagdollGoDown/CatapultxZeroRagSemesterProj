FROM ubuntu:22.04

# Passed with --build-arg from .env (see update-image-submit-job.sh)
ARG USER_NAME
ARG USER_ID
ARG GROUP_ID

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    openssh-client \
    pkg-config \
    sudo \
    tini \
    tmux \
    python-is-python3 \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -g ${GROUP_ID} ${USER_NAME} \
    && useradd -m -s /bin/bash -u ${USER_ID} -g ${GROUP_ID} ${USER_NAME} \
    && echo "${USER_NAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USER_NAME}

COPY --chmod=755 download-vs-code-server.sh /usr/local/bin/download-vs-code-server.sh

# Run as the target user: the script installs into that user's ~/.vscode-server
USER ${USER_NAME}
WORKDIR /home/${USER_NAME}
RUN download-vs-code-server.sh linux

# Pre-install extensions into ~/.vscode-server/extensions, which every server version shares
ARG VSCODE_EXTENSIONS="\
    ms-python.python \
    ms-python.vscode-pylance \
    ms-python.debugpy \
    ms-toolsai.jupyter \
    rust-lang.rust-analyzer \
    vadimcn.vscode-lldb \
    tamasfe.even-better-toml"
RUN ~/.vscode-server/bin/default_version/bin/code-server \
    $(printf -- '--install-extension %s ' ${VSCODE_EXTENSIONS})

# rust-src lets rust-analyzer index the standard library
RUN curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile default --component rust-src
ENV PATH="/home/${USER_NAME}/.cargo/bin:${PATH}"

ENV ZERORAG_ROOT="/mnt/nfs/home/${USER_NAME}/CatapultxZeroRagSemesterProj/src/third_party/ZeroRAG-System-Simulation-Andre"
ENV ZERORAG_SCRATCH_ROOT="/mnt/nfs/home/${USER_NAME}/ZeroRAG-data"

# $HOME is wiped on restart, so the conda env and model/pip caches live on the NFS volume
ENV HF_HOME="/mnt/nfs/home/${USER_NAME}/.cache/huggingface"
ENV PIP_CACHE_DIR="/mnt/nfs/home/${USER_NAME}/.cache/pip"
RUN echo '[ -f /mnt/nfs/home/$USER/miniforge3/bin/activate ] && source /mnt/nfs/home/$USER/miniforge3/bin/activate catazero' >> ~/.bashrc

# tini as PID 1 forwards stop signals and reaps leftover processes
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["sleep", "infinity"]
