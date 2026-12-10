# Runs the (Windows) headless game under Wine next to the PPO trainer. Official Ubuntu packages + PyTorch CPU wheels only.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN dpkg --add-architecture i386 && apt-get update && \
    apt-get install -y --no-install-recommends wine wine32:i386 xvfb xauth python3 python3-venv python3-pip ca-certificates procps && \
    rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch numpy
# lupa (Lua 5.1 inside Python) runs the th123_ai scripts of train_ppo --script-com; it is not on the PyTorch index.
RUN /opt/venv/bin/pip install --no-cache-dir lupa
ENV PATH=/opt/venv/bin:$PATH WINEDEBUG=-all WINEPREFIX=/wineprefix DISPLAY=:99 PYTHONPATH=python
WORKDIR /soku-ai
