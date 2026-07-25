FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        iverilog \
        yosys \
        python3 \
        python3-venv \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /venv
ENV PATH="/venv/bin:${PATH}"
RUN /venv/bin/pip install --no-cache-dir pytest==8.3.4

WORKDIR /work
COPY . /work

# Default: run the verifier suite. Invoke the container with --network none for hermeticity.
CMD ["pytest", "-q", "tests/verifier/"]
