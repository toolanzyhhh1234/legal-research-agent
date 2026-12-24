# Research sandboxes for the Bash agents: standard text tools, no network at run time.

# A1: bash and text tools only.
FROM debian:stable-slim AS base
RUN apt-get update \
    && apt-get install -y --no-install-recommends ripgrep less file bsdextrautils \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash researcher
USER researcher
WORKDIR /corpus
CMD ["tail", "-f", "/dev/null"]

# A3: base plus a `search` command (BM25). The command's code and the index are
# mounted read-only from the repository at run time (see compose-search.yaml).
FROM base AS search
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/* \
    && printf '#!/bin/sh\nexec python3 -m legal_agent.tools.search_cli "$@"\n' > /usr/local/bin/search \
    && chmod 755 /usr/local/bin/search
ENV PYTHONPATH=/opt/legal-research-agent/src PYTHONDONTWRITEBYTECODE=1
USER researcher

# Track C (US case law): search image plus a `cite` command (citation and case-name
# lookup in the CAP catalog, see legal_agent.tools.cite_cli and compose-us.yaml).
FROM search AS us
USER root
RUN printf '#!/bin/sh\nexec python3 -m legal_agent.tools.cite_cli "$@"\n' > /usr/local/bin/cite \
    && chmod 755 /usr/local/bin/cite
USER researcher
