#!/usr/bin/env bash
# Download the OPA static binary into <repo>/bin/opa (no sudo, project-local). Owner: claude.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ver="${OPA_VERSION:-latest}"
url="https://openpolicyagent.org/downloads/${ver}/opa_linux_amd64_static"
echo "fetching $url"
curl -sSL -o "$here/opa" "$url"
chmod +x "$here/opa"
"$here/opa" version
