#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="1.15.5"
URL="https://github.com/qdrant/qdrant/releases/download/v${VERSION}/qdrant-x86_64-unknown-linux-musl.tar.gz"
ARCHIVE="${ROOT}/bin/qdrant-${VERSION}-x86_64-unknown-linux-musl.tar.gz"
TEMP="${ROOT}/bin/.qdrant-${VERSION}.tmp"

trap 'rm -f "${TEMP}"' EXIT
curl --fail --location --proto '=https' --tlsv1.2 --output "${ARCHIVE}" "${URL}"
tar -xOf "${ARCHIVE}" qdrant > "${TEMP}"
chmod 0755 "${TEMP}"
mv "${TEMP}" "${ROOT}/bin/qdrant"
printf 'installed qdrant %s from %s\n' "${VERSION}" "${URL}"
sha256sum "${ROOT}/bin/qdrant"
