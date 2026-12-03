#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

REQUIRED_UV="$(tr -d '[:space:]' < .uv-version)"

install_uv() {
    if ! command -v curl >/dev/null 2>&1; then
        printf 'Error: curl is required to install uv.\n' >&2
        exit 1
    fi
    printf 'Installing uv %s...\n' "$REQUIRED_UV"
    curl -LsSf "https://astral.sh/uv/${REQUIRED_UV}/install.sh" | sh
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
}

if ! command -v uv >/dev/null 2>&1; then
    install_uv
fi

CURRENT_UV="$(uv --version | awk '{print $2}')"
if [[ "$CURRENT_UV" != "$REQUIRED_UV" ]]; then
    printf 'Error: uv %s is required, but %s is active.\n' "$REQUIRED_UV" "$CURRENT_UV" >&2
    printf 'Install the pinned version, then rerun scripts/setup.sh.\n' >&2
    exit 1
fi

for command_name in git ffmpeg; do
    if ! command -v "$command_name" >/dev/null 2>&1; then
        printf 'Warning: %s is not installed; dataset/video stages will require it.\n' "$command_name" >&2
    fi
done

if ! command -v unar >/dev/null 2>&1 \
    && ! command -v unrar >/dev/null 2>&1 \
    && ! command -v 7z >/dev/null 2>&1 \
    && ! command -v bsdtar >/dev/null 2>&1; then
    printf 'Warning: no RAR extractor found; UCF101 download requires unar, unrar, 7z, or bsdtar.\n' >&2
fi

uv sync --extra dev --locked

# PyTorch wheels can install cuDNN without adding its pip directory to the
# dynamic loader path. Persist the confirmed path in venv activation on Linux.
if [[ "$(uname -s)" == "Linux" ]]; then
    SITE_PACKAGES="$(uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    CUDNN_LIB="${SITE_PACKAGES}/nvidia/cudnn/lib"
    ACTIVATE_SCRIPT="${ROOT_DIR}/.venv/bin/activate"
    if [[ -d "$CUDNN_LIB" ]] && ! grep -Fq '# rehab-motion CUDA libraries' "$ACTIVATE_SCRIPT"; then
        cat >> "$ACTIVATE_SCRIPT" <<EOF

# rehab-motion CUDA libraries
case ":\${LD_LIBRARY_PATH:-}:" in
    *:"${CUDNN_LIB}":*) ;;
    *) export LD_LIBRARY_PATH="${CUDNN_LIB}\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}" ;;
esac
EOF
        printf 'Added the pip cuDNN library path to .venv/bin/activate.\n'
    fi
fi

uv run pytest -q
uv run rehab-motion doctor "$@"
uv run rehab-motion init --project-root "$ROOT_DIR"

printf '\nEnvironment ready. Launch the artifact browser with:\n'
printf '  uv run streamlit run app/Home.py\n'
