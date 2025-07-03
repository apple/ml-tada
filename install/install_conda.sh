#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
#!/usr/bin/env bash
set -eo pipefail

# 1) Configuration
INSTALL_DIR="${HOME}/miniconda3"
MINICONDA_SH="Miniconda3-latest-Linux-x86_64.sh"
DOWNLOAD_URL="https://repo.anaconda.com/miniconda/${MINICONDA_SH}"

# 2) Download the installer
if command -v wget &>/dev/null; then
  wget "${DOWNLOAD_URL}" -O "${MINICONDA_SH}"
elif command -v curl &>/dev/null; then
  curl -fsSL "${DOWNLOAD_URL}" -o "${MINICONDA_SH}"
else
  echo "Error: neither wget nor curl is available." >&2
  exit 1
fi

# 3) Run installer silently into $INSTALL_DIR
bash "${MINICONDA_SH}" -b -p "${INSTALL_DIR}"

# 4) Clean up installer
rm -f "${MINICONDA_SH}"

# 5) Initialize conda for this session
#    (for bash; if you use zsh, replace `bash` with `zsh`)
eval "$("${INSTALL_DIR}/bin/conda" shell.bash hook)"

# 6) Update conda itself
conda update -n base -y conda

# 7) Install Python 3.10 into base
conda install -n base -y python=3.10

echo "Miniconda installed in ${INSTALL_DIR} and Python 3.10 is now available."
echo "To activate conda in new shells, add this to your ~/.bashrc:"
echo '  export PATH="'"${INSTALL_DIR}"'/bin:$PATH"'