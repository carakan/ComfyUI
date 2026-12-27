#!/bin/bash
# Migrate ComfyUI to Python 3.13.16 (asdf) + locally-built torch 2.14.1/torchvision 0.29.1.
# The existing py3.10 venv becomes venv-py310 (one-command rollback):
#     mv venv venv-py313 && mv venv-py310 venv
set -e
CF=/Volumes/Sdiffusion/python/ComfyUI
PB=~/pytorch-build
PY313=~/.asdf/installs/python/3.13.16/bin/python3.13

# 0. prerequisites
[ -x "$PY313" ] || { echo "asdf python 3.13.16 missing"; exit 1; }
TORCH_WH=$(ls $PB/pytorch/dist/torch-2.14.1-*cp313*.whl 2>/dev/null | head -1)
VISION_WH=$(ls $PB/vision-0.29.1/dist/torchvision-0.29*cp313*.whl 2>/dev/null | head -1)
[ -n "$TORCH_WH" ] || { echo "torch cp313 wheel missing"; exit 1; }
[ -n "$VISION_WH" ] || { echo "torchvision cp313 wheel missing"; exit 1; }
echo "wheels: $TORCH_WH / $VISION_WH"

cd "$CF"
./start_comfyui.sh stop || true
sleep 2

# 1. preserve old venv
if [ -d venv ] && [ ! -d venv-py310 ]; then mv venv venv-py310; fi
if [ ! -d venv ]; then
    "$PY313" -m venv venv
    echo "3.13.16" > .tool-versions-python-3.13.16   # asdf policy marker
    printf 'python %s\n' "3.13.16" > .tool-versions
fi
venv/bin/python --version

# 2. wheels FIRST: requirements.txt has unpinned `torch`/`torchvision`, and pip
#    cannot satisfy them from PyPI on macOS x86_64 (wheels stopped at 2.2/2.3).
venv/bin/pip install -q --upgrade pip setuptools wheel
venv/bin/pip install -q "$TORCH_WH" "$VISION_WH"

# 3. ComfyUI core requirements (torch/torchvision now satisfied by local wheels).
# comfy-angle ships arm64-only macOS wheels (no macos x86_64, no sdist) — it is
# optional (absent from the working py3.10 venv, nothing imports it), so filter
# it out rather than fail the whole install on this Intel Mac.
grep -v '^comfy-angle' requirements.txt > /tmp/comfy-req313.txt
venv/bin/pip install -q -r /tmp/comfy-req313.txt

# 4. custom node requirements
for f in custom_nodes/ComfyUI-Manager/requirements.txt \
         custom_nodes/ComfyUI-Impact-Pack/requirements.txt \
         custom_nodes/ComfyUI-Impact-Subpack/requirements.txt \
         custom_nodes/comfyui_controlnet_aux/requirements.txt \
         custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt; do
    [ -s "$f" ] && { echo "  + $f"; venv/bin/pip install -q -r "$f" || echo "    (FAILED: $f - inspect later)"; }
done

# 5. verify imports before launching
venv/bin/python - <<'PY'
import torch, torchvision
print('torch      :', torch.__version__, '| mps built:', torch.backends.mps.is_built())
assert torch.backends.mps.is_built(), 'MPS missing from build'
import comfy.cli_args  # noqa
print('comfy imports OK')
PY

# 6. launch + stats
./start_comfyui.sh
sleep 3
curl -s http://127.0.0.1:8188/system_stats | venv/bin/python -c "
import json,sys
s=json.load(sys.stdin)
print('server comfyui:', s['system'].get('comfyui_version'))
print('device        :', s['devices'][0]['name'])"
echo "MIGRATION_DONE"
