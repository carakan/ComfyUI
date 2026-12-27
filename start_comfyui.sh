#!/bin/bash
# ComfyUI launcher — runs the ComfyUI in THIS directory (its own folder) using
# the local venv: torch 2.14.1 (custom MPS build, see
# ~/Dropbox/StableDifussion/training/docs/comfyui-pytorch214-py313-macos.md),
# Python 3.13, on the AMD RX 6800 XT over MPS. This is the operational script.
#
# Usage (run it from anywhere; it always launches this directory's ComfyUI):
#   ./start_comfyui.sh              start on MPS (default)
#   ./start_comfyui.sh start        same as above
#   ./start_comfyui.sh --cpu        start CPU-only (troubleshooting)
#   ./start_comfyui.sh stop         stop the server + any strays
#   ./start_comfyui.sh status       show server/device state
#
# NOTE: no flags here are resolution-safe for 1024px renders. See the CHANGELOG
# below before changing them.
#
# MPS is selected automatically by comfy/model_management.get_torch_device()
# as long as --cpu is not passed. Because the GPU is discrete (non-unified
# memory), the custom torch build is REQUIRED for MPS at all; a stock wheel
# refuses to initialize MPS on this machine.
#
# ---------------------------------------------------------------------------
# CHANGELOG for the args passed to main.py. Newest last. Read this before
# adding, removing or reordering any flag; every line records WHY it exists and
# what breaks without it.
#
# 2026-10-06  (before this changelog existed)
#   --cpu-vae          ADDED then REMOVED, same day. VAE forced to CPU because
#                      conv3d in comfy/ldm/wan/vae.py hit a Metal shader-compile
#                      failure on MPS. Now obsolete: CausalConv3d._conv_forward
#                      decomposes conv3d into conv2d/conv1d on MPS, so the VAE
#                      runs on MPS. Encoding was the slow part; a CPU VAE encode
#                      ran past 41 min without finishing.
#   --bf16-vae         ADDED then REMOVED, same day. Forced VAE to bf16 because
#                      fp32 VAE decode corrupted bf16 latents during the Qwen
#                      debugging. Only needed for Qwen-Image-Edit-2511; SD15/SDXL
#                      are fine on the fp32 default.
#   --fp16-vae         TESTED, REJECTED, never shipped. Produces black images on
#                      this GPU. Do not add.
#   (no attention flag) ACTIVE for ~2 weeks. ComfyUI default sub_quad, whose
#                      block chunking keeps each allocation under Metal's ~3.5GiB
#                      single-buffer limit.
#
# 2026-10-06  (current, SD15 + SDXL only)
#   --use-pytorch-cross-attention   ADDED, then REVERTED same day. It broke
#                      SD15/SDXL entirely: attention_pytorch calls
#                      F.scaled_dot_product_attention, whose Metal shader fails
#                      to compile on this torch build for 64-dim heads
#                      ("SC compilation failure / undefined label"). Measured on
#                      MPS: head_dim 40 OK, 160 OK, 64 FAILS, 80 FAILS. SD15 and
#                      SDXL both use 64-dim heads. The old "2.0s vs 22.1s per
#                      step" note was measured at head_dim 40, which is not what
#                      these models use - it never applied to them.
#   (no attention flag)             ACTIVE, back to the sub_quad default.
#   --bf16-vae                    NOT PASSED. VAE on its fp32 default.
#
# 2026-10-06  (phase 1 speed pass)
#   --dont-upcast-attention   ADDED. Keeps the score matrix fp16 so SD15's
#                      largest attention layer fits under Metal's ~3.5GiB
#                      per-buffer cap (1.78GiB fp16 vs 3.57GiB fp32) and can
#                      take the fast math path. Pairs with the math/sub_quad
#                      hybrid added to comfy/ldm/modules/attention.py the same
#                      day: math when the matrix fits, sub_quad when it does
#                      not. Measured per call, SD15 704x960 fp16: math 33ms,
#                      sub_quad 75ms.
#
# 2026-10-10  (LAN access)
#   --listen 0.0.0.0    ADDED. Serves the UI on the LAN instead of loopback.
#                      Bound to all interfaces on purpose so the a111 webui on
#                      :7860 can drive it too. Same bind on both, so either can
#                      reach the other by hostname on the local network.
#
# Environment (not args, set by this script):
#   PYTORCH_ENABLE_MPS_FALLBACK=1   routes ops MPS lacks to CPU. Needed because
#                      comfy-angle / ANGLE has no macOS x86_64 wheel, so
#                      nodes_glsl.py skips registering GLSLShader instead.
# ---------------------------------------------------------------------------

set -u

COMFY_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT=8188
PID_FILE="$COMFY_DIR/comfyui.pid"
LOG_FILE="$COMFY_DIR/comfyui.log"
READY_TIMEOUT=300

# Whoever holds the listen port is the only source of truth for "is it running".
server_pid() {
    lsof -nP -iTCP:$PORT -sTCP:LISTEN -t 2>/dev/null | head -1
}

# ComfyUI processes that are not the listen-port holder: crashed mid-bind,
# orphaned by a killed shell, or left over from a previous boot.
stray_pids() {
    local holder
    holder=$(server_pid)
    for p in $(pgrep -f "venv/bin/python main.py" 2>/dev/null); do
        [ "$p" = "$holder" ] || echo "$p"
    done
    # The SDCPP plugin's resident sd-server keeps the GPU and port 12727.
    # It must not outlive ComfyUI, or a later server would answer with the
    # wrong model.
    pgrep -f "bin/sd-server" 2>/dev/null
}

pidfile_pid() {
    [ -f "$PID_FILE" ] || return 0
    local p
    p=$(cat "$PID_FILE" 2>/dev/null)
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
        echo "$p"
    else
        rm -f "$PID_FILE"   # stale pidfile: process it names is gone
    fi
}

healthy() {
    curl -s -m 3 "http://127.0.0.1:$PORT/system_stats" 2>/dev/null | grep -q '"type"'
}

device_of() {
    curl -s -m 3 "http://127.0.0.1:$PORT/system_stats" 2>/dev/null \
        | sed -n 's/.*"type": *"\([a-z]*\)".*/\1/p' | head -1
}

kill_pid() {   # TERM, wait, then KILL
    local p=$1
    kill "$p" 2>/dev/null || return 0
    for _ in $(seq 1 10); do
        kill -0 "$p" 2>/dev/null || return 0
        sleep 1
    done
    kill -9 "$p" 2>/dev/null
    return 0
}

clean_stale() {
    local cleared="" p
    for p in $(server_pid) $(stray_pids) $(pidfile_pid); do
        [ -n "$p" ] || continue
        kill_pid "$p"
        cleared="$cleared $p"
    done
    [ -n "$cleared" ] && echo "cleared stale process(es):$cleared"
    return 0
}

wait_ready() {
    local i pid
    i=0
    while [ "$i" -lt "$READY_TIMEOUT" ]; do
        healthy && return 0
        # bail out early if the child died during boot (port conflict, bad args)
        pid=$(server_pid)
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            return 1
        fi
        sleep 3
        i=$((i + 3))
    done
    return 1
}

launch() {   # $@ = extra args for main.py (e.g. --cpu)
    local holder
    holder=$(server_pid)
    if [ -n "$holder" ] && healthy; then
        echo "$holder" >"$PID_FILE"
        echo "already running (pid $holder, port $PORT), device: $(device_of)"
        return 0
    fi
    [ -n "$holder" ] && echo "port $PORT held by unhealthy pid $holder - clearing"
    clean_stale
    cd "$COMFY_DIR" || return 1
    export PYTORCH_ENABLE_MPS_FALLBACK=1
    # MPS is selected automatically because --cpu is not passed. The custom torch
    # build is required for MPS on this discrete-GPU Intel Mac; a stock wheel refuses
    # to initialize it.
    # NO attention flag: ComfyUI's default sub_quad, whose block chunking keeps each
    # allocation under Metal's ~3.5GiB single-buffer limit on this GPU (68GB unified,
    # 37GB free, but no buffer over 3.5GiB).
    #
    # --use-pytorch-cross-attention MUST NOT be added here. It routes to
    # torch.nn.functional.scaled_dot_product_attention, whose Metal shader fails to
    # compile on this torch build for 64-dim heads:
    #   RuntimeError: Failed to created pipeline state object, error:
    #     Error Domain=CompilerError Code=2 "SC compilation failure
    #     There is a call to an undefined label"
    #     comfy/ldm/modules/attention.py:604 -> comfy/ops.py:63 -> F.scaled_dot_product_attention
    # Measured on MPS: head_dim 40 -> OK, head_dim 160 -> OK, head_dim 64 -> FAILS,
    # head_dim 80 -> FAILS. SD15 and SDXL both use 64-dim heads, so the flag breaks
    # exactly the models in use. It also caps renders at ~704x960 (single allocation
    # for the whole score matrix) and shifts output ~0.5% mean pixel from sub_quad.
    # fp16-vae tested: black images on this GPU - never add it.
    # --dont-upcast-attention keeps the attention score matrix in fp16 (2 bytes
    # instead of 4). On this GPU that is what lets SD15's largest layer
    # (8 heads x 10560^2 x 2B = 1.78GiB) fit under Metal's ~3.5GiB per-buffer
    # cap and take the fast math path; an fp32 upcast makes it 3.57GiB and it
    # falls back to sub_quad. Paired with the math/sub_quad hybrid added to
    # comfy/ldm/modules/attention.py on 2026-10-06.
    #
    # REACTOR_FACE_BACKEND picks how ComfyUI-ReActor runs its face-swapper ONNX
    # models. ONNX Runtime has no MPS provider, and CoreML drops dynamic-shape
    # graphs back to the CPU EP, so the swapper is converted to torch with
    # onnx2torch and run on MPS instead. Numerically identical (Pearson
    # r = 1.000000, max abs diff 8.6e-06). Measured per 128px swap:
    #   inswapper_128   CoreML 187ms -> MPS  43ms
    #   reswapper_256   CoreML 826ms -> MPS 122ms
    #   hyperswap_1a    CoreML 262ms -> MPS 125ms
    # Set to onnx to force the original path; auto (the default) picks torch
    # only when MPS is present. See custom_nodes/ComfyUI-ReActor/LOCAL-NOTES.md.
    export REACTOR_FACE_BACKEND="${REACTOR_FACE_BACKEND:-auto}"

    # REACTOR_SFW_CHECK=0 turns off ReActor's NSFW classifier, which stops the
    # ViT being downloaded and run once per image. It is the tool's only
    # content filter, so setting it off means this instance processes images
    # unchecked; scripts/reactor_sfw.py logs a notice at startup when it is.
    # The gate drops an image silently -- the swap returns the input unchanged
    # with no error -- so a false positive is indistinguishable from "nothing
    # swapped". Measured warm single-image swap: 1.8s -> 1.45s, and 15.3s ->
    # 13.7s cold. Left at the default (on) here; export it before running to
    # opt out.
    export REACTOR_SFW_CHECK="${REACTOR_SFW_CHECK:-1}"

    # SDCPP_BIN points the ComfyUI-SDCPP node at the stable-diffusion.cpp
    # binary it shells out to. The node resolves this on every call
    # (custom_nodes/ComfyUI-SDCPP/sdcpp_nodes.py, sdcli_path()), in this order:
    #   $SDCPP_BIN -> the sibling sd-server -> sd-cli/sd-server on $PATH
    # It is written out here so the path is one edit away instead of a
    # hardcoded default. The [sd-server] starting: line in comfyui.log prints the
    # binary that actually ran - that is where to look to see which one is in
    # use. The env is read by the server process, so a change needs a restart.
    #
    # The default is the engine build in ~/development/toshllm/vendor/stable-diffusion.cpp/build-static-next/bin,
    # not the copy inside ~/development/toshllm/dist/ToshLLM.app and not the copy
    # installed in /Applications. That build carries the AMD Metal port (the
    # upstream stable-diffusion.cpp master plus patches/image-metal), is rebuilt by
    # scripts/build-engines.sh with SD_BUILD_DIR=build-static-next, and is the one
    # whose backend suite is clean on this card. The stable build next to it
    # (build-static/bin) is the previous engine; set SDCPP_BIN to that path to
    # fall back to it. This engine loads its Metal kernels from the kernels/
    # directory next to it (one library per kernel plus the fingerprint), not
    # from a single default.metallib, so the whole directory has to travel with
    # the binary.
    export SDCPP_BIN="${SDCPP_BIN:-$HOME/development/toshllm/vendor/stable-diffusion.cpp/build-static-next/bin/sd-cli}"
    # SDCPP_MODE picks how the ComfyUI-SDCPP node renders:
    #   standalone  spawn a fresh sd-cli per render (the old path)
    #   server      keep one sd-server process alive and render through its
    #               native async API, so the model stays loaded
    # Server is the default here: renders run through one resident sd-server,
    # so the weights load once instead of on every render. It holds the GPU
    # and port 12727 while idle (the model is unloaded after
    # SDCPP_SERVER_IDLE_MINUTES, 10 by default) and falls back to the spawn
    # path if the server cannot start. Set SDCPP_MODE=standalone for the old
    # one-process-per-render path.
    export SDCPP_MODE="${SDCPP_MODE:-server}"
    # This launcher deliberately selects the custom ToshLLM engine above.
    # Enable its Metal tuning by default; generic builds must leave this unset.
    # Set SDCPP_TOSHLLM_ENHANCEMENTS=0 before starting to opt out.
    export SDCPP_TOSHLLM_ENHANCEMENTS="${SDCPP_TOSHLLM_ENHANCEMENTS:-1}"
    # Extra model directories for the node's dropdowns, on top of ComfyUI's own
    # model folders. Colon separated.
    export SDCPP_MODEL_DIRS="${SDCPP_MODEL_DIRS:-$HOME/models/imagen}"

    nohup ./venv/bin/python main.py --dont-upcast-attention --listen 0.0.0.0 "$@" >"$LOG_FILE" 2>&1 &
    local child=$!
    echo "$child" >"$PID_FILE"
    echo "starting (pid $child), log: $LOG_FILE"
    if wait_ready; then
        local real
        real=$(server_pid)
        echo "$real" >"$PID_FILE"
        echo "ready: http://127.0.0.1:$PORT  device: $(device_of)  pid: $real"
        return 0
    fi
    echo "not ready - last log lines:"
    tail -5 "$LOG_FILE"
    return 1
}

case "${1:-}" in
    stop)
        clean_stale
        sleep 1
        if [ -z "$(server_pid)" ] && [ -z "$(stray_pids)" ]; then
            echo "stopped"
        else
            echo "warning: processes still alive"
        fi
        ;;
    status)
        pid=$(server_pid)
        if [ -n "$pid" ]; then
            echo "running (pid $pid, port $PORT), device: $(device_of)"
        else
            echo "not running"
        fi
        ;;
    start)
        shift
        launch "$@"
        ;;
    -h|--help|"")
        if [ -z "${1:-}" ]; then
            launch
        else
            sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
        fi
        ;;
    --cpu)
        launch --cpu
        ;;
    *)
        launch "$@"   # pass any other main.py flags straight through
        ;;
esac
