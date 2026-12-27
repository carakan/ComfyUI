"""Qwen-Image-Edit-2511 GGUF test via the ComfyUI API.

Mirrors qwen-edit-2511-gguf-simple.json:
  UnetLoaderGGUF -> Lightning-8step LoRA -> KSampler (cfg 1.0 by default)
  TextEncodeQwenImageEditPlus_lrzjason (clip, prompt, vae, image1) supplies both
  the conditioning and the initial latent, so no EmptyLatentImage is needed.

Pack recipe (AcademiaSD) this script now mirrors: CFGGuider cfg=1, ddim sampler,
beta scheduler (upstream "beta57" does not exist in this build), no
ModelSamplingAuraFlow, no CFGNorm.

Usage: python qwen_edit_test.py [input_image] [prompt] [steps]
"""
import json
import os
import sys
import time
import urllib.request

HOST = os.environ.get("COMFY_HOST", "127.0.0.1:8188")
GGUF = "qwen-image-edit-2511-Q4_K_M.gguf"
TE = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
VAE = "qwen_image_vae.safetensors"
LORA = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors"

IMAGE = sys.argv[1] if len(sys.argv) > 1 else "qwen_edit_test.png"
PROMPT = sys.argv[2] if len(sys.argv) > 2 else "Change the lighting to warm golden hour sunset light"
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 8


def graph():
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": GGUF}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": TE, "type": "qwen_image", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "6": {"class_type": "LoadImage", "inputs": {"image": IMAGE}},
        "7": {
            "class_type": "TextEncodeQwenImageEditPlus_lrzjason",
            "inputs": {
                "clip": ["4", 0],
                "prompt": PROMPT,
                "vae": ["5", 0],
                "image1": ["6", 0],
            },
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["11", 0],
                "positive": ["7", 0],
                "negative": ["7", 0],
                "latent_image": ["7", 6],
                "seed": 123456789,
                "steps": STEPS,
                "cfg": 1.0,
                "sampler_name": "ddim",
                "scheduler": "beta",
                "denoise": 1.0,
            },
        },
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["5", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "qwen_edit_2511", "images": ["9", 0]}},
        "11": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": LORA, "strength_model": 1.0}},
    }


def main():
    print(f"image={IMAGE}\nprompt={PROMPT}\nsteps={STEPS}", flush=True)
    req = urllib.request.Request(
        f"http://{HOST}/prompt",
        data=json.dumps({"prompt": graph()}).encode(),
        headers={"Content-Type": "application/json"},
    )
    d = json.loads(urllib.request.urlopen(req, timeout=60).read())
    if "error" in d:
        print("PROMPT ERROR:", json.dumps(d)[:600])
        return 1
    pid = d["prompt_id"]
    print(f"queued {pid}", flush=True)
    t0 = time.time()
    while True:
        h = json.loads(urllib.request.urlopen(f"http://{HOST}/history/{pid}", timeout=30).read())
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                msgs = [m for e in st.get("messages", []) for m in e[1:2] if isinstance(m, dict)]
                for m in msgs:
                    if "exception_message" in m:
                        print("ERROR:", m.get("node_type"), "->", m["exception_message"][:300])
                return 1
            imgs = [i for o in h[pid].get("outputs", {}).values() for i in o.get("images", [])]
            if imgs:
                print(f"OK in {time.time()-t0:.1f}s -> {imgs[0]['filename']}")
                return 0
        if time.time() - t0 > 5400:
            print("TIMEOUT")
            return 1
        time.sleep(3)


if __name__ == "__main__":
    sys.exit(main())
