# Qwen-Image-2.1 (Uncensored Omni, FP8) ワーカー
# - 画像生成と画像編集を同じパイプラインで行う統合モデル
# - ベース Qwen/Qwen-Image-2.1（text encoder Qwen3-VL-8B + VAE + scheduler）
# - transformer は chatrlabs の Uncensored Omni FP8 版（7.1GB）
# - diffusers 0.41.0 以降の QwenImage21Pipeline が必要
#   （0.40.0 には QwenImage21Pipeline が無いので 0.41.0 を指定）
# - ライセンスは qwen-research（非商用）。個人利用の範囲で使うこと。
# - HF_TOKEN は不要（Qwen-Image-2.1 は gated ではない）
# - 2509 ワーカーの失敗（transformers 4.49.0 + Qwen2.5-VL の
#   decoder_config.to_dict() エラー）とは別系統。
#   こちらは Qwen3-VL-8B を使うので同じエラーは出ない見込み。
# - transformers は 5.x が必須。4.x は huggingface-hub<1.0 を要求し、
#   diffusers 0.41.0 は huggingface-hub>=1.32.0 を要求するため、
#   4.x ではビルドが ResolutionImpossible で失敗する。
import base64
import io
import os

import runpod
import torch
from diffusers import (
    AutoencoderKLQwenImage21,
    QwenImage21Pipeline,
    QwenImage21Transformer2DModel,
)
from PIL import Image

BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen-Image-2.1")
TRANSFORMER_REPO = os.environ.get(
    "TRANSFORMER_REPO", "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"
)
TRANSFORMER_SUBFOLDER = os.environ.get(
    "TRANSFORMER_SUBFOLDER", "qwen-image-2.1-step90000-FP8-torchao"
)

# Turbo LoRA（chatrlabs 公式、高速化用）: 4ステップ / CFG 1.0 で使う。
# 2026-12-05: 8ステップ版から4ステップ版（2026-11-30 公式リリース）に切替。
# 8ステップ版もイメージに同梱したままなので、戻す場合は環境変数
# TURBO_LORA_FILE=chatrlabs-omni-turbo-8step-fp32.safetensors で戻せる。
# 本体チェックポイントと同じ提供元で、FP8 (torchao) ビルドへの
# load_lora_weights が公式例で確認されている。量子化済み重みへは
# fuse（マージ）せず、アダプタとして着脱する。
TURBO_LORA_REPO = os.environ.get(
    "TURBO_LORA_REPO", "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1"
)
TURBO_LORA_FILE = os.environ.get(
    "TURBO_LORA_FILE", "chatrlabs-omni-turbo-4step-fp32.safetensors"
)
TURBO_STEPS = 4

# Texture-Fix VAE（任意）: madebyollin による Qwen-Image-2.1 VAE の
# 微調整版。市松模様状の質感ノイズを減らす。入力フラグ
# texture_fix_vae=true の時だけ差し替え、OFF は現行 VAE のまま。
TEXTURE_FIX_VAE_REPO = os.environ.get(
    "TEXTURE_FIX_VAE_REPO", "madebyollin/texture-fix-vae-for-qwen-image-2.1"
)

_pipe = None
_turbo_loaded = False
_orig_vae = None
_texture_vae = None


def _set_turbo(pipe, on):
    """Turbo LoRA の有効/無効を切り替える（初回のみ読み込む）。"""
    global _turbo_loaded
    if on:
        if not _turbo_loaded:
            print(f"Loading Turbo LoRA {TURBO_LORA_REPO}/{TURBO_LORA_FILE} ...", flush=True)
            pipe.load_lora_weights(
                TURBO_LORA_REPO,
                weight_name=TURBO_LORA_FILE,
                adapter_name="turbo",
            )
            _turbo_loaded = True
            print("Turbo LoRA loaded.", flush=True)
        pipe.set_adapters(["turbo"], adapter_weights=[1.0])
    elif _turbo_loaded:
        pipe.set_adapters(["turbo"], adapter_weights=[0.0])


def _set_texture_fix_vae(pipe, on):
    """Texture-Fix VAE の有効/無効を切り替える（初回のみ読み込む）。

    enable_model_cpu_offload のフックは元の VAE に付いたままなので、
    差し替え時は Texture-Fix VAE を GPU に常駐させ（bf16 で約0.7GB）、
    OFF に戻す時に CPU へ戻して VRAM を空ける。
    """
    global _orig_vae, _texture_vae
    if _orig_vae is None:
        _orig_vae = pipe.vae
    if on:
        if _texture_vae is None:
            print(f"Loading Texture-Fix VAE {TEXTURE_FIX_VAE_REPO} ...", flush=True)
            _texture_vae = AutoencoderKLQwenImage21.from_pretrained(
                TEXTURE_FIX_VAE_REPO,
                torch_dtype=torch.bfloat16,
            )
            print("Texture-Fix VAE loaded.", flush=True)
        pipe.vae = _texture_vae.to("cuda")
    else:
        pipe.vae = _orig_vae
        if _texture_vae is not None:
            _texture_vae.to("cpu")
            torch.cuda.empty_cache()


def _get_pipe():
    global _pipe
    if _pipe is None:
        print(f"Loading transformer {TRANSFORMER_REPO}/{TRANSFORMER_SUBFOLDER} ...", flush=True)
        transformer = QwenImage21Transformer2DModel.from_pretrained(
            TRANSFORMER_REPO,
            subfolder=TRANSFORMER_SUBFOLDER,
            torch_dtype=torch.bfloat16,
        )
        print(f"Loading base pipeline {BASE_MODEL_ID} ...", flush=True)
        _pipe = QwenImage21Pipeline.from_pretrained(
            BASE_MODEL_ID,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        )
        _pipe.enable_model_cpu_offload()
        print("Model loaded.", flush=True)
    return _pipe


def _round16(n):
    return max(16, int(round(n / 16.0)) * 16)


def handler(event):
    inp = event.get("input", {}) or {}
    prompt = inp.get("prompt", "")
    if not prompt:
        return {"error": "prompt is required"}

    # README の推奨：negative_prompt を空にすると true CFG が無効になるため、
    # 未指定時は半角スペース 1 つを送る。
    negative_prompt = inp.get("negative_prompt", None)
    if negative_prompt is None:
        negative_prompt = " "
    steps = int(inp.get("num_inference_steps", 35))

    # true_cfg_scale：README 推奨 5.0。アプリが送る guidance_scale があれば
    # それを使い、1.0〜5.0 に収める。ネガティブ無しなら 1.0。
    cfg = inp.get("true_cfg_scale", inp.get("guidance_scale", None))
    if cfg is None:
        cfg = 5.0 if (negative_prompt and negative_prompt.strip()) else 1.0
    cfg = max(1.0, min(5.0, float(cfg)))

    seed = inp.get("seed")
    generator = None
    if seed is not None:
        generator = torch.Generator("cuda").manual_seed(int(seed))
    else:
        seed = torch.randint(0, 2**31 - 1, (1,)).item()
        generator = torch.Generator("cuda").manual_seed(int(seed))

    pipe = _get_pipe()

    # 高速モード: Turbo LoRA を有効化し、推奨の 4ステップ / CFG 1.0 を
    # 強制する（CFG 1.0 ではネガティブプロンプトは効かない）。
    turbo = bool(inp.get("turbo", False))
    _set_turbo(pipe, turbo)
    texture_fix_vae = bool(inp.get("texture_fix_vae", False))
    _set_texture_fix_vae(pipe, texture_fix_vae)
    if turbo:
        steps = TURBO_STEPS
        cfg = 1.0

    image_b64 = inp.get("image_base64") or inp.get("image")
    # 2枚合成用（任意）: 2枚目の参照画像。出力サイズは1枚目基準。
    image2_b64 = inp.get("image2_base64") or inp.get("image_2_base64")
    mode = "qwen21-txt2img"
    kwargs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "num_inference_steps": steps,
        "true_cfg_scale": cfg,
        "use_kv_cache": True,
        "generator": generator,
    }
    num_images = 0
    if image_b64:
        mode = "qwen21-edit"
        raw = base64.b64decode(image_b64.split(",", 1)[-1])
        img = Image.open(io.BytesIO(raw)).convert("RGBA")
        images = [img]
        num_images = 1
        if image2_b64:
            raw2 = base64.b64decode(image2_b64.split(",", 1)[-1])
            img2 = Image.open(io.BytesIO(raw2)).convert("RGBA")
            images.append(img2)
            num_images = 2
        w = _round16(inp.get("width", img.width))
        h = _round16(inp.get("height", img.height))
        kwargs["image"] = images
        kwargs["width"] = w
        kwargs["height"] = h
        kwargs["output_resolution"] = max(w, h)
    else:
        w = _round16(inp.get("width", 1024))
        h = _round16(inp.get("height", 1024))
        kwargs["width"] = w
        kwargs["height"] = h

    out = pipe(**kwargs)
    result = out.images[0].convert("RGB")
    buf = io.BytesIO()
    result.save(buf, format="PNG")
    return {
        "image_base64": base64.b64encode(buf.getvalue()).decode("utf-8"),
        "width": result.width,
        "height": result.height,
        "seed": int(seed),
        "model": f"{TRANSFORMER_REPO}/{TRANSFORMER_SUBFOLDER}",
        "mode": mode,
        "turbo": turbo,
        "texture_fix_vae": texture_fix_vae,
        "num_images": num_images,
    }


runpod.serverless.start({"handler": handler})
