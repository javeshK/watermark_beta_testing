import asyncio
import base64
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import config
from attacks import ATTACK_NAMES, apply_attacks
from cnn_detector import WatermarkCNNDetector
from utils.metrics import bit_accuracy, normalized_correlation, psnr, ssim
from watermark.embed import embed_watermark
from watermark.extract import bits_to_user_id, extract_watermark, user_id_to_bits

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
MODEL_PATH = ROOT / config.OUTPUT_MODELS_DIR / "watermark_cnn_detector.pth"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
EXECUTOR = ThreadPoolExecutor(max_workers=4)

app = FastAPI(title="Watermarking Web Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


async def _read_upload_image(upload: UploadFile) -> np.ndarray:
    contents = await upload.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 8MB size limit.")

    arr = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    return image


def _apply_preprocess(
    image: np.ndarray,
    crop_width: int | None = None,
    crop_height: int | None = None,
    resize_width: int | None = None,
    resize_height: int | None = None,
) -> np.ndarray:
    processed = image

    if crop_width is not None and crop_height is not None and crop_width > 0 and crop_height > 0:
        height, width = processed.shape[:2]
        crop_w = min(int(crop_width), width)
        crop_h = min(int(crop_height), height)
        if crop_w > 0 and crop_h > 0:
            start_x = max(0, (width - crop_w) // 2)
            start_y = max(0, (height - crop_h) // 2)
            processed = processed[start_y : start_y + crop_h, start_x : start_x + crop_w]

    if resize_width is not None and resize_height is not None and resize_width > 0 and resize_height > 0:
        processed = cv2.resize(processed, (int(resize_width), int(resize_height)), interpolation=cv2.INTER_LINEAR)
    elif processed.shape[0] != config.IMG_SIZE or processed.shape[1] != config.IMG_SIZE:
        processed = cv2.resize(processed, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)

    return processed


def _encode_image(image: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise HTTPException(status_code=500, detail="Could not encode the processed image.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _to_cnn_tensor(bgr_image: np.ndarray, device) -> torch.Tensor:
    size = config.CNN_INPUT_SIZE
    image = cv2.resize(bgr_image, (size, size), interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor


def _load_cnn_detector():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No trained CNN checkpoint was found. Run 'python main.py train' first to create models/watermark_cnn_detector.pth."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WatermarkCNNDetector().to(device)
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, device


@app.post("/api/embed")
async def embed_endpoint(
    file: UploadFile = File(...),
    user_id: int = Form(...),
    crop_width: int | None = Form(default=None),
    crop_height: int | None = Form(default=None),
    resize_width: int | None = Form(default=None),
    resize_height: int | None = Form(default=None),
) -> JSONResponse:
    image = await _read_upload_image(file)
    image = _apply_preprocess(image, crop_width, crop_height, resize_width, resize_height)

    if not 0 <= user_id < min(10, config.NUM_USERS):
        raise HTTPException(status_code=400, detail="user_id must be between 0 and 9.")

    def _run() -> dict:
        bits = user_id_to_bits(int(user_id))
        watermarked = embed_watermark(image, bits)
        gray_orig = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_wm = cv2.cvtColor(watermarked, cv2.COLOR_BGR2GRAY)
        return {
            "original_image": _encode_image(image),
            "image": _encode_image(watermarked),
            "psnr": float(psnr(image, watermarked)),
            "ssim": float(ssim(gray_orig, gray_wm)),
        }

    result = await asyncio.get_running_loop().run_in_executor(EXECUTOR, _run)
    return JSONResponse(content=result)


@app.post("/api/attack")
async def attack_endpoint(
    file: UploadFile = File(...),
    attack_name: str = Form(...),
    crop_width: int | None = Form(default=None),
    crop_height: int | None = Form(default=None),
    resize_width: int | None = Form(default=None),
    resize_height: int | None = Form(default=None),
) -> JSONResponse:
    image = await _read_upload_image(file)
    image = _apply_preprocess(image, crop_width, crop_height, resize_width, resize_height)
    attack_name = (attack_name or "none").strip()
    if attack_name == "random":
        attack_name = None

    def _run() -> dict:
        attacked = apply_attacks(image, attack_name)
        return {"image": _encode_image(attacked)}

    result = await asyncio.get_running_loop().run_in_executor(EXECUTOR, _run)
    return JSONResponse(content=result)


@app.post("/api/extract")
async def extract_endpoint(
    file: UploadFile = File(...),
    crop_width: int | None = Form(default=None),
    crop_height: int | None = Form(default=None),
    resize_width: int | None = Form(default=None),
    resize_height: int | None = Form(default=None),
) -> JSONResponse:
    image = await _read_upload_image(file)
    image = _apply_preprocess(image, crop_width, crop_height, resize_width, resize_height)

    def _run() -> dict:
        bits = extract_watermark(image)
        user_id = bits_to_user_id(bits)
        return {
            "bits": bits.astype(int).tolist(),
            "user_id": int(user_id),
        }

    result = await asyncio.get_running_loop().run_in_executor(EXECUTOR, _run)
    return JSONResponse(content=result)


@app.post("/api/detect-cnn")
async def detect_cnn_endpoint(
    file: UploadFile = File(...),
    crop_width: int | None = Form(default=None),
    crop_height: int | None = Form(default=None),
    resize_width: int | None = Form(default=None),
    resize_height: int | None = Form(default=None),
) -> JSONResponse:
    image = await _read_upload_image(file)
    image = _apply_preprocess(image, crop_width, crop_height, resize_width, resize_height)

    def _run() -> dict:
        model, device = _load_cnn_detector()
        tensor = _to_cnn_tensor(image, device)
        with torch.no_grad():
            presence_logit, bits_logits = model(tensor)
            presence_probability = float(torch.sigmoid(presence_logit).cpu().item())
            bits_probabilities = torch.sigmoid(bits_logits).cpu().numpy().squeeze()
            recovered_bits = (bits_probabilities > 0.5).astype(int).tolist()

        return {
            "presence_probability": presence_probability,
            "bits": recovered_bits,
        }

    try:
        result = await asyncio.get_running_loop().run_in_executor(EXECUTOR, _run)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to run CNN inference: {exc}") from exc

    return JSONResponse(content=result)


@app.post("/api/pipeline-demo")
async def pipeline_demo_endpoint(
    file: UploadFile = File(...),
    user_id: int = Form(...),
    attack_name: str = Form(...),
    crop_width: int | None = Form(default=None),
    crop_height: int | None = Form(default=None),
    resize_width: int | None = Form(default=None),
    resize_height: int | None = Form(default=None),
) -> JSONResponse:
    image = await _read_upload_image(file)
    image = _apply_preprocess(image, crop_width, crop_height, resize_width, resize_height)
    attack_name = (attack_name or "none").strip()
    if attack_name == "random":
        attack_name = None

    if not 0 <= user_id < min(10, config.NUM_USERS):
        raise HTTPException(status_code=400, detail="user_id must be between 0 and 9.")

    def _run() -> dict:
        bits = user_id_to_bits(int(user_id))
        watermarked = embed_watermark(image, bits)
        attacked = apply_attacks(watermarked, attack_name)
        extracted_bits = extract_watermark(attacked)
        decoded_user_id = bits_to_user_id(extracted_bits)

        gray_orig = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_wm = cv2.cvtColor(watermarked, cv2.COLOR_BGR2GRAY)
        gray_attacked = cv2.cvtColor(attacked, cv2.COLOR_BGR2GRAY)

        payload = {
            "original_image": _encode_image(image),
            "watermarked_image": _encode_image(watermarked),
            "attacked_image": _encode_image(attacked),
            "metrics": {
                "psnr": float(psnr(image, watermarked)),
                "ssim": float(ssim(gray_orig, gray_wm)),
                "bit_accuracy": float(bit_accuracy(bits, extracted_bits)),
                "normalized_correlation": float(normalized_correlation(bits, extracted_bits)),
            },
            "extracted_bits": extracted_bits.astype(int).tolist(),
            "decoded_user_id": int(decoded_user_id),
        }

        if MODEL_PATH.exists():
            model, device = _load_cnn_detector()
            tensor = _to_cnn_tensor(attacked, device)
            with torch.no_grad():
                presence_logit, bits_logits = model(tensor)
                presence_probability = float(torch.sigmoid(presence_logit).cpu().item())
                bits_probabilities = torch.sigmoid(bits_logits).cpu().numpy().squeeze()
                cnn_bits = (bits_probabilities > 0.5).astype(int).tolist()
            payload["cnn"] = {
                "presence_probability": presence_probability,
                "bits": cnn_bits,
            }
        else:
            payload["cnn"] = None

        return payload

    result = await asyncio.get_running_loop().run_in_executor(EXECUTOR, _run)
    return JSONResponse(content=result)


@app.get("/api/config")
def config_endpoint() -> JSONResponse:
    return JSONResponse(
        content={
            "payload_bits": config.PAYLOAD_BITS,
            "repetition": config.REPETITION,
            "img_size": config.IMG_SIZE,
            "num_users": config.NUM_USERS,
            "cnn_input_size": config.CNN_INPUT_SIZE,
            "attack_names": ATTACK_NAMES,
            "cnn_checkpoint_exists": MODEL_PATH.exists(),
        }
    )


@app.get("/api/evaluation-summary")
def evaluation_summary_endpoint() -> JSONResponse:
    summary_path = ROOT / "evaluation_summary.json"
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="Run 'python main.py evaluate' to populate this dashboard.")

    return JSONResponse(content=json.loads(summary_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    import os
    import socket

    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")

    if host == "localhost":
        host = "127.0.0.1"

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
    except OSError:
        port = 8001
        while True:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.bind((host, port))
                break
            except OSError:
                port += 1

    print(f"Starting server on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
