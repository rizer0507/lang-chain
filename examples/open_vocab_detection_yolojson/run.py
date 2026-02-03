#!/usr/bin/env python3
"""Open-vocabulary object detection that outputs YOLOv8-like JSON.

This is a minimal "LLM-like YOLO replacement" demo:
1) Parse the user's Chinese intent to extract a detection label (cls_name)
2) Run open-vocabulary, text-conditioned object detection on the image
3) Output detections in a YOLOv8-ish JSON format:
   cls_id, cls_name, conf, x, y, w, h (pixel coords, xywh center)

Notes:
- This example does NOT send images to an LLM (safer; avoids local-path image encoding).
  Only optional label extraction uses an LLM, and that is text-only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class Detection:
    """One detection record in a YOLOv8-like schema."""

    cls_id: int
    cls_name: str
    conf: float
    x: float
    y: float
    w: float
    h: float


def _require_deps() -> tuple[Any, Any, Any, Any]:
    """Import optional heavy deps lazily with a helpful error message."""
    try:
        import torch  # type: ignore[import-not-found]
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )
    except Exception as e:  # noqa: BLE001
        msg = (
            "Missing dependencies for this example. Install with:\n\n"
            '  uv pip install --upgrade "torch>=2.2" "transformers>=4.44" "pillow>=10.0"\n\n'
            f"Original error: {type(e).__name__}: {e}"
        )
        raise RuntimeError(msg) from e
    return torch, Image, ImageDraw, ImageFont, AutoProcessor, AutoModelForZeroShotObjectDetection


def extract_label(text: str) -> str:
    """Extract a target label from a natural-language request.

    If an LLM is configured via environment variables, use it; otherwise fall back
    to a simple heuristic.

    Env options:
      - VLLM_BASE_URL / VLLM_MODEL: Use a vLLM OpenAI-compatible endpoint
      - OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL: Use OpenAI-like endpoint

    Args:
        text: User request, e.g. "我想识别图中的水面垃圾".

    Returns:
        A short label suitable for text-conditioned detection, e.g. "水面垃圾".
    """
    label = _extract_label_with_llm(text)
    if label:
        return label
    return _extract_label_heuristic(text)


def _extract_label_heuristic(text: str) -> str:
    """A safe fallback: extract after '识别' / '检测' etc, remove filler words."""
    # Common patterns: "识别图中的X" / "检测图片里的X" / "找出X"
    patterns: list[re.Pattern[str]] = [
        re.compile(r"(?:识别|检测|找出|定位)(?:一下|下)?(?:图中|图片中|图里的|图中?的)?(?P<label>.+)"),
        re.compile(r"我想(?:识别|检测|找出)(?:一下|下)?(?P<label>.+)"),
    ]
    for p in patterns:
        m = p.search(text.strip())
        if not m:
            continue
        label = m.group("label").strip()
        label = re.sub(r"[，。,.!！?？\s]+$", "", label)
        label = re.sub(r"^(?:图中|图片中|图里的|图的)\s*", "", label)
        label = re.sub(r"\s*(?:是什么|有哪些|目标|物体)\s*$", "", label)
        if label:
            return label
    # Worst-case: use the full text (still works for open-vocab models sometimes).
    return text.strip()


def _extract_label_with_llm(text: str) -> str | None:
    """Try to extract a label using LangChain + a chat model (text-only).

    Returns None if not configured or if anything fails.
    """
    # Don't hard-fail the whole detection if user doesn't have an LLM configured.
    try:
        from pydantic import BaseModel, Field  # type: ignore[import-not-found]

        from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
    except Exception:
        return None

    vllm_base_url = os.environ.get("VLLM_BASE_URL")
    vllm_model = os.environ.get("VLLM_MODEL")
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    openai_base_url = os.environ.get("OPENAI_BASE_URL")
    openai_model = os.environ.get("OPENAI_MODEL")

    if vllm_base_url and vllm_model:
        model = ChatOpenAI(
            base_url=vllm_base_url,
            api_key="EMPTY",
            model=vllm_model,
            temperature=0,
            max_tokens=64,
            use_responses_api=False,
            output_version="v0",
        )
    elif openai_api_key and (openai_model or True):
        model = ChatOpenAI(
            api_key=openai_api_key,
            base_url=openai_base_url,
            model=openai_model or "gpt-4o-mini",
            temperature=0,
            max_tokens=64,
            use_responses_api=True,
        )
    else:
        return None

    class LabelOut(BaseModel):
        """Structured label extraction output."""

        cls_name: str = Field(
            description=(
                "要识别的目标标签，尽量短（1~6个词）。不要包含'图中/图片中/我想/识别/检测'等语气词。"
            )
        )

    try:
        # Keep it simple and robust: one-turn structured output.
        parser = model.with_structured_output(LabelOut)
        out = parser.invoke(
            [
                (
                    "system",
                    "你是一个提取目标标签的助手。只返回要识别的目标标签（cls_name），不要解释。",
                ),
                ("human", f"用户请求：{text}"),
            ]
        )
        cls_name = out.cls_name.strip()
        cls_name = re.sub(r"[，。,.!！?？\s]+$", "", cls_name)
        return cls_name or None
    except Exception:
        return None


def detect_open_vocab(
    *,
    image_path: Path,
    labels: Sequence[str],
    model_name: str,
    threshold: float,
    device: str | None,
) -> tuple[int, int, list[Detection], Any]:
    """Run open-vocabulary detection and return YOLOv8-like detections.

    Args:
        image_path: Local image path.
        labels: Text queries; each label maps to one class id.
        model_name: HF model name for zero-shot detection.
        threshold: Score threshold.
        device: Torch device, e.g. "cuda", "cpu". If None, auto.

    Returns:
        (width, height, detections, pil_image)
    """
    (
        torch,
        Image,
        _ImageDraw,
        _ImageFont,
        AutoProcessor,
        AutoModelForZeroShotObjectDetection,
    ) = _require_deps()

    pil_image = Image.open(image_path).convert("RGB")
    width, height = pil_image.size

    resolved_device = device
    if resolved_device is None:
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(
        resolved_device
    )

    # transformers expects: labels as list[str], images as PIL
    inputs = processor(text=list(labels), images=pil_image, return_tensors="pt")
    inputs = {k: v.to(resolved_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # Post-process into pixel coords; target_sizes is (h, w)
    target_sizes = torch.tensor([[height, width]], device=resolved_device)
    results = processor.post_process_object_detection(
        outputs=outputs, target_sizes=target_sizes, threshold=threshold
    )[0]

    detections: list[Detection] = []
    boxes = results.get("boxes", [])
    scores = results.get("scores", [])
    label_ids = results.get("labels", [])

    for box, score, label_id in zip(boxes, scores, label_ids, strict=False):
        x1, y1, x2, y2 = (float(v) for v in box.tolist())
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        x = x1 + w / 2.0
        y = y1 + h / 2.0

        cls_id = int(label_id)
        cls_name = labels[cls_id] if 0 <= cls_id < len(labels) else "unknown"
        detections.append(
            Detection(
                cls_id=cls_id,
                cls_name=cls_name,
                conf=float(score),
                x=x,
                y=y,
                w=w,
                h=h,
            )
        )

    return width, height, detections, pil_image


def draw_boxes(*, pil_image: Any, detections: Iterable[Detection]) -> Any:
    """Draw bounding boxes on a PIL image."""
    torch, Image, ImageDraw, ImageFont, *_rest = _require_deps()
    del torch, Image  # unused; kept for consistent import side-effects

    image = pil_image.copy()
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.load_default()
    except Exception:  # noqa: BLE001
        font = None

    for det in detections:
        x1 = det.x - det.w / 2.0
        y1 = det.y - det.h / 2.0
        x2 = det.x + det.w / 2.0
        y2 = det.y + det.h / 2.0

        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        label = f"{det.cls_name} {det.conf:.2f}"
        if font is not None:
            draw.text((x1 + 2, y1 + 2), label, fill=(255, 0, 0), font=font)
        else:
            draw.text((x1 + 2, y1 + 2), label, fill=(255, 0, 0))

    return image


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Detection):
        return asdict(obj)
    raise TypeError(type(obj).__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="用户意图，例如：我想识别图中的水面垃圾")
    parser.add_argument("--image", required=True, help="图片路径")
    parser.add_argument("--out-json", required=True, help="输出 JSON 路径")
    parser.add_argument("--out-image", default=None, help="（可选）输出画框图路径")
    parser.add_argument(
        "--det-model",
        default="google/owlvit-base-patch32",
        help="HuggingFace 开集检测模型（OWL-ViT）",
    )
    parser.add_argument("--threshold", type=float, default=0.10, help="置信度阈值")
    parser.add_argument(
        "--device",
        default=None,
        help='torch device，例如 "cuda" 或 "cpu"；默认自动选择',
    )

    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        msg = f"Image not found: {image_path}"
        raise FileNotFoundError(msg)

    cls_name = extract_label(args.text)
    labels = [cls_name]

    width, height, detections, pil_image = detect_open_vocab(
        image_path=image_path,
        labels=labels,
        model_name=args.det_model,
        threshold=float(args.threshold),
        device=args.device,
    )

    out: dict[str, Any] = {
        "image": str(image_path),
        "image_width": width,
        "image_height": height,
        "query_text": args.text,
        "labels": labels,
        "detections": detections,
    }

    out_json_path = Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=_jsonable),
        encoding="utf-8",
    )

    if args.out_image:
        boxed = draw_boxes(pil_image=pil_image, detections=detections)
        out_img_path = Path(args.out_image)
        out_img_path.parent.mkdir(parents=True, exist_ok=True)
        boxed.save(out_img_path)

    print(f"cls_name: {cls_name}")
    print(f"detections: {len(detections)}")
    print(f"json: {out_json_path}")
    if args.out_image:
        print(f"boxed_image: {args.out_image}")


if __name__ == "__main__":
    main()


