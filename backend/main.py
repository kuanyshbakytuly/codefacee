import os
import uuid
import asyncio
import json
import re
import requests
from pathlib import Path
from contextlib import asynccontextmanager
from http import HTTPStatus

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from openai import OpenAI
import dashscope
from dashscope import VideoSynthesis

# ── Pillow (optional, for AVIF→JPEG conversion) ────────────────────────────
try:
    from PIL import Image
    HAS_PILLOW = True
except ImportError:
    HAS_PILLOW = False

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
IMAGES_DIR = BASE_DIR.parent / "images"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

# ── Config (env-overridable) ────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DASHSCOPE_API_KEY = os.getenv(
    "DASHSCOPE_API_KEY"
)
# Set to your ngrok / public URL if you want image-to-video (i2v).
# Falls back to text-to-video when not set.
BASE_URL = os.getenv("BASE_URL", "").rstrip("/")

dashscope.base_http_api_url = "https://dashscope-intl.aliyuncs.com/api/v1"

# ── In-memory state ─────────────────────────────────────────────────────────
video_tasks: dict[str, dict] = {}

# Public image URLs (populated at startup)
image_urls: dict[str, str | None] = {"bad": None, "good": None}


# ── Helpers ─────────────────────────────────────────────────────────────────

def convert_avif_to_jpeg(avif_path: Path) -> Path | None:
    if not HAS_PILLOW:
        return None
    jpeg_path = avif_path.with_suffix(".jpeg")
    if jpeg_path.exists():
        return jpeg_path
    try:
        img = Image.open(avif_path).convert("RGB")
        img.save(jpeg_path, "JPEG", quality=90)
        print(f"Converted {avif_path.name} → {jpeg_path.name}")
        return jpeg_path
    except Exception as e:
        print(f"AVIF conversion failed: {e}")
        return None


def upload_to_catbox(file_path: Path) -> str | None:
    """Anonymous upload to catbox.moe; returns public URL or None."""
    try:
        with open(file_path, "rb") as f:
            r = requests.post(
                "https://catbox.moe/user/api.php",
                data={"reqtype": "fileupload"},
                files={"fileToUpload": f},
                timeout=30,
            )
        url = r.text.strip()
        if r.status_code == 200 and url.startswith("https://"):
            return url
    except Exception as e:
        print(f"catbox.moe failed: {e}")

    # fallback: 0x0.st
    try:
        with open(file_path, "rb") as f:
            r = requests.post("https://0x0.st", files={"file": f}, timeout=30)
        url = r.text.strip()
        if r.status_code == 200 and url.startswith("https://"):
            return url
    except Exception as e:
        print(f"0x0.st failed: {e}")

    return None


# ── Startup ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("=== CodeFace starting up ===")

    # Bad-code image (monkey JPEG)
    bad_path = IMAGES_DIR / "AA1Rcmug.jpeg"
    if bad_path.exists():
        if BASE_URL:
            image_urls["bad"] = f"{BASE_URL}/images/AA1Rcmug.jpeg"
            print(f"Bad image URL (local): {image_urls['bad']}")
        else:
            print("Uploading bad-code image…")
            url = await asyncio.to_thread(upload_to_catbox, bad_path)
            if url:
                image_urls["bad"] = url
                print(f"Bad image uploaded: {url}")
            else:
                print("⚠ Bad image upload failed – will use t2v fallback")
    else:
        print("⚠ bad_code image not found")

    # Good-code image (Brad Pitt – may be AVIF)
    good_avif = IMAGES_DIR / "actor-brad-pitt-attends-the-seventh-annual-jimmy-stewart-news-photo-1591818471.avif"
    good_jpeg = IMAGES_DIR / "actor-brad-pitt-attends-the-seventh-annual-jimmy-stewart-news-photo-1591818471.jpeg"

    # Convert AVIF → JPEG if needed
    if good_avif.exists() and not good_jpeg.exists():
        jpeg = await asyncio.to_thread(convert_avif_to_jpeg, good_avif)
        if jpeg:
            good_jpeg = jpeg

    good_path = good_jpeg if good_jpeg.exists() else good_avif
    if good_path.exists():
        if BASE_URL:
            image_urls["good"] = f"{BASE_URL}/images/{good_path.name}"
            print(f"Good image URL (local): {image_urls['good']}")
        else:
            print("Uploading good-code image…")
            url = await asyncio.to_thread(upload_to_catbox, good_path)
            if url:
                image_urls["good"] = url
                print(f"Good image uploaded: {url}")
            else:
                print("⚠ Good image upload failed – will use t2v fallback")
    else:
        print("⚠ good_code image not found")

    print("=== Ready ===")
    yield


# ── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(title="CodeFace", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


# ── OpenAI system prompt ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are "OpenClaw" — a brutally honest, hilariously savage AI code reviewer.
You roast code like a standup comedian at a developer conference.

Respond ONLY with a valid JSON object. No markdown fences, no extra text.

{
  "score": <integer 1–10>,
  "roast": "<3-5 savage, funny sentences targeting specific code issues>",
  "verdict": "<one punchy one-liner verdict>",
  "wan_prompt": "<Wan 2.6 video prompt — see rules below>"
}

Score rubric:
  1–3  → Dumpster fire. Should be deleted, not debugged.
  4–5  → Disappointing. A junior dev on their first day would write this.
  6–7  → Mediocre. Technically works. Nobody is proud of it.
  8–9  → Clean, solid, well-structured code.
  10   → Legendary. Frame it on a wall.

wan_prompt rules — pick based on score, start with @A:
  BAD  (1–4): "@A is desperately scratching head and throwing papers everywhere, surrounded by cascading error messages on screens, wild gestures of utter confusion and despair in a chaotic messy office, completely overwhelmed"
  MID  (5–7): "@A sits at a cluttered desk looking exhausted and barely motivated, staring blankly at a screen full of mediocre code, occasionally sighing deeply, empty coffee cups everywhere, giving a half-hearted thumbs up to no one"
  GOOD (8–10): "@A strides confidently in slow motion through a gleaming modern tech office, other developers stopping to stare in awe and admiration, perfect elegant code visible on multiple monitors, exuding effortless technical mastery and charisma"

Roast tone examples:
  - "This code has more spaghetti than an Italian restaurant during a fire drill."
  - "I've seen better variable names in a Lorem Ipsum generator."
  - "The cyclomatic complexity of this function could cause existential dread in a therapist."
  - "Whoever wrote this clearly Googled 'how to code' and stopped reading after the first result."
"""


# ── Models ───────────────────────────────────────────────────────────────────

class CodeReviewRequest(BaseModel):
    code: str


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    return (FRONTEND_DIR / "index.html").read_text()


@app.post("/")
async def handle_post(request: Request):
    data = await request.json()
    action = data.get("action")

    if action == "roast":
        code = data.get("code", "").strip()
        if not code:
            raise HTTPException(status_code=400, detail="Code cannot be empty")

        try:
            client = OpenAI(api_key=OPENAI_API_KEY)
            msg = await asyncio.to_thread(
                client.chat.completions.create,
                model="gpt-4o",
                max_tokens=1024,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Review this code:\n\n{code}"},
                ],
            )
            raw = msg.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            review = json.loads(raw)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Review failed: {e}")

        score = max(1, min(10, int(review.get("score", 5))))
        img_type = "bad" if score <= 4 else ("good" if score >= 8 else "mid")
        tid = str(uuid.uuid4())

        video_tasks[tid] = {
            "status": "generating",
            "score": score,
            "roast": review.get("roast", ""),
            "verdict": review.get("verdict", ""),
            "image_type": img_type,
            "video_url": None,
            "error": None,
        }

        # Generate video in background
        asyncio.create_task(_generate_video(tid, review.get("wan_prompt", ""), img_type))

        return {
            "task_id": tid,
            "score": score,
            "roast": review.get("roast", ""),
            "verdict": review.get("verdict", ""),
            "image_type": img_type,
        }

    elif action == "check":
        tid = data.get("task_id", "")
        if tid in video_tasks:
            return video_tasks[tid]
        raise HTTPException(status_code=404, detail="Task not found")

    raise HTTPException(status_code=400, detail=f"Unknown action: {action}")


# ── WebSocket — bypasses the fly.dev proxy restrictions ─────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()
            action = data.get("action")

            # ── roast ──────────────────────────────────────────────────────
            if action == "roast":
                code = data.get("code", "").strip()
                if not code:
                    await ws.send_json({"type": "error", "message": "Code cannot be empty"})
                    continue

                try:
                    client = OpenAI(api_key=OPENAI_API_KEY)
                    msg = await asyncio.to_thread(
                        client.chat.completions.create,
                        model="gpt-4o",
                        max_tokens=1024,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"Review this code:\n\n{code}"},
                        ],
                    )
                    raw = msg.choices[0].message.content.strip()
                    raw = re.sub(r"^```(?:json)?\s*", "", raw)
                    raw = re.sub(r"\s*```$", "", raw)
                    review = json.loads(raw)
                except Exception as e:
                    await ws.send_json({"type": "error", "message": f"Review failed: {e}"})
                    continue

                score = max(1, min(10, int(review.get("score", 5))))
                img_type = "bad" if score <= 4 else ("good" if score >= 8 else "mid")
                tid = str(uuid.uuid4())

                video_tasks[tid] = {
                    "status": "generating",
                    "score": score,
                    "roast": review.get("roast", ""),
                    "verdict": review.get("verdict", ""),
                    "image_type": img_type,
                    "video_url": None,
                    "error": None,
                }

                # Send review immediately
                await ws.send_json({
                    "type": "review",
                    "task_id": tid,
                    "score": score,
                    "roast": review.get("roast", ""),
                    "verdict": review.get("verdict", ""),
                    "image_type": img_type,
                })

                # Generate video in background, push updates over WS
                asyncio.create_task(_generate_video_ws(ws, tid, review.get("wan_prompt", ""), img_type))

            # ── check ──────────────────────────────────────────────────────
            elif action == "check":
                tid = data.get("task_id", "")
                if tid in video_tasks:
                    await ws.send_json({"type": "status", **video_tasks[tid]})
                else:
                    await ws.send_json({"type": "error", "message": "Task not found"})

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


# ── Video generation (WebSocket push version) ────────────────────────────────

async def _generate_video_ws(ws: WebSocket, task_id: str, prompt: str, img_type: str):
    await _generate_video(task_id, prompt, img_type)
    try:
        await ws.send_json({"type": "status", **video_tasks[task_id]})
    except Exception:
        pass


# ── Video generation background task ────────────────────────────────────────

async def _generate_video(task_id: str, prompt: str, img_type: str):
    try:
        # Decide model + params
        img_url = image_urls.get("bad" if img_type == "bad" else "good")
        use_i2v = img_url is not None and img_type != "mid"

        kwargs: dict = {
            "api_key": DASHSCOPE_API_KEY,
            "prompt": prompt,
            "size": "1280*720",
            "duration": 5,
            "prompt_extend": True,
        }

        # Always use t2v — i2v model may not be available in all regions
        kwargs["model"] = "wan2.6-t2v"

        print(f"[{task_id[:8]}] Submitting video job (model={kwargs['model']}, i2v={use_i2v})")

        rsp = await asyncio.to_thread(VideoSynthesis.async_call, **kwargs)

        if rsp.status_code != HTTPStatus.OK:
            raise RuntimeError(f"Wan API error: {rsp.code} – {rsp.message}")

        dash_task_id = rsp.output.task_id
        print(f"[{task_id[:8]}] Wan task_id={dash_task_id}")

        # Poll (max 10 min at 5-second intervals)
        for attempt in range(120):
            await asyncio.sleep(5)
            result = await asyncio.to_thread(
                VideoSynthesis.fetch, dash_task_id, api_key=DASHSCOPE_API_KEY
            )
            if result.status_code != HTTPStatus.OK:
                continue
            status = result.output.task_status
            print(f"[{task_id[:8]}] poll #{attempt + 1}: {status}")
            if status == "SUCCEEDED":
                video_tasks[task_id]["status"] = "completed"
                video_tasks[task_id]["video_url"] = result.output.video_url
                return
            if status == "FAILED":
                raise RuntimeError("Wan API reported FAILED")

        raise RuntimeError("Timed out waiting for video")

    except Exception as e:
        print(f"[{task_id[:8]}] Video generation error: {e}")
        video_tasks[task_id]["status"] = "failed"
        video_tasks[task_id]["error"] = str(e)
