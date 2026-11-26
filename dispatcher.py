import asyncio
import os
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, Response

WORKER_URL = os.getenv("WORKER_URL", "http://127.0.0.1:8002")


async def dispatch_jobs(queue, client):
    while True:
        image_bytes, result = await queue.get()

        try:
            if result.cancelled():
                continue

            reply = await client.post(
                "/predict",
                files={"file": ("image", image_bytes, "application/octet-stream")},
            )
            if not result.done():
                result.set_result(reply)
        except httpx.RequestError as error:
            if not result.done():
                result.set_exception(error)
        finally:
            queue.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.queue = asyncio.Queue(maxsize=32)

    async with httpx.AsyncClient(base_url=WORKER_URL, timeout=10.0) as client:
        consumer = asyncio.create_task(dispatch_jobs(app.state.queue, client))
        try:
            yield
        finally:
            consumer.cancel()
            with suppress(asyncio.CancelledError):
                await consumer


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    image_bytes = await file.read()
    result = asyncio.get_running_loop().create_future()

    try:
        request.app.state.queue.put_nowait((image_bytes, result))
    except asyncio.QueueFull:
        raise HTTPException(status_code=503, detail="Dispatcher queue is full")

    try:
        reply = await result
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Could not reach the worker")

    return Response(
        content=reply.content,
        status_code=reply.status_code,
        media_type=reply.headers.get("content-type"),
    )
