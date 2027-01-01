"""Small HTTP transport for the public training session (optional server extra)."""

import asyncio
import json
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from . import tensor_transport
from .recovery import LIMIT


def create_app(session):
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse, Response

    # Request is local to keep the server extra optional at import time.
    @asynccontextmanager
    async def lifespan(app):
        async def monitor():
            while True:
                await asyncio.sleep(1)
                await asyncio.to_thread(session.tick)

        task = asyncio.create_task(monitor())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(
        lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    browser = (
        Path(__file__).resolve().parents[1] / "backends" / "webgpu" / "browser"
    )

    @app.middleware("http")
    async def policy(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/")
    def page():
        return FileResponse(browser / "training.html")

    @app.get("/assets/{name}")
    def asset(name: str):
        # Flat, public browser assets only; never serve the run directory.
        path = browser / name
        if (
            path.parent != browser
            or path.suffix not in (".mjs", ".js", ".css")
            or not path.is_file()
        ):
            return JSONResponse({"error": "Not found"}, status_code=404)
        return FileResponse(
            path,
            media_type="text/css"
            if path.suffix == ".css"
            else "text/javascript",
        )

    async def raw_body(request, limit=LIMIT):
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > limit:
                raise ValueError(f"Request exceeds {limit} bytes")
        return bytes(data)

    async def body(request):
        data = await raw_body(request, LIMIT)
        value = json.loads(data)
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object")
        return value

    def token(request):
        return request.headers.get("Authorization", "").removeprefix("Bearer ")

    async def respond(function, *args, **kwargs):
        # Session methods already return JSON-native protocol data. Returning a
        # Response skips FastAPI's recursive object conversion; render in the
        # same worker thread so large plans do not block the event loop.
        def render():
            return JSONResponse(function(*args, **kwargs))

        return await asyncio.to_thread(render)

    @app.post("/api/join")
    async def join(request: Request):
        try:
            data = await body(request)
            return await respond(
                session.join, token(request), data["client_id"]
            )
        except PermissionError as error:
            return JSONResponse({"error": str(error)}, status_code=401)
        except (KeyError, ValueError, TypeError) as error:
            return JSONResponse({"error": str(error)}, status_code=409)

    @app.get("/api/workers/{worker}/plan/{plan_id}")
    async def worker_plan(worker: str, plan_id: str, request: Request):
        try:
            content = await asyncio.to_thread(
                session.plan_template_bytes, worker, token(request), plan_id
            )
            return Response(content, media_type="application/json")
        except PermissionError as error:
            return JSONResponse({"error": str(error)}, status_code=401)
        except KeyError as error:
            return JSONResponse({"error": str(error)}, status_code=404)

    @app.post("/api/workers/{worker}/{action}")
    async def worker_action(worker: str, action: str, request: Request):
        try:
            auth = token(request)
            if action == "assignment":
                wait_param = request.query_params.get("wait")
                wait_s = float(wait_param) if wait_param is not None else 20.0
                accept = request.headers.get("Accept", "")
                if (
                    tensor_transport.CONTENT_TYPE in accept
                    or tensor_transport.CONTENT_TYPE_STREAM in accept
                ):
                    media_type, content = await asyncio.to_thread(
                        session.assignment_frame, worker, auth, wait_seconds=wait_s
                    )
                    return Response(content, media_type=media_type)
                content = await asyncio.to_thread(
                    session.assignment_bytes, worker, auth, wait_seconds=wait_s
                )
                return Response(content, media_type="application/json")
            if action == "result":
                content_type = request.headers.get("Content-Type", "")
                if content_type.startswith(tensor_transport.CONTENT_TYPE_STREAM):
                    frame = await raw_body(request, tensor_transport.MAX_STREAM)
                    return await respond(
                        session.submit_frame,
                        worker,
                        auth,
                        frame,
                        content_type=content_type,
                    )
                if content_type.startswith(tensor_transport.CONTENT_TYPE):
                    frame = await raw_body(request, tensor_transport.MAX_FRAME)
                    return await respond(
                        session.submit_frame, worker, auth, frame
                    )
                data = await body(request)
                return await respond(session.submit, worker, auth, data)
            if action == "heartbeat":

                def heartbeat():
                    with session.lock:
                        session.authenticate(worker, auth)
                        return {"ok": True}

                return await respond(heartbeat)
            if action == "status":

                def status():
                    with session.lock:
                        session.authenticate(worker, auth)
                        return session.status()

                return await respond(status)
            return JSONResponse({"error": "Not found"}, status_code=404)
        except PermissionError as error:
            return JSONResponse({"error": str(error)}, status_code=401)
        except (KeyError, ValueError, TypeError, OverflowError) as error:
            return JSONResponse({"error": str(error)}, status_code=409)

    return app
