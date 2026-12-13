"""Local HTTP interface for stateful transaction investigations."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from g2t_aml.app.generation import generate
from g2t_aml.app.pipeline import (
    AppPaths,
    DatasetStore,
    analyse,
    export_bundle,
    list_accounts,
    load_dataset_case,
    verify,
)
from g2t_aml.app.results import Analysis, Narrative, Verification
from g2t_aml.app.service import (
    available_precomputed,
    check_health,
    choose_generator,
    connection_fallback,
    generator_url,
    graph_html,
    parse_upload,
    scorer,
    test_cases,
)
from g2t_aml.app.upload import ParsedUpload, UploadError

SYSTEMS = ("S1", "B7", "B6")


@dataclass
class Session:
    """State belonging to one browser session."""

    upload: ParsedUpload | None = None
    analysis: Analysis | None = None
    seed_node: str | None = None
    narrative: Narrative | None = None
    verification: Verification | None = None


class AnalysisRequest(BaseModel):
    """Select a held-out case or an account from the uploaded graph."""

    case_id: str | None = None
    account: str | None = None


class GenerationRequest(BaseModel):
    """Select a narrative method, optionally a cached system."""

    method: str
    system: str = "S1"


def create_chat_app(paths: AppPaths, *, url: str | None = None) -> FastAPI:  # noqa: PLR0915
    """Create the chat API with isolated, in-memory investigation sessions.

    Args:
        paths: Resolved application data paths.
        url: Inference server URL, defaulting to the environment setting.

    Returns:
        The ASGI application.
    """
    app = FastAPI(title="Aletheia chat")
    store = DatasetStore.from_paths(paths)
    sessions: dict[str, Session] = {}
    server_url = (url or generator_url()).rstrip("/")
    cases_cache: list[Any] | None = None
    scorer_cache: Any = None

    def cases() -> list[Any]:
        nonlocal cases_cache
        if cases_cache is None:
            cases_cache = test_cases(paths, store)
        return cases_cache

    def session(session_id: str) -> Session:
        if session_id not in sessions:
            raise HTTPException(404, "Unknown session. Start a new investigation.")
        return sessions[session_id]

    def current(session_id: str) -> tuple[Session, Analysis]:
        state = session(session_id)
        if state.analysis is None:
            raise HTTPException(400, "Analyse a case or uploaded account first.")
        return state, state.analysis

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(Path(__file__).parent / "chat_static" / "index.html")

    @app.post("/api/sessions")
    def new_session() -> dict[str, str]:
        ident = uuid.uuid4().hex
        sessions[ident] = Session()
        return {"session_id": ident}

    def server_status() -> tuple[bool, str, list[str]]:
        up, detail = check_health(server_url)
        try:
            loaded = json.loads(detail).get("systems_loaded", []) if up else []
        except (ValueError, AttributeError):
            loaded = []
        return up, detail, [s for s in SYSTEMS if s in loaded]

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        up, detail, loaded = server_status()
        return {
            "reachable": up,
            "detail": detail,
            "systems": loaded,
            "generator_url": server_url,
        }

    @app.get("/api/cases")
    def list_cases() -> dict[str, Any]:
        return {"cases": [c.to_dict() for c in cases()]}

    @app.post("/api/sessions/{session_id}/upload")
    async def upload(session_id: str, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        state = session(session_id)
        parsed = parse_upload(file.filename or "upload", await file.read(), False)
        if parsed.graph is None:
            raise HTTPException(400, str(UploadError(parsed.report)))
        state.upload = parsed
        state.analysis = None
        state.seed_node = None
        state.narrative = None
        state.verification = None
        return {
            "report": parsed.report.to_dict(),
            "summary": parsed.report.summary(),
            "accounts": [a.to_dict() for a in list_accounts(parsed.graph, top=50)],
        }

    @app.post("/api/sessions/{session_id}/analyse")
    def analyse_request(session_id: str, request: AnalysisRequest) -> dict[str, Any]:
        nonlocal scorer_cache
        state = session(session_id)
        try:
            if request.case_id:
                selected = next((c for c in cases() if c.case_id == request.case_id), None)
                if selected is None:
                    raise HTTPException(404, "Unknown test case.")
                if scorer_cache is None:
                    scorer_cache = scorer(paths)
                account = request.account or selected.seed_node
                if account == selected.seed_node:
                    result = load_dataset_case(selected.case_id, store=store, scorer=scorer_cache)
                else:
                    result = analyse(
                        store.load_case(selected.case_id),
                        account,
                        scorer=scorer_cache,
                        source="dataset",
                    )
                seed = selected.seed_node
            else:
                if state.upload is None or state.upload.graph is None:
                    raise HTTPException(400, "Upload transactions before selecting an account.")
                if not request.account:
                    raise HTTPException(400, "Select an account to analyse.")
                if scorer_cache is None:
                    scorer_cache = scorer(paths)
                result = analyse(
                    state.upload.graph, request.account, scorer=scorer_cache, source="upload"
                )
                seed = None
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc
        state.analysis = result
        state.seed_node = seed
        state.narrative = None
        state.verification = None
        return {
            "case_id": result.case_id,
            "focal_account": result.focal_account,
            "source": result.source,
            "score": result.score.to_dict(),
            "stats": result.stats.to_dict(),
            "notes": result.notes,
        }

    @app.get("/api/sessions/{session_id}/methods")
    def methods(session_id: str) -> dict[str, Any]:
        state, analysis = current(session_id)
        up, detail, loaded = server_status()
        cached = [s for s in SYSTEMS if available_precomputed(analysis, s, paths, state.seed_node)]
        return {
            "methods": ["Template", *loaded],
            "precomputed": cached,
            "reachable": up,
            "detail": detail,
        }

    @app.post("/api/sessions/{session_id}/generate")
    def generate_request(session_id: str, request: GenerationRequest) -> dict[str, Any]:
        state, analysis = current(session_id)
        method = request.method
        cached = False
        if method == "Template":
            generator: Any = "template"
        elif method == "precomputed":
            if request.system not in SYSTEMS:
                raise HTTPException(400, "Unknown precomputed system.")
            generator = available_precomputed(analysis, request.system, paths, state.seed_node)
            if generator is None:
                raise HTTPException(400, "No precomputed output exists for this case and system.")
        elif method in SYSTEMS:
            up, _ = check_health(server_url)
            generator, cached, can_run = choose_generator(
                analysis, method, server_url, up, paths, state.seed_node
            )
            if not can_run:
                raise HTTPException(
                    400,
                    f"{method} needs the GPU server, which is unreachable; "
                    "no eligible precomputed narrative is available.",
                )
        else:
            raise HTTPException(400, "Unknown generation method.")
        narrative = generate(analysis, generator)
        fallback = connection_fallback(
            analysis, narrative, generator, method, server_url, paths, state.seed_node
        )
        if fallback is not None:
            narrative = fallback
            cached = True
        if narrative.error or not narrative.text.strip():
            raise HTTPException(400, narrative.error or "Generation returned no narrative.")
        verification = verify(analysis, narrative)
        state.narrative, state.verification = narrative, verification
        return {
            "narrative": narrative.to_dict(),
            "verification": verification.to_dict(),
            "fallback": cached,
        }

    @app.get("/api/sessions/{session_id}/verification")
    def verification(session_id: str) -> dict[str, Any]:
        state, _ = current(session_id)
        if state.verification is None:
            raise HTTPException(400, "Generate a narrative first.")
        return state.verification.to_dict()

    @app.get("/api/sessions/{session_id}/graph", response_class=HTMLResponse)
    def graph(session_id: str) -> str:
        _, analysis = current(session_id)
        return graph_html(analysis)

    @app.get("/api/sessions/{session_id}/bundle")
    def bundle(session_id: str) -> Response:
        state, analysis = current(session_id)
        if state.narrative is None or state.verification is None:
            raise HTTPException(400, "Generate a narrative first.")
        files = export_bundle(analysis, state.narrative, state.verification)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        return Response(
            buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="evidence.zip"'},
        )

    return app
