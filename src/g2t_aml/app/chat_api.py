"""Local HTTP interface for stateful transaction investigations."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from _thread import LockType
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from g2t_aml.app.generation import generate
from g2t_aml.app.pipeline import (
    AppPaths,
    CaseSummary,
    DatasetStore,
    analyse,
    build_index,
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
    sample_csv_bytes,
    scorer,
    test_cases,
)
from g2t_aml.app.upload import ParsedUpload, UploadError
from g2t_aml.data.case_extraction import GraphIndex

SYSTEMS = ("S1", "B7", "B6")
MAX_SESSIONS = 64
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
EXPORT_TYPES = {
    "sar.txt": "text/plain",
    "investigation.json": "application/json",
    "claims.csv": "text/csv",
}


@dataclass
class Session:
    """State belonging to one browser session."""

    upload: ParsedUpload | None = None
    index: GraphIndex | None = None
    analysis: Analysis | None = None
    seed_node: str | None = None
    narrative: Narrative | None = None
    verification: Verification | None = None
    export_files: dict[str, str] | None = None
    lock: LockType = field(default_factory=Lock)

    def clear_draft(self) -> None:
        """Discard the previous narrative and every result derived from it."""
        self.narrative = None
        self.verification = None
        self.export_files = None

    def clear_analysis(self) -> None:
        """Discard the previous analysis and its draft."""
        self.analysis = None
        self.seed_node = None
        self.clear_draft()


class AnalysisRequest(BaseModel):
    """Select a held-out case or an account from the uploaded graph."""

    case_id: str | None = None
    account: str | None = None


class GenerationRequest(BaseModel):
    """Select a narrative method, optionally a cached system."""

    method: str
    system: str = "S1"


def create_chat_app(  # noqa: PLR0915
    paths: AppPaths, *, url: str | None = None, workspace: bool = False
) -> FastAPI:
    """Create the local investigation API and serve the selected browser interface.

    Args:
        paths: Resolved application data paths.
        url: Inference server URL, defaulting to the environment setting.
        workspace: Serve the graph-first workspace instead of chat at the root URL.

    Returns:
        The ASGI application.
    """
    app = FastAPI(title="Aletheia investigations")
    static = Path(__file__).parent
    if workspace:
        app.mount("/workspace", StaticFiles(directory=static / "workspace"), name="workspace")
    store = DatasetStore.from_paths(paths)
    store_lock = Lock()
    sessions: OrderedDict[str, Session] = OrderedDict()
    sessions_lock = Lock()
    server_url = (url or generator_url()).rstrip("/")
    cases_cache: list[CaseSummary] | None = None
    scorer_cache: Any = None

    def cases() -> list[CaseSummary]:
        nonlocal cases_cache
        with store_lock:
            if not cases_cache:
                cases_cache = test_cases(paths, store)
            return cases_cache

    def find_case(case_id: str) -> CaseSummary:
        selected = next((case for case in cases() if case.case_id == case_id), None)
        if selected is None:
            raise HTTPException(404, "Unknown held-out test case.")
        return selected

    def session(session_id: str) -> Session:
        with sessions_lock:
            if session_id not in sessions:
                raise HTTPException(404, "Investigation expired. Start a new investigation.")
            sessions.move_to_end(session_id)
            return sessions[session_id]

    def current(state: Session) -> Analysis:
        if state.analysis is None:
            raise HTTPException(400, "Analyse a case or uploaded account first.")
        return state.analysis

    @app.get("/")
    def index() -> FileResponse:
        directory = "workspace" if workspace else "chat_static"
        return FileResponse(
            static / directory / "index.html", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/api/sessions")
    def new_session() -> dict[str, str]:
        ident = uuid.uuid4().hex
        with sessions_lock:
            if len(sessions) >= MAX_SESSIONS:
                sessions.popitem(last=False)
            sessions[ident] = Session()
        return {"session_id": ident}

    @app.delete("/api/sessions/{session_id}", status_code=204)
    def close_session(session_id: str) -> Response:
        with sessions_lock:
            sessions.pop(session_id, None)
        return Response(status_code=204)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        up, detail = check_health(server_url)
        metadata: dict[str, Any] = {}
        if up:
            try:
                body = json.loads(detail)
                if isinstance(body, dict):
                    metadata = body
            except ValueError:
                pass  # A reachable non-generator service has no model metadata.
        loaded = metadata.get("systems_loaded")
        return {
            "reachable": up,
            "detail": detail,
            "systems": [s for s in SYSTEMS if isinstance(loaded, list) and s in loaded],
            "stub": metadata.get("stub") is True,
            "generator_url": server_url,
        }

    @app.get("/api/sample")
    def sample() -> Response:
        return attachment("sample_transactions.csv", sample_csv_bytes(), "text/csv")

    @app.get("/api/cases")
    def list_cases() -> dict[str, Any]:
        return {"cases": [c.to_dict() for c in cases()]}

    @app.get("/api/cases/{case_id}/accounts")
    def case_accounts(case_id: str) -> dict[str, Any]:
        selected = find_case(case_id)
        try:
            with store_lock:
                graph = store.load_case(case_id)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "seed_node": selected.seed_node,
            "accounts": [account.to_dict() for account in list_accounts(graph)],
        }

    @app.post("/api/sessions/{session_id}/upload")
    def upload(
        session_id: str,
        file: Annotated[UploadFile, File()],
        skip_invalid_rows: bool = False,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        state = session(session_id)
        with state.lock:
            state.upload = None
            state.index = None
            state.clear_analysis()
            content = file.file.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "This file exceeds the 200 MiB upload limit.")
            parsed = parse_upload(file.filename or "upload", content, skip_invalid_rows)
            report = parsed.report.to_dict()
            if parsed.graph is None:
                raise HTTPException(
                    400, {"message": str(UploadError(parsed.report)), "report": report}
                )
            state.upload = parsed
            return {
                "report": report,
                "summary": report["summary"],
                "accounts": [a.to_dict() for a in list_accounts(parsed.graph, top=limit)],
            }

    def analyse_source(state: Session, request: AnalysisRequest) -> tuple[Analysis, str | None]:
        nonlocal scorer_cache
        with store_lock:
            if scorer_cache is None:
                scorer_cache = scorer(paths)
            case_scorer = scorer_cache
        if request.case_id:
            selected = find_case(request.case_id)
            account = request.account or selected.seed_node
            with store_lock:
                if account == selected.seed_node:
                    return (
                        load_dataset_case(selected.case_id, store=store, scorer=case_scorer),
                        selected.seed_node,
                    )
                graph = store.load_case(selected.case_id)
            return analyse(graph, account, scorer=case_scorer, source="dataset"), selected.seed_node
        if state.upload is None or state.upload.graph is None:
            raise HTTPException(400, "Upload transactions before selecting an account.")
        if not request.account:
            raise HTTPException(400, "Select an account to analyse.")
        graph = state.upload.graph
        if state.index is None:
            state.index = build_index(graph)
        return (
            analyse(graph, request.account, scorer=case_scorer, index=state.index, source="upload"),
            None,
        )

    @app.post("/api/sessions/{session_id}/analyse")
    def analyse_request(session_id: str, request: AnalysisRequest) -> dict[str, Any]:
        state = session(session_id)
        with state.lock:
            state.clear_analysis()
            try:
                result, seed = analyse_source(state, request)
            except (ValueError, KeyError, FileNotFoundError) as exc:
                raise HTTPException(400, str(exc)) from exc
            state.analysis, state.seed_node = result, seed
            return {
                "case_id": result.case_id,
                "focal_account": result.focal_account,
                "source": result.source,
                "score": result.score.to_dict(),
                "stats": result.stats.to_dict(),
                "notes": result.notes,
                "window": result.window,
            }

    @app.get("/api/sessions/{session_id}/methods")
    def methods(session_id: str) -> dict[str, Any]:
        state = session(session_id)
        with state.lock:
            analysis, seed = current(state), state.seed_node
        status = health()
        cached = [s for s in SYSTEMS if available_precomputed(analysis, s, paths, seed)]
        return {
            **status,
            "methods": ["Template", *status["systems"]],
            "precomputed": cached,
        }

    def generate_result(state: Session, request: GenerationRequest) -> dict[str, Any]:
        analysis = current(state)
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
            status = health()
            if status["reachable"] and method not in status["systems"]:
                raise HTTPException(400, f"{method} is not loaded on the inference server.")
            generator, cached, can_run = choose_generator(
                analysis, method, server_url, status["reachable"], paths, state.seed_node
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

    @app.post("/api/sessions/{session_id}/generate")
    def generate_request(session_id: str, request: GenerationRequest) -> dict[str, Any]:
        state = session(session_id)
        with state.lock:
            state.clear_draft()
            return generate_result(state, request)

    @app.get("/api/sessions/{session_id}/verification")
    def verification(session_id: str) -> dict[str, Any]:
        state = session(session_id)
        with state.lock:
            if state.verification is None:
                raise HTTPException(400, "Generate a narrative first.")
            return state.verification.to_dict()

    @app.get("/api/sessions/{session_id}/graph", response_class=HTMLResponse)
    def graph(session_id: str) -> str:
        state = session(session_id)
        with state.lock:
            analysis = current(state)
        return graph_html(analysis)

    @app.get("/api/sessions/{session_id}/graph-data")
    def graph_data(session_id: str) -> dict[str, Any]:
        state = session(session_id)
        with state.lock:
            analysis = current(state)
        graph = analysis.case
        return {
            "focal_account": analysis.focal_account,
            "nodes": graph.nodes["node_id"].to_list(),
            "edges": graph.edges.select(
                "src",
                "dst",
                "timestamp",
                "amount_paid",
                "payment_currency",
                "amount_received",
                "receiving_currency",
            ).to_dicts(),
        }

    def attachment(name: str, content: bytes, media_type: str) -> Response:
        return Response(
            content,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{name}"',
                "Cache-Control": "no-store",
            },
        )

    def exports(session_id: str) -> dict[str, str]:
        state = session(session_id)
        with state.lock:
            analysis = current(state)
            if state.narrative is None or state.verification is None:
                raise HTTPException(400, "Generate a narrative first.")
            if state.export_files is None:
                state.export_files = export_bundle(analysis, state.narrative, state.verification)
            return state.export_files

    @app.get("/api/sessions/{session_id}/exports/{name}")
    def export_file(session_id: str, name: str) -> Response:
        if name not in EXPORT_TYPES:
            raise HTTPException(404, "Unknown evidence file.")
        return attachment(name, exports(session_id)[name].encode(), EXPORT_TYPES[name])

    @app.get("/api/sessions/{session_id}/bundle")
    def bundle(session_id: str) -> Response:
        files = exports(session_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        return attachment("evidence.zip", buf.getvalue(), "application/zip")

    return app
