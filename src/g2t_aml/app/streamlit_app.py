"""Single-page investigation app: transactions -> graph -> SAR narrative -> verification.

Run with ``make app`` (``uv run --extra app streamlit run src/g2t_aml/app/streamlit_app.py``).
Every computation lives in :mod:`g2t_aml.app`; this file only lays out widgets and keeps
results in ``st.session_state`` so they survive Streamlit's reruns.

Environment:
    ``G2T_GENERATOR_URL``: root of the GPU inference server for S1 / B7 / B6
    (default ``http://127.0.0.1:8000``). The Template method needs no server.

streamlit and pyvis are imported here and nowhere else in the package.
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from g2t_aml.app.generation import PrecomputedGenerator, RemoteLLMGenerator
from g2t_aml.app.pipeline import (
    AppPaths,
    DatasetStore,
    EncoderScorer,
    NullScorer,
    analyse,
    build_index,
    export_bundle,
    generate,
    list_accounts,
    list_test_cases,
    load_dataset_case,
    resolve_paths,
    verify,
)
from g2t_aml.app.protocol import SYSTEMS
from g2t_aml.app.results import Analysis, Narrative, Verification
from g2t_aml.app.upload import ParsedUpload, parse_transactions, write_sample_csv

DEFAULT_GENERATOR_URL = "http://127.0.0.1:8000"
SAMPLE_FOCAL = "011|8SYN0001A"
MODE_UPLOAD = "Upload transactions"
MODE_HELDOUT = "Held-out AMLworld test case"
METHODS = ("Template", "S1", "B7", "B6")
METHOD_HELP = {
    "Template": "Deterministic template renderer (Bronze). Runs locally, no server.",
    "S1": "QLoRA Llama-3.1-8B, graph tokens + serialised facts. Needs the GPU server.",
    "B7": "QLoRA Llama-3.1-8B, serialised facts only. Needs the GPU server.",
    "B6": "Untuned Llama-3.1-8B, zero-shot. Needs the GPU server.",
}
PRECOMPUTED_LABEL = "Precomputed output (genuine model output generated offline), not live"
SCORE_CAPTION = "Model score is a triage signal, not proof of wrongdoing."
FOCAL_COLOUR = "#d62728"
NODE_COLOUR = "#7f9bb5"


# ------------------------------------------------------------------ cached ---


@st.cache_resource(show_spinner=False)
def _paths() -> AppPaths:
    """Resolve the directory roots from the Hydra config once.

    Returns:
        The app paths.
    """
    return resolve_paths()


@st.cache_resource(show_spinner=False)
def _store() -> DatasetStore:
    """Open the dataset store once so the graph index is built a single time.

    Returns:
        The store.
    """
    return DatasetStore.from_paths(_paths())


@st.cache_resource(show_spinner="Reading test-split cases...")
def _test_cases(limit: int = 40) -> list[Any]:
    """List held-out test cases once.

    Args:
        limit: Maximum number of cases.

    Returns:
        Case summaries, or an empty list when the store or manifest is missing.
    """
    paths = _paths()
    if paths.splits_dir is None or not _store().available():
        return []
    try:
        return list_test_cases(_store(), paths.splits_dir, limit=limit)
    except (FileNotFoundError, OSError):
        return []


@st.cache_resource(show_spinner=False)
def _scorer() -> EncoderScorer | NullScorer:
    """Choose the scorer: the encoder checkpoint when one exists, else a null scorer.

    Returns:
        The scorer.
    """
    candidate = EncoderScorer.from_checkpoints_dir(_paths().checkpoints_dir)
    if candidate.checkpoint is not None and candidate.checkpoint.is_file():
        return candidate
    return NullScorer("no encoder checkpoint is configured on this machine")


@st.cache_data(show_spinner=False)
def _sample_csv_bytes() -> bytes:
    """Render the synthetic sample upload.

    Returns:
        The CSV bytes.
    """
    with tempfile.TemporaryDirectory() as tmp:
        return write_sample_csv(Path(tmp) / "sample_transactions.csv").read_bytes()


@st.cache_resource(show_spinner="Validating upload...")
def _parse(name: str, content: bytes, skip_invalid: bool) -> ParsedUpload:
    """Parse and validate an uploaded file once per distinct content.

    Args:
        name: The file name.
        content: The file bytes.
        skip_invalid: Whether to drop bad rows instead of failing.

    Returns:
        The parse result; its report holds every issue.
    """
    return parse_transactions(content, name=name, skip_invalid_rows=skip_invalid)


# ------------------------------------------------------------------ server ---


def generator_url() -> str:
    """Return the configured inference-server URL.

    Returns:
        ``$G2T_GENERATOR_URL`` or the local default.
    """
    return os.environ.get("G2T_GENERATOR_URL", DEFAULT_GENERATOR_URL).rstrip("/")


def check_health(url: str) -> tuple[bool, str]:
    """Ask the inference server whether it is up.

    Args:
        url: Server root.

    Returns:
        ``(reachable, detail)``; the detail is the server's reply or the failure reason.
    """
    try:
        with urllib.request.urlopen(url + "/health", timeout=3.0) as response:
            body = response.read().decode("utf-8", errors="replace")
        try:
            return True, json.dumps(json.loads(body))[:300]
        except json.JSONDecodeError:
            return True, body[:300]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return False, str(exc)


# ------------------------------------------------------------------- graph ---


def graph_html(analysis: Analysis) -> str:
    """Render the case as a self-contained interactive pyvis page.

    Args:
        analysis: The investigation.

    Returns:
        HTML with the focal account highlighted and per-edge tooltips giving the amount,
        currency and time of each transaction (amounts are never summed across currencies).
    """
    from pyvis.network import Network

    net = Network(height="560px", width="100%", directed=True, cdn_resources="in_line")
    net.set_options(
        json.dumps(
            {
                "physics": {"solver": "forceAtlas2Based", "stabilization": {"iterations": 150}},
                "edges": {"arrows": {"to": {"enabled": True, "scaleFactor": 0.5}}},
                "interaction": {"hover": True, "tooltipDelay": 80},
            }
        )
    )
    focal = analysis.focal_account
    for node in analysis.case.nodes["node_id"].to_list():
        is_focal = node == focal
        net.add_node(
            node,
            label=node.split("|")[-1],
            title=f"{node}" + ("\nFOCAL ACCOUNT" if is_focal else ""),
            color={"background": FOCAL_COLOUR, "border": "#7f0000"} if is_focal else NODE_COLOUR,
            size=32 if is_focal else 14,
            borderWidth=4 if is_focal else 1,
        )
    for row in analysis.case.edges.iter_rows(named=True):
        stamp = row.get("timestamp")
        paid = f"{row['amount_paid']:,.2f} {row['payment_currency']}"
        tip = f"{row['src']} -> {row['dst']}\nPaid: {paid}\nTime: {stamp}"
        if row.get("receiving_currency") != row.get("payment_currency"):
            tip += f"\nReceived: {row['amount_received']:,.2f} {row['receiving_currency']}"
        touches_focal = focal in (row["src"], row["dst"])
        net.add_edge(
            row["src"],
            row["dst"],
            title=tip,
            color="#e07b7b" if touches_focal else "#b0b0b0",
            width=2 if touches_focal else 1,
        )
    return str(net.generate_html())


# ------------------------------------------------------------------- state ---


def _source_id(mode: str, source: Any, account: str) -> tuple[str, str, str]:
    """Identify the input an analysis was computed from.

    Args:
        mode: The input mode.
        source: The parsed upload or the held-out case summary.
        account: The selected account.

    Returns:
        ``(mode, upload graph id or case id, account)``.
    """
    ident = source.graph.graph_id if mode == MODE_UPLOAD else source.case_id
    return mode, str(ident), account


def _clear_results() -> None:
    """Drop every downstream result when the analysis changes."""
    for key in ("narrative", "verification", "bundle", "result_method"):
        st.session_state.pop(key, None)


def _clear_analysis() -> None:
    """Drop the analysis and every result derived from it."""
    _clear_results()
    for key in ("analysis", "analysis_key", "analysis_input"):
        st.session_state.pop(key, None)


def _drop_stale_results(method: str) -> None:
    """Clear stored results that were produced by a different method.

    Args:
        method: The method currently selected.
    """
    stored = st.session_state.get("result_method")
    if stored is not None and stored[0] != method:
        _clear_results()


def _fresh_health(url: str) -> bool:
    """Re-check the server now and refresh the cached status.

    Args:
        url: The generator server URL.

    Returns:
        Whether the server answered this check.
    """
    result = check_health(url)
    st.session_state["health"] = result
    st.session_state["health_url"] = url
    return bool(result[0])


def _verdict_icon(verdict: str) -> str:
    """Return a marker for a verdict.

    Args:
        verdict: ``supported``, ``contradicted`` or ``unverifiable``.

    Returns:
        The verdict prefixed with a symbol.
    """
    return {"supported": "OK supported", "contradicted": "X contradicted"}.get(
        verdict, "? unverifiable"
    )


# ---------------------------------------------------------------- sections ---


def section_input() -> tuple[str, Any, str | None] | None:
    """Render the input section and resolve the chosen source.

    Returns:
        ``(mode, source, case_id)`` where ``source`` is the parsed graph for an upload or the
        held-out case summary, or None while nothing valid is selected.
    """
    st.header("1. Input")
    mode = st.radio("Source", [MODE_UPLOAD, MODE_HELDOUT], horizontal=True, key="mode")
    if mode == MODE_UPLOAD:
        left, right = st.columns([3, 1])
        with right:
            st.download_button(
                "Download sample CSV",
                _sample_csv_bytes(),
                file_name="sample_transactions.csv",
                mime="text/csv",
                help="Synthetic layering example. Focal account: " + SAMPLE_FOCAL,
            )
        with left:
            upload = st.file_uploader(
                "Transactions (CSV, JSON or GraphML)", type=["csv", "json", "graphml", "xml"]
            )
        skip = st.checkbox("Skip invalid rows instead of rejecting the file", value=False)
        if upload is None:
            st.info("Upload a file, or download the sample CSV above and upload that.")
            return None
        parsed = _parse(upload.name, upload.getvalue(), skip)
        report = parsed.report
        if parsed.graph is None:
            st.error(f"This file cannot be analysed. {report.summary()}")
            for issue in report.errors:
                where = f"row {issue.row}: " if issue.row is not None else ""
                st.markdown(f"- {where}{issue.message}")
            if report.n_issues_omitted:
                st.caption(f"{report.n_issues_omitted} further issue(s) not shown.")
            return None
        st.success(f"Accepted: {report.summary()}")
        notices = [i for i in report.issues if i.severity != "error"]
        if notices:
            with st.expander(f"{len(notices)} notice(s) about this file"):
                for issue in notices:
                    where = f"row {issue.row}: " if issue.row is not None else ""
                    st.markdown(f"- **{issue.severity}** {where}{issue.message}")
        return mode, parsed, None

    store_ok = _store().available()
    cases = _test_cases() if store_ok else []
    if len(cases) < 1:
        st.error(
            "The AMLworld case store or the frozen test manifest is not available on this "
            "machine (run `make data` and `make cases`). Use an upload instead."
        )
        return None
    labels = {
        c.case_id: f"{c.case_id}  |  {c.label}  |  {c.typology or 'no typology'}  |  "
        f"{c.n_nodes} accounts, {c.n_edges} transactions"
        for c in cases
    }
    case_id = st.selectbox(
        f"Test-split case ({len(cases)} shown)", list(labels), format_func=labels.__getitem__
    )
    chosen = next(c for c in cases if c.case_id == case_id)
    return mode, chosen, str(case_id)


def section_account(mode: str, source: Any) -> str | None:
    """Render the account selector.

    Args:
        mode: The input mode.
        source: The parsed upload or the held-out case summary.

    Returns:
        The account to investigate, or None when there is none to choose.
    """
    st.header("2. Account")
    if mode == MODE_UPLOAD:
        accounts = list_accounts(source.graph, top=500)
        default = SAMPLE_FOCAL if any(a.account == SAMPLE_FOCAL for a in accounts) else None
    else:
        with st.spinner("Loading case..."):
            accounts = list_accounts(_store().load_case(source.case_id))
        default = source.seed_node if any(a.account == source.seed_node for a in accounts) else None
    if not accounts:
        st.error("No accounts found.")
        return None
    names = [a.account for a in accounts]
    by_name = {a.account: a for a in accounts}
    return str(
        st.selectbox(
            "Account to investigate (busiest first)",
            names,
            index=names.index(default) if default else 0,
            format_func=lambda n: (
                f"{n}  |  {by_name[n].n_counterparties} counterparties, "
                f"{by_name[n].n_transactions} transactions"
                + ("  |  case seed" if mode == MODE_HELDOUT and n == source.seed_node else "")
            ),
        )
    )


def run_analysis(mode: str, source: Any, account: str) -> None:
    """Analyse the chosen account with progress feedback and store the result.

    Args:
        mode: The input mode.
        source: The parsed upload or the held-out case summary.
        account: The account.
    """
    scorer = _scorer()
    with st.status("Analysing transactions...", expanded=True) as status:
        bar = st.progress(0.0, text="Starting")
        try:
            if mode == MODE_UPLOAD:
                bar.progress(0.15, text="Indexing the graph")
                key = source.graph.graph_id
                if st.session_state.get("index_key") != key:
                    st.session_state["index"] = build_index(source.graph)
                    st.session_state["index_key"] = key
                bar.progress(0.4, text="Cutting the case around the account")
                analysis = analyse(
                    source.graph,
                    account,
                    scorer=scorer,
                    index=st.session_state["index"],
                    source="upload",
                )
            else:
                store = _store()
                bar.progress(0.3, text="Loading the stored test case")
                if account == source.seed_node:
                    analysis = load_dataset_case(source.case_id, store=store, scorer=scorer)
                else:
                    analysis = analyse(
                        store.load_case(source.case_id), account, scorer=scorer, source="dataset"
                    )
            bar.progress(0.9, text="Extracting facts and scoring")
        except (ValueError, FileNotFoundError, KeyError) as exc:
            status.update(label="Analysis failed", state="error")
            st.error(str(exc))
            return
        bar.progress(1.0, text="Done")
        status.update(label="Analysis complete", state="complete", expanded=False)
    _clear_results()
    st.session_state["analysis"] = analysis
    st.session_state["analysis_key"] = _source_id(mode, source, account)
    st.session_state["analysis_input"] = (mode, source, account)


def section_results(analysis: Analysis) -> None:
    """Render the graph, statistics and model score.

    Args:
        analysis: The investigation.
    """
    st.header("4. Results")
    for note in analysis.notes:
        st.caption(note)
    stats = analysis.stats
    cols = st.columns(4)
    cols[0].metric("Accounts", stats.n_accounts)
    cols[1].metric("Transactions", stats.n_transactions)
    cols[2].metric(
        "Counterparties in / out", f"{stats.n_counterparties_in} / " f"{stats.n_counterparties_out}"
    )
    cols[3].metric("Span (hours)", "n/a" if stats.span_hours is None else f"{stats.span_hours:g}")

    score = analysis.score
    if score.score is None:
        st.metric("Model score", "unavailable")
        st.caption(f"No score: {score.reason or 'no scorer'}.")
    else:
        st.metric("Model score", f"{score.score:.3f}")
        if score.model_version:
            st.caption(f"Encoder: {score.model_version}")
        if score.note:
            st.caption(score.note)
    st.caption(SCORE_CAPTION)

    st.subheader("Transaction graph")
    st.caption("Red node = focal account. Hover an edge for amount, currency and time.")
    components.html(graph_html(analysis), height=590, scrolling=False)

    st.subheader("Statistics per currency")
    st.caption("Totals are within one currency only; nothing is summed across currencies.")
    c1, c2, c3 = st.columns(3)
    for column, title, rows in (
        (c1, "Whole case (paid)", stats.case_by_currency),
        (c2, "Focal inflow", stats.focal_inflow),
        (c3, "Focal outflow", stats.focal_outflow),
    ):
        with column:
            st.markdown(f"**{title}**")
            if rows:
                st.dataframe(rows, hide_index=True, use_container_width=True)
            else:
                st.write("None.")
    if stats.patterns:
        st.markdown("**Detected patterns:** " + ", ".join(p.name for p in stats.patterns))


def _available_precomputed(analysis: Analysis, system: str) -> PrecomputedGenerator | None:
    """Return a precomputed generator when one is legitimate for this analysis.

    Args:
        analysis: The investigation.
        system: The LLM system.

    Returns:
        A generator only for an unmodified held-out dataset case with a cached narrative;
        never for an upload.
    """
    inp = st.session_state.get("analysis_input")
    if analysis.source != "dataset" or inp is None:
        return None
    _, source, account = inp
    if account != getattr(source, "seed_node", None):
        return None
    artifacts = _paths().artifacts_dir
    if artifacts is None:
        return None
    gen = PrecomputedGenerator(artifacts / "demo" / "precomputed.jsonl", system)
    return gen if gen.has(analysis.case_id) else None


def _server_status(url: str) -> bool:
    """Show the inference server's reachability with a re-check button.

    Args:
        url: The generator server URL.

    Returns:
        Whether the server answered its health check.
    """
    if "health" not in st.session_state or st.session_state.get("health_url") != url:
        st.session_state["health"] = check_health(url)
        st.session_state["health_url"] = url
    up, detail = st.session_state["health"]
    hcol, bcol = st.columns([4, 1])
    with hcol:
        if up:
            st.success(f"Inference server reachable at {url}: {detail}")
        else:
            st.warning(f"Inference server unreachable at {url} ({detail}). Template still works.")
    with bcol:
        if st.button("Re-check server"):
            st.session_state["health"] = check_health(url)
            st.rerun()
    return bool(up)


def _choose_generator(
    analysis: Analysis, method: str, url: str, up: bool
) -> tuple[Any, bool, bool]:
    """Pick the generator for a method, falling back to precomputed output when legitimate.

    Args:
        analysis: The investigation.
        method: The chosen method.
        url: The generator server URL.
        up: Whether the server is reachable.

    Returns:
        ``(generator, use_precomputed, can_run)``.
    """
    if method == "Template":
        return "template", False, True
    assert method in SYSTEMS
    if up:
        return RemoteLLMGenerator(url, method), False, True
    if _fresh_health(url):
        return RemoteLLMGenerator(url, method), False, True
    pre = _available_precomputed(analysis, method)
    if pre is not None:
        st.warning(
            f"The server is unreachable. A {method} narrative exists for this "
            f"held-out case: {PRECOMPUTED_LABEL}."
        )
        return pre, True, True
    reason = (
        "uploads are never served precomputed output"
        if analysis.source != "dataset"
        else "no precomputed narrative exists for this case and system"
    )
    st.error(f"{method} needs the GPU server, which is unreachable; {reason}.")
    return "template", False, False


def _connection_fallback(
    analysis: Analysis, narrative: Narrative, generator: Any, method: str, url: str
) -> Narrative | None:
    """Serve precomputed output after a remote connection failure confirmed by a fresh check.

    Args:
        analysis: The investigation.
        narrative: The failed remote narrative.
        generator: The generator that produced it.
        method: The chosen method.
        url: The generator server URL.

    Returns:
        A precomputed narrative, or None when the failure was not a connection error, the
        fresh health check says the server is up, or no legitimate precomputed output exists.
    """
    if not isinstance(generator, RemoteLLMGenerator) or not narrative.error:
        return None
    if "could not reach the inference server" not in narrative.error:
        return None
    if _fresh_health(url):
        return None
    pre = _available_precomputed(analysis, method)
    return generate(analysis, pre) if pre is not None else None


def _run_generation(analysis: Analysis, generator: Any, method: str, url: str = "") -> None:
    """Generate, verify and store the results in the session state.

    Args:
        analysis: The investigation.
        generator: The generator to run.
        method: The chosen method, for the status text.
        url: The generator server URL, for the post-failure health re-check.
    """
    with st.status("Generating and verifying...", expanded=True) as status:
        st.write(f"Generating with {method}")
        narrative = generate(analysis, generator)
        fallback = _connection_fallback(analysis, narrative, generator, method, url)
        if fallback is not None:
            st.warning(f"The server became unreachable; {PRECOMPUTED_LABEL}.")
            narrative = fallback
        st.session_state["result_method"] = (method, narrative.system)
        if narrative.error or not narrative.text.strip():
            status.update(label="Generation failed", state="error")
            st.session_state["narrative"] = narrative
            st.session_state.pop("verification", None)
            st.session_state.pop("bundle", None)
        else:
            st.write("Verifying every claim against the fact record")
            verification = verify(analysis, narrative)
            st.session_state["narrative"] = narrative
            st.session_state["verification"] = verification
            st.session_state["bundle"] = export_bundle(analysis, narrative, verification)
            status.update(label="Done", state="complete", expanded=False)


def section_generate(analysis: Analysis) -> None:
    """Render the generation controls, generate on request and auto-verify.

    Args:
        analysis: The investigation.
    """
    st.header("5. Generate SAR")
    url = generator_url()
    up = _server_status(url)

    method = st.radio(
        "Method",
        METHODS,
        horizontal=True,
        format_func=lambda m: m,
        key="method",
        help="; ".join(f"{k}: {v}" for k, v in METHOD_HELP.items()),
    )
    st.caption(METHOD_HELP[method])
    _drop_stale_results(method)

    generator, use_precomputed, can_run = _choose_generator(analysis, method, url, up)

    if st.button(
        "Use precomputed output" if use_precomputed else "Generate SAR",
        type="primary",
        disabled=not can_run,
    ):
        _run_generation(analysis, generator, method, url)

    narrative = st.session_state.get("narrative")
    if narrative is not None:
        _show_narrative(narrative)
        verification = st.session_state.get("verification")
        if verification is not None:
            section_verification(verification)
            section_downloads()


def _show_narrative(narrative: Narrative) -> None:
    """Show the generated narrative with its provenance.

    Args:
        narrative: The narrative, possibly a failure.
    """
    if narrative.error:
        st.error(f"Generation failed: {narrative.error}")
        return
    if narrative.precomputed:
        st.warning(PRECOMPUTED_LABEL)
    latency = f", {narrative.latency_s:.1f}s" if narrative.latency_s else ""
    st.subheader(f"Draft narrative ({narrative.system}, {narrative.method}{latency})")
    st.text_area(
        "Narrative", narrative.text, height=300, disabled=True, label_visibility="collapsed"
    )
    st.caption("Draft for investigator review. Not for filing.")


def _show_verdict(verification: Verification) -> None:
    """Show the zero-hallucination verdict, or inconclusive when nothing was checkable.

    Args:
        verification: The checker's verdict.
    """
    if verification.n_claims == 0:
        st.warning(
            "Verification inconclusive: no checkable claims were extracted from this narrative."
        )
    elif verification.zhr == 1:
        st.success("Zero-hallucination: YES. No claim contradicts the fact record.")
    else:
        st.error("Zero-hallucination: NO. At least one claim contradicts the fact record.")


def section_verification(verification: Verification) -> None:
    """Show the claims table, counts, omissions and the zero-hallucination result.

    Args:
        verification: The checker's verdict.
    """
    st.header("6. Verification")
    _show_verdict(verification)
    if verification.critical_error:
        st.error("Critical error: the narrative carries a guilt, regulatory or entity finding.")
    cols = st.columns(4)
    cols[0].metric("Claims", verification.n_claims)
    cols[1].metric("Supported", verification.n_supported)
    cols[2].metric("Contradicted", verification.n_contradicted)
    cols[3].metric("Unverifiable", verification.n_unverifiable)

    st.subheader("Claims")
    st.dataframe(
        [
            {
                "claim": c.text,
                "field": c.field_path or "",
                "verdict": _verdict_icon(c.verdict),
                "class": c.hallucination_class or "",
                "reason": c.reason,
            }
            for c in verification.claims
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Omissions")
    if verification.omissions:
        h9 = [o for o in verification.omissions if o.hallucination_class == "H9"]
        if h9:
            st.warning(
                f"{len(h9)} exculpatory omission(s) (H9): the narrative leaves out facts that "
                "weaken the suspicion."
            )
        st.dataframe(
            [
                {
                    "kind": o.kind,
                    "field": o.field_path,
                    "class": o.hallucination_class or "",
                    "why it matters": o.description,
                }
                for o in verification.omissions
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.write("No omissions found.")


def section_downloads() -> None:
    """Offer the three export files."""
    st.header("7. Downloads")
    bundle = st.session_state.get("bundle")
    if not bundle:
        return
    mimes = {
        "sar.txt": "text/plain",
        "investigation.json": "application/json",
        "claims.csv": "text/csv",
    }
    for column, (name, content) in zip(st.columns(len(bundle)), bundle.items(), strict=True):
        column.download_button(name, content, file_name=name, mime=mimes.get(name, "text/plain"))


# -------------------------------------------------------------------- main ---


def main() -> None:
    """Lay out the page top to bottom."""
    st.set_page_config(page_title="Graph2Text AML", layout="wide")
    st.title("Graph2Text AML - transaction investigation")
    st.caption(
        "Select transactions, analyse an account, draft a SAR narrative and check it against "
        "the facts. The output is a draft for an investigator, not a finding."
    )
    selection = section_input()
    if selection is None:
        _clear_analysis()
        return
    mode, source, _ = selection
    account = section_account(mode, source)
    if account is None:
        _clear_analysis()
        return

    st.header("3. Analyse")
    scorer = _scorer()
    # Duck-typed: st.cache_resource keeps the scorer across a module reload, after which
    # isinstance against the reloaded class is False.
    checkpoint = getattr(scorer, "checkpoint", None)
    if checkpoint is None:
        reason = getattr(scorer, "reason", "no encoder checkpoint is configured")
        st.caption(f"No model score will be produced: {reason}.")
    else:
        st.caption(f"Scoring with encoder checkpoint {checkpoint}.")
    current = _source_id(mode, source, account)
    changed = (
        st.session_state.get("analysis") is not None
        and st.session_state.get("analysis_key") != current
    )
    if changed:
        _clear_analysis()
    if st.button("Analyse Transactions", type="primary"):
        run_analysis(mode, source, account)
        changed = False

    analysis = st.session_state.get("analysis")
    if analysis is None:
        if changed:
            st.info("The input changed since the last analysis. Click Analyse Transactions again.")
        return
    section_results(analysis)
    section_generate(analysis)


main()
