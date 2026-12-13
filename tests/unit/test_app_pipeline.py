"""One investigation end to end: upload -> case -> facts -> template -> verification -> bundle."""

from __future__ import annotations

import csv
import io
import json

import polars as pl
import pytest

from g2t_aml.app.pipeline import (
    WINDOW_MAX_HOURS,
    WINDOW_PAD_HOURS,
    DatasetStore,
    EncoderScorer,
    NullScorer,
    analyse,
    build_index,
    export_bundle,
    generate,
    list_accounts,
    load_dataset_case,
    resolve_paths,
    verify,
)
from g2t_aml.app.results import Narrative, ScoreResult
from g2t_aml.app.upload import load_upload, write_sample_csv
from g2t_aml.data.canonical import CanonicalGraph
from g2t_aml.data.case_extraction import ExtractionParams, GraphIndex, TimeWindow, cut_case
from g2t_aml.data.case_sampling import CaseCollection, CaseRecord, SamplingParams
from g2t_aml.facts.schema import Unavailable

FOCAL = "011|8SYN0001A"


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    return load_upload(write_sample_csv(tmp_path_factory.mktemp("up") / "sample.csv"))


@pytest.fixture(scope="module")
def index(graph):
    return build_index(graph)


@pytest.fixture(scope="module")
def analysis(graph, index):
    return analyse(graph, FOCAL, index=index)


def test_window_constants_still_equal_phase_2s_published_defaults():
    defaults = SamplingParams()
    assert defaults.window_pad_hours == WINDOW_PAD_HOURS
    assert defaults.max_window_hours == WINDOW_MAX_HOURS


def test_the_busiest_account_is_listed_first_and_degree_counts_counterparties(graph):
    accounts = list_accounts(graph)
    assert accounts[0].account == FOCAL
    assert accounts[0].n_counterparties == 11
    assert accounts[0].n_sent == 8 and accounts[0].n_received == 3
    assert len(list_accounts(graph, top=3)) == 3
    json.dumps([a.to_dict() for a in accounts])


def test_analysis_describes_the_focal_account_and_withdraws_labels(analysis):
    facts = analysis.facts
    assert analysis.focal_account == FOCAL
    assert facts.entity_inventory.focal_id == FOCAL
    assert analysis.source == "upload"
    # No ground truth was uploaded, so the fact layer must say so rather than say "none".
    assert isinstance(facts.labels, Unavailable)
    assert facts.typology.source == "inferred"
    assert facts.dataset == "user_upload"
    assert analysis.case.label is None
    assert analysis.provenance["extraction_method"] == "constructed"
    assert analysis.provenance["k_hops"] == 2 and analysis.provenance["n_max"] == 150
    names = {p.name for p in analysis.stats.patterns}
    assert {"fan_out", "fan_in"} <= names
    assert analysis.window["rule"].startswith("focal_activity_extent")


def test_display_stats_never_sum_across_currencies():
    text = (
        "source,target,amount,currency,timestamp\n"
        "ACCT-000002,ACCT-000001,100,US Dollar,2022-09-01 10:00\n"
        "ACCT-000003,ACCT-000001,50,US Dollar,2022-09-01 10:30\n"
        "ACCT-000001,ACCT-000004,70,Euro,2022-09-01 11:00\n"
        "ACCT-000001,ACCT-000005,30,Euro,2022-09-01 11:30\n"
        "ACCT-000001,ACCT-000001,5,US Dollar,2022-09-01 12:00\n"
    )
    from g2t_aml.app.upload import parse_transactions

    graph = parse_transactions(text).graph
    stats = analyse(graph, "ACCT-000001").stats
    assert stats.focal_inflow == [{"currency": "US Dollar", "n_transactions": 2, "total": 150.0}]
    assert stats.focal_outflow == [{"currency": "Euro", "n_transactions": 2, "total": 100.0}]
    assert {r["currency"] for r in stats.case_by_currency} == {"Euro", "US Dollar"}
    assert sum(r["n_transactions"] for r in stats.case_by_currency) == stats.n_transactions == 5
    assert stats.n_self_loops == 1
    assert stats.n_counterparties_in == 2 and stats.n_counterparties_out == 2


def test_sample_case_statistics(analysis):
    assert analysis.stats.n_accounts == 13
    assert analysis.stats.n_transactions == 19
    assert analysis.stats.role == "intermediary" or analysis.stats.role
    assert analysis.stats.time_start < analysis.stats.time_end


def test_analyse_rejects_an_unknown_account(graph, index):
    with pytest.raises(ValueError, match="not in this graph"):
        analyse(graph, "999|NOPE", index=index)


def test_an_explicit_window_is_honoured_and_labelled(graph, index):
    window = TimeWindow(*[__import__("datetime").datetime(2022, 9, 5, h) for h in (9, 12)])
    narrow = analyse(graph, FOCAL, window=window, index=index)
    assert narrow.window["rule"] == "explicit"
    assert narrow.stats.n_transactions < 19


def test_to_dict_is_json_serialisable(analysis):
    payload = json.loads(json.dumps(analysis.to_dict()))
    assert payload["facts"]["case_id"] == analysis.case_id
    assert payload["graph"]["edges"] and payload["graph"]["nodes"]
    assert payload["facts"]["labels"]["available"] is False


def test_template_narrative_is_faithful_for_every_account(graph, index):
    failures = []
    for account in list_accounts(graph):
        a = analyse(graph, account.account, index=index)
        narrative = generate(a, "template")
        assert narrative.error is None, narrative.error
        verification = verify(a, narrative)
        if verification.zhr != 1:
            failures.append(account.account)
    assert not failures


def test_template_on_the_focal_case(analysis):
    narrative = generate(analysis, "template")
    assert narrative.method == "template" and narrative.precomputed is False
    assert FOCAL in narrative.text
    # an upload has no ground truth: the stock "source data labels this case" must not appear
    assert "source data" not in narrative.text.lower()
    assert "inferred" in narrative.text.lower() or "no label" in narrative.text.lower()
    v = verify(analysis, narrative)
    assert v.zhr == 1 and v.n_contradicted == 0
    assert v.n_claims > 10 and v.n_supported >= v.n_claims - v.n_unverifiable
    assert 0.0 <= v.precision <= 1.0 and 0.0 <= v.recall <= 1.0 and 0.0 <= v.f1 <= 1.0
    assert not v.critical_error
    json.dumps(v.to_dict())
    # every claim carries its record value as evidence
    numeric = [c for c in v.claims if c.claim_type == "numeric" and c.field_path]
    assert numeric and all(c.evidence is not None for c in numeric)
    assert all(c.span[0] <= c.span[1] for c in v.claims)


def test_a_fabricated_number_is_caught(analysis):
    text = generate(analysis, "template").text
    assert "sent to 8 distinct counterparties" in text
    forged = Narrative(
        text=text.replace("sent to 8 distinct counterparties", "sent to 9 distinct counterparties"),
        system="forged",
        method="remote_llm",
    )
    v = verify(analysis, forged)
    assert v.zhr == 0 and v.n_contradicted >= 1
    bad = [c for c in v.claims if c.verdict == "contradicted"]
    assert bad and bad[0].hallucination_class == "H2"
    assert any(c["id"] == "H2" for c in v.categories)


def test_a_guilt_overclaim_is_a_critical_error(analysis):
    text = (
        generate(analysis, "template").text
        + " The activity is clearly laundering and the subject is guilty."
    )
    v = verify(analysis, text)
    assert v.zhr == 0 and v.critical_error


def test_an_empty_narrative_is_refused(analysis):
    with pytest.raises(ValueError, match="empty"):
        verify(analysis, "   ")


def test_unknown_generation_method(analysis):
    with pytest.raises(KeyError, match="unknown generation method"):
        generate(analysis, "S1")


def test_export_bundle(analysis):
    narrative = generate(analysis, "template")
    v = verify(analysis, narrative)
    bundle = export_bundle(analysis, narrative, v)
    assert set(bundle) == {"sar.txt", "investigation.json", "claims.csv"}
    assert narrative.text.strip() in bundle["sar.txt"]
    assert "DRAFT" in bundle["sar.txt"] and "PRECOMPUTED" not in bundle["sar.txt"]
    investigation = json.loads(bundle["investigation.json"])
    assert investigation["verification"]["zhr"] == 1
    assert investigation["analysis"]["focal_account"] == FOCAL
    rows = list(csv.DictReader(io.StringIO(bundle["claims.csv"])))
    assert len([r for r in rows if r["kind"] == "claim"]) == v.n_claims
    assert {"verdict", "evidence", "field_path"} <= set(rows[0])


def test_precomputed_narratives_are_flagged_in_the_export(analysis):
    cached = Narrative(text="Cached text.", system="S1", method="precomputed", precomputed=True)
    bundle = export_bundle(analysis, cached, verify(analysis, cached))
    assert "PRECOMPUTED" in bundle["sar.txt"]


# ------------------------------------------------------------------ scoring ---


def test_no_scorer_means_no_score_and_a_reason(analysis):
    assert analysis.score.score is None and analysis.score.reason
    assert analysis.facts.model_signal.gnn_risk_score is None
    assert NullScorer("x").score(analysis.case, FOCAL).reason == "x"


def test_a_missing_checkpoint_gives_a_reason_never_a_number(graph, index, tmp_path):
    a = analyse(graph, FOCAL, index=index, scorer=EncoderScorer(tmp_path / "absent.pt"))
    assert a.score.score is None
    assert "no encoder checkpoint" in a.score.reason
    assert a.facts.model_signal.gnn_risk_score is None


def test_encoder_scorer_is_lazy_and_does_not_import_torch(tmp_path):
    import sys

    before = "torch" in sys.modules
    scorer = EncoderScorer(tmp_path / "nothing.pt")
    assert scorer.name == "encoder"
    assert ("torch" in sys.modules) == before


def test_a_scorer_result_lands_in_the_fact_record(graph, index):
    class Fixed:
        name = "fixed"

        def score(self, case, seed_node):
            return ScoreResult(
                score=0.875,
                model_version="test-v0",
                top_nodes=((seed_node, 0.5),),
                note="out of distribution",
            )

    a = analyse(graph, FOCAL, index=index, scorer=Fixed())
    assert a.score.score == 0.875
    assert a.facts.model_signal.gnn_risk_score == 0.875
    assert a.facts.model_signal.model_version == "test-v0"
    assert "out of distribution" in a.notes


# ------------------------------------------------------------ dataset cases ---


@pytest.fixture(scope="module")
def dataset_store(repo_root, tmp_path_factory):
    from g2t_aml.data.loaders.amlworld import (
        attach_typologies,
        build_account_graph,
        load_patterns,
        load_transactions,
    )

    raw = repo_root / "tests" / "fixtures"
    txns = attach_typologies(
        load_transactions("HI-Small", raw_dir=raw), load_patterns("HI-Small", raw_dir=raw)
    )
    full = build_account_graph(txns, graph_id="amlworld_hi_small", dataset="amlworld_hi_small")
    root = tmp_path_factory.mktemp("store")
    interim, processed = root / "interim", root / "processed"
    full.save(interim / "amlworld_hi_small")

    idx = GraphIndex(full)
    flagged = full.edges.filter(pl.col("is_laundering") & (pl.col("src") != pl.col("dst")))
    seed = flagged["src"][0]
    window = TimeWindow(full.edges["timestamp"].min(), full.edges["timestamp"].max())
    cut = cut_case(full, seed, window, ExtractionParams(), index=idx)
    record = CaseRecord(
        case_id=cut.case_id,
        dataset="amlworld_hi_small",
        seed_node=seed,
        window_start=window.start,
        window_end=window.end,
        case_class="suspicious",
        label=cut.label or "licit",
        typology=None,
        pattern_ids=(),
        n_nodes=int(cut.node_positions.size),
        n_edges=int(cut.edge_positions.size),
        activity_bucket=0,
        motif_best=None,
        motif_score=0.0,
        structural_hash="x",
        provenance=dict(cut.provenance),
    )
    node_ids = idx.nodes["node_id"].gather(cut.node_positions.tolist())
    collection = CaseCollection(
        dataset="amlworld_hi_small",
        records=[record],
        node_membership=pl.DataFrame(
            {
                "case_id": [cut.case_id] * len(node_ids),
                "node_index": cut.node_positions.tolist(),
                "node_id": node_ids.to_list(),
            }
        ),
        edge_membership=pl.DataFrame(
            {
                "case_id": [cut.case_id] * cut.edge_positions.size,
                "edge_index": cut.edge_positions.tolist(),
            }
        ),
        source_manifest_hash="fixture",
    )
    collection.save(processed / "amlworld_hi_small" / "cases")
    return DatasetStore(processed, interim), cut.case_id, seed


def test_a_stored_amlworld_case_loads_with_its_labels(dataset_store):
    store, case_id, seed = dataset_store
    assert store.available()
    listed = store.list_cases()
    assert [c.case_id for c in listed] == [case_id]
    assert (
        store.list_cases(label="licit") == [] or store.list_cases(label="licit")[0].label == "licit"
    )
    a = load_dataset_case(case_id, store=store)
    assert a.source == "dataset" and a.focal_account == seed
    assert not isinstance(a.facts.labels, Unavailable)  # ground truth present
    assert a.score.score is None and "no stored" in a.score.reason
    narrative = generate(a, "template")
    assert narrative.error is None, narrative.error
    assert verify(a, narrative).zhr == 1


def test_a_missing_store_is_a_clear_error(tmp_path):
    store = DatasetStore(tmp_path / "p", tmp_path / "i")
    assert not store.available()
    with pytest.raises(FileNotFoundError, match="make cases"):
        store.collection()
    with pytest.raises(FileNotFoundError, match="make data"):
        store.index()


def test_paths_come_from_the_hydra_config(repo_root):
    paths = resolve_paths(repo_root)
    assert paths.processed_dir == repo_root / "data" / "processed"
    assert paths.checkpoints_dir == repo_root / "artifacts" / "checkpoints"
    assert paths.interim_name == "amlworld_hi_small"


def test_graph_type_is_canonical(graph):
    assert isinstance(graph, CanonicalGraph)
