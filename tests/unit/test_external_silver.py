"""The external Silver subset: D-120 case ordering, output containment, per-teacher counts."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from tests import factories

from g2t_aml.corpus.bronze.renderer import render_bronze
from g2t_aml.corpus.silver.api_client import ScriptedTeacher, TeacherSpec
from g2t_aml.corpus.silver.generate import CaseInput
from g2t_aml.experiments.external.silver_subset import (
    build_silver_subset,
    select_train_case_ids,
)
from g2t_aml.facts.extractor import extract_facts
from g2t_aml.facts.vocab import load_vocabulary

SPEC_A = TeacherSpec(
    key="haiku", family="anthropic", provider="external_callable", model="claude-haiku-5-5"
)
SPEC_B = TeacherSpec(
    key="terra", family="openai", provider="external_callable", model="gpt-6.1-terra"
)

#: The Silver config values the build reads, as in configs/corpus/silver.yaml.
CFG = OmegaConf.create(
    {
        "tier": "silver",
        "tokenizer": "heuristic-bpe-v1",
        "min_nodes": 2,
        "generation": {
            "min_words": 130,
            "max_words": 260,
            "max_repair_attempts": 2,
            "concurrency": 2,
        },
        "verification": {
            "max_unverifiable_rate": 0.05,
            "min_fact_recall": 0.95,
            "gate_sample_size": 500,
            "max_discard_rate": 0.15,
        },
        "quality": {
            "dedup_jaccard": 0.85,
            "bronze_verbatim_jaccard": 0.90,
            "min_sections": 3,
            "min_section_words": 12,
            "max_ngram_repeats": 3,
            "min_type_token_ratio": 0.35,
        },
    }
)


@pytest.fixture(scope="module")
def vocab():
    return load_vocabulary()


@pytest.fixture(scope="module")
def cases(vocab):
    facts = extract_facts(
        factories.as_laundering_stream(factories.fan_out_case(width=6), "fan_out")
    )
    base = CaseInput(
        case_id=facts.case_id,
        split="train",
        facts=facts,
        bronze=render_bronze(facts, vocabulary=vocab),
    )
    return [dataclasses.replace(base, case_id=f"case-{i:02d}") for i in range(6)]


def _write_bronze(path: Path, rows: list[tuple[str, str]]) -> None:
    path.write_text(
        "".join(json.dumps({"case_id": c, "split": s}) + "\n" for c, s in rows),
        encoding="utf-8",
    )


class TestSelection:
    def test_prefix_property_and_d120_order(self, tmp_path: Path) -> None:
        rows = [(f"{h}", "train") for h in ("e5", "09", "c3", "7a", "b1", "22", "f0")]
        rows += [("00", "test"), ("01", "val")]  # sort before every train id, must not leak in
        _write_bronze(tmp_path / "bronze.jsonl", rows)
        three = select_train_case_ids(tmp_path / "bronze.jsonl", 3)
        five = select_train_case_ids(tmp_path / "bronze.jsonl", 5)
        everything = select_train_case_ids(tmp_path / "bronze.jsonl", 0)
        assert five[:3] == three
        assert three == ["09", "22", "7a"]
        assert everything == sorted(everything)
        assert len(everything) == 7

    def test_duplicate_records_do_not_shift_the_prefix(self, tmp_path: Path) -> None:
        """A case with several records (e.g. variants) is one case; counting it twice
        would make the subset smaller than limit_train."""
        _write_bronze(tmp_path / "b.jsonl", [("a", "train"), ("a", "train"), ("b", "train")])
        assert select_train_case_ids(tmp_path / "b.jsonl", 2) == ["a", "b"]


class TestBuild:
    def _teachers(self, cases):
        text = cases[0].bronze.text
        return {
            "haiku": ScriptedTeacher(SPEC_A, lambda p, c, k, a: text),
            "terra": ScriptedTeacher(SPEC_B, lambda p, c, k, a: text),
        }

    def test_outputs_stay_in_out_dir_and_summary_counts_per_teacher(
        self, tmp_path: Path, cases, vocab
    ) -> None:
        out_dir = tmp_path / "run"
        before = set(tmp_path.rglob("*"))
        summary = build_silver_subset(
            self._teachers(cases),
            cases=cases,
            out_dir=out_dir,
            cfg_corpus=CFG,
            split_manifest={c.case_id: c.split for c in cases},
            graph_ref_for=lambda case_id: "store#x",
            repo_root=tmp_path,
            vocabulary=vocab,
        )
        created = set(tmp_path.rglob("*")) - before
        assert created and all(out_dir in p.parents or p == out_dir for p in created)
        for name in ("silver.jsonl", "run_context.json", "summary.json"):
            assert (out_dir / name).is_file()

        assert summary.n_cases == 6
        assert set(summary.per_teacher) == {"haiku", "terra"}
        assigned = {k: v["assigned"] for k, v in summary.per_teacher.items()}
        assert sum(assigned.values()) == 6
        assert abs(assigned["haiku"] - assigned["terra"]) <= 1
        for stats in summary.per_teacher.values():
            assert stats["accepted"] + stats["discarded"] == stats["attempted"] == stats["assigned"]
        assert summary.model_served["haiku"] == {"claude-haiku-5-5": assigned["haiku"]}
        assert summary.model_served["terra"] == {"gpt-6.1-terra": assigned["terra"]}

        on_disk = json.loads((out_dir / "summary.json").read_text())
        assert on_disk["per_teacher"] == summary.per_teacher
        records = [
            json.loads(line) for line in (out_dir / "silver.jsonl").read_text().splitlines() if line
        ]
        assert {r["generator"]["model_served"] for r in records} <= {
            "claude-haiku-5-5",
            "gpt-6.1-terra",
        }

    def test_refuses_to_overwrite_a_previous_run(self, tmp_path: Path, cases, vocab) -> None:
        kwargs = {
            "cases": cases,
            "out_dir": tmp_path / "run",
            "cfg_corpus": CFG,
            "split_manifest": {c.case_id: c.split for c in cases},
            "graph_ref_for": lambda case_id: "store#x",
            "repo_root": tmp_path,
            "vocabulary": vocab,
        }
        build_silver_subset(self._teachers(cases), **kwargs)
        with pytest.raises(FileExistsError):
            build_silver_subset(self._teachers(cases), **kwargs)

    def test_two_families_are_required(self, tmp_path: Path, cases, vocab) -> None:
        same_family = dataclasses.replace(SPEC_B, family=SPEC_A.family)
        text = cases[0].bronze.text
        teachers = {
            "haiku": ScriptedTeacher(SPEC_A, lambda p, c, k, a: text),
            "terra": ScriptedTeacher(same_family, lambda p, c, k, a: text),
        }
        with pytest.raises(ValueError, match="two different families"):
            build_silver_subset(
                teachers,
                cases=cases,
                out_dir=tmp_path / "run",
                cfg_corpus=CFG,
                split_manifest={},
                graph_ref_for=lambda case_id: "store#x",
                repo_root=tmp_path,
                vocabulary=vocab,
            )
