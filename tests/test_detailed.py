import csv
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx

from patent_research.budget import BudgetExpired, TimeBudget
from patent_research.cli import main, parser
from patent_research.deep import DeepProfile, DeepResearch, Synthesis
from patent_research.literature import CrossrefClient, Literature, LiteratureInput, PublicationInterval
from patent_research.models import DocumentAssessment, Finding, Passage, Patent, ResearchPlan, SearchQuery, SourcePoint
from patent_research.report import report_folder, write_checkpoint, write_reports
from patent_research.sources import SearchResult
from patent_research.workflow import PatentResearch


class FakeClock:
    now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class DetailedModel:
    def ask(self, schema, instruction, payload):
        if schema is ResearchPlan:
            return ResearchPlan(elements=["センサで着霜を検出する"], queries=[
                SearchQuery(terms=["frost sensor"], japanese=["着霜センサ"], purpose="検出回路"),
            ])
        if schema is Synthesis:
            return Synthesis(observations=[], next_checks=[])
        assert schema is DocumentAssessment
        quote = payload["箇所"][0]["text"]
        return DocumentAssessment(
            findings=[Finding(element=1, status="match", passage=1, quote=quote)],
            points=[
                SourcePoint(kind="mechanism", statement="光学センサで着霜を検出する。", passage=1, quote=quote),
                SourcePoint(kind="effect", statement="裏付けのない効果", passage=1, quote="Unverified text."),
            ], distinction="試験温度は原文で確認が必要。",
        )


def patent(index: int) -> Patent:
    return Patent(publication_number=f"US201812340{index}A1", title="Frost sensor",
                  publication_date=date(2018, 5, 1), passages=[Passage(location="請求項 1", text="Optical frost detector.")])


def base(model, budget, *, ops=None, imported=None, pages=1):
    return PatentResearch(model, ops=ops, eps=None, imported=imported or [], ep_numbers=[], plan_only=False,
                          review_limit=20, progress=lambda _: None, budget=budget, patent_pages=pages)


class DetailedResearchTest(unittest.TestCase):
    def test_cli_defaults_and_final_reserve(self):
        args = parser().parse_args(["deep", "--claim", "claim.txt", "--date", "2020-01-01"])
        self.assertEqual((args.minutes, args.rounds, args.patent_pages, args.max_review, args.max_literature), (30, 12, 3, 100, 60))
        clock = FakeClock()
        budget = TimeBudget(1800, clock=clock, delay=clock.advance)
        self.assertEqual(budget.pace(None, 6.1), 0.0)
        self.assertAlmostEqual(budget.pace(0.0, 6.1), 6.1)
        clock.now = 1680.0
        with self.assertRaises(BudgetExpired):
            budget.timeout(30)
        budget.finalizing = True
        self.assertEqual(budget.timeout(30), 30)
        clock.now = 1795.0
        self.assertEqual(budget.timeout(30), 5)

    def test_crossref_retries_throttled_page_within_budget(self):
        clock = FakeClock()
        budget = TimeBudget(60, clock=clock, delay=clock.advance)
        times = []

        def handle(request):
            times.append(clock())
            self.assertEqual(request.url.params["offset"], "5")
            if len(times) == 1:
                return httpx.Response(429, headers={"Retry-After": "6"})
            return httpx.Response(200, json={"message": {"items": [], "total-results": 5}})

        with httpx.Client(transport=httpx.MockTransport(handle)) as http:
            crossref = CrossrefClient(http, budget=budget)
            self.assertEqual(crossref.search("frost detection", date(2020, 1, 1), rows=5, offset=5), ([], 5))
        self.assertEqual(times, [0, 6])

    def test_pages_checkpoint_and_grounded_document_assessments(self):
        call_starts = []
        offsets = []

        class Ops:
            result_limit = 2

            def search(self, query, *, first=1):
                call_starts.append(first)
                return SearchResult([patent(1), patent(2)] if first == 1 else [patent(2), patent(3)], 4)

        class Crossref:
            def search(self, query, cutoff, *, require_abstract, rows, offset):
                offsets.append(offset)
                interval = PublicationInterval("2018-01-01", date(2018, 1, 1), date(2018, 1, 1))
                return [Literature(f"10.5555/source{i}", "Frost imaging", interval, "article", "Optical frost detector.")
                        for i in (range(2) if offset == 0 else [2])], 3

        clock = FakeClock()
        budget = TimeBudget(1800, clock=clock, delay=clock.advance)
        imported = LiteratureInput(doi="10.5555/local", title="Circuit feasibility", year=2018,
                                   passages=[Passage(location="Methods p. 2", text="A frost-sensing optical circuit.")]).work()
        job = DeepResearch(base(DetailedModel(), budget, ops=Ops(), pages=3), Crossref(), rounds=1, literature_limit=10,
                           profile=DeepProfile(budget, literature_rows=2), imported_literature=[imported])

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            folder = report_folder(output)
            state = job.run("着霜検出回路", date(2020, 1, 1), (), checkpoint=lambda snapshot: write_checkpoint(snapshot, folder))
            self.assertEqual(call_starts, [1, 3])
            self.assertEqual(offsets, [0, 2])
            self.assertEqual(len(state["candidates"]), 3)
            self.assertEqual(len(state["literature"]), 4)
            self.assertEqual(state["queries"][0].ranges, [(1, 2, 2), (3, 4, 2)])
            self.assertEqual(len(state["candidates"][patent(1).publication_number].summary.points), 1)
            self.assertIn("調査途中の保存結果", (folder / "report.md").read_text(encoding="utf-8"))
            self.assertEqual(write_reports(state, output, folder=folder), folder)
            report = (folder / "report.md").read_text(encoding="utf-8")
            self.assertIn("請求項・明細書などの抜粋 **3 件**", report)
            self.assertIn("取込本文・抜粋 **1 件**", report)
            self.assertIn("技術構成", report)
            self.assertIn("Methods", report)
            self.assertNotIn("裏付けのない効果", report)
            self.assertNotIn("調査途中の保存結果", report)
            with (folder / "evidence.csv").open(encoding="utf-8-sig", newline="") as rows:
                self.assertEqual(len(list(csv.DictReader(rows))), 7)

    def test_partial_page_is_retained_when_search_time_expires(self):
        clock = FakeClock()
        budget = TimeBudget(60, clock=clock, delay=clock.advance)

        class Ops:
            result_limit = 1

            def search(self, query, *, first=1):
                budget.timeout(20)
                clock.advance(55)
                return SearchResult([patent(1)], 20)

        job = DeepResearch(base(DetailedModel(), budget, ops=Ops(), pages=3), None, rounds=12,
                           literature_limit=0, profile=DeepProfile(budget))
        state = job.run("着霜検出回路", date(2020, 1, 1), ())
        self.assertEqual(len(state["candidates"]), 1)
        self.assertEqual(state["queries"][0].ranges, [(1, 1, 1)])
        self.assertIn("途中まで取得", state["queries"][0].status)
        self.assertIn("時間", state["stop_reason"])
        self.assertEqual(state["elapsed_seconds"], 55)

    def test_interrupt_returns_last_available_state(self):
        class InterruptedModel(DetailedModel):
            def ask(self, schema, instruction, payload):
                if schema is DocumentAssessment:
                    raise KeyboardInterrupt
                return super().ask(schema, instruction, payload)

        budget = TimeBudget(60, clock=FakeClock())
        job = DeepResearch(base(InterruptedModel(), budget, imported=[patent(2)]), None, rounds=1,
                           literature_limit=0, profile=DeepProfile(budget))
        state = job.run("着霜検出回路", date(2020, 1, 1), ())
        self.assertTrue(state["interrupted"])
        self.assertIn(patent(2).publication_number, state["candidates"])
        self.assertIn("中断操作", state["stop_reason"])

    def test_cli_writes_detailed_reports_for_imported_literature(self):
        with tempfile.TemporaryDirectory() as temporary:
            area = Path(temporary)
            claim, papers, output = area / "claim.txt", area / "papers.json", area / "reports"
            claim.write_text("着霜検出回路", encoding="utf-8")
            papers.write_text(json.dumps([{
                "doi": "10.5555/paper", "title": "Optical frost detector", "published": "2018-03-10",
                "passages": [{"location": "Methods p. 3", "text": "Frost is detected by an optical sensor."}],
            }]), encoding="utf-8")
            with (
                patch("patent_research.cli.AzureModel", side_effect=lambda budget: nullcontext(DetailedModel())),
                redirect_stderr(StringIO()) as progress, redirect_stdout(StringIO()),
            ):
                code = main(["deep", "--claim", str(claim), "--date", "2020-01-01", "--out", str(output),
                             "--no-ops", "--no-literature", "--literature-docs", str(papers), "--rounds", "1", "--minutes", "1"])
            self.assertEqual(code, 0)
            self.assertIn("途中経過の保存先", progress.getvalue())
            folder, = output.iterdir()
            self.assertEqual({file.name for file in folder.iterdir()}, {"report.md", "patents.csv", "literature.csv", "evidence.csv"})
            self.assertIn("Frost is detected by an optical sensor.", (folder / "report.md").read_text(encoding="utf-8"))
