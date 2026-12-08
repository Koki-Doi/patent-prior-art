import json
import os
import unittest
from datetime import date
from unittest.mock import patch

import httpx
from openai import AzureOpenAI, OpenAI

from patent_research.azure import AzureModel
from patent_research.cli import ep_number
from patent_research.models import (
    Finding, FollowupQueries, ModelComparison, ModelResponseError, Passage, Patent, ResearchPlan,
    SearchQuery, publication_timing,
)
from patent_research.report import render_report
from patent_research.sources import OpsClient, SearchResult, SourceError
from patent_research.workflow import PatentResearch, add_candidate, select_passages, verify_findings


RECORD = """<exchange-document country="JP" doc-number="2018123456" kind="A" family-id="1000">
  <bibliographic-data>
    <publication-reference><document-id document-id-type="docdb"><country>JP</country>
      <doc-number>2018123456</doc-number><kind>A</kind><date>20181120</date>
    </document-id></publication-reference>
    <priority-claims><priority-claim><document-id><date>20170520</date></document-id></priority-claim></priority-claims>
    <invention-title lang="en">Windshield heating controller</invention-title>
  </bibliographic-data>
  {abstract}
</exchange-document>"""


class ResearchTest(unittest.TestCase):
    def test_publication_date_boundary_and_missing_date(self):
        reference = date(2020, 1, 1)
        for published, status in (
            (date(2019, 12, 31), "基準日前"), (reference, "基準日当日"),
            (date(2020, 1, 2), "基準日後"), (None, "公開日不明"),
        ):
            patent = Patent(publication_number="JP2020123456A", title="例", publication_date=published, priority_date=date(2017, 1, 1))
            self.assertEqual(publication_timing(patent, reference), status)

    def test_evidence_requires_excerpt_from_identified_passage(self):
        passages = [Passage(location="請求項 1", text="First verified passage."), Passage(location="段落 0002", text="Different verified passage.")]
        model = ModelComparison(findings=[
            Finding(element=1, status="match", passage=1, quote="First  verified passage."),
            Finding(element=2, status="match", passage=1, quote="Different verified passage."),
            Finding(element=3, status="partial", passage=2, quote="Phrase absent from text."),
        ])
        results = verify_findings(model, passages, 4)
        self.assertEqual([result.status for result in results], ["match", "unconfirmed", "unconfirmed", "unconfirmed"])
        self.assertEqual(results[0].location, "請求項 1")
        self.assertEqual(results[0].quote, "First verified passage.")
        self.assertTrue(all(not result.quote for result in results[1:]))

    def test_short_ep_number_merges_publication_and_preserves_provenance(self):
        self.assertEqual(ep_number("EP 1 A1"), "EP0000001A1")
        imported = Patent(
            publication_number="EP 123456 A1", title="Example", publication_date=date(2021, 1, 1),
            url="https://example.org/import",
            passages=[Passage(location="要約", text="Imported excerpt.", source="Caller-supplied label")],
        )
        official = Patent(
            publication_number="EP0123456A1", title="Example", publication_date=date(2019, 1, 1),
            url="https://data.epo.org/publication-server/example",
            passages=[Passage(location="請求項 1", text="Official excerpt.")],
        )
        candidates = {}
        add_candidate(candidates, imported, "取込資料")
        add_candidate(candidates, official, "欧州公報サーバー（番号指定）")
        add_candidate(candidates, official, "欧州公報サーバー（番号指定）")
        self.assertEqual(list(candidates), ["EP0123456A1"])
        patent = candidates["EP0123456A1"].patent
        self.assertEqual(patent.publication_date, official.publication_date)
        self.assertEqual(patent.source_url, official.source_url)
        self.assertEqual([p.source for p in patent.passages], ["取込資料", "欧州公報サーバー（番号指定）"])
        match = ModelComparison(findings=[Finding(element=1, status="match", passage=2, quote="Official excerpt.")])
        self.assertEqual(verify_findings(match, patent.passages, 1)[0].source, "欧州公報サーバー（番号指定）")

    def test_late_keyword_is_kept_in_original_passage(self):
        passage = Passage(location="段落 0016", text="背景説明。" * 2000 + "終端では着霜ゾーンに通電する。", source="取込資料")
        excerpts = select_passages([passage], (set(), {"着霜ゾーン"}))
        self.assertIn("終端では着霜ゾーンに通電する。", excerpts[0].text)
        self.assertEqual((excerpts[0].location, excerpts[0].source), ("段落 0016", "取込資料"))
        self.assertTrue(all(excerpt.text in passage.text for excerpt in excerpts))

    def test_ops_second_search_and_missing_abstract_through_report(self):
        requests = []

        def ops_handler(request):
            requests.append(request)
            if request.method == "POST":
                self.assertTrue(request.headers["Authorization"].startswith("Basic "))
                return httpx.Response(200, json={"access_token": "token"})
            self.assertEqual(request.headers["Authorization"], "Bearer token")
            if request.url.path.endswith("/search/biblio"):
                self.assertEqual(request.url.params["Range"], "1-12")
                self.assertIn("pd < 20200101", request.url.params["q"])
                self.assertIn("pn=JP", request.url.params["q"])
                if "heating" in request.url.params["q"]:
                    record = RECORD.format(abstract="")
                    return httpx.Response(200, text=(
                        '<ops:world-patent-data xmlns:ops="http://ops.epo.org" xmlns="http://www.epo.org/exchange">'
                        '<ops:biblio-search total-result-count="1"><ops:search-result>'
                        f"<exchange-documents>{record}</exchange-documents>"
                        "</ops:search-result></ops:biblio-search></ops:world-patent-data>"
                    ))
                return httpx.Response(404, text="<fault><code>CLIENT.NotFound</code><message>No results found</message></fault>")
            self.assertTrue(request.url.path.endswith("/publication/docdb/JP.2018123456.A/abstract"))
            record = RECORD.format(abstract='<abstract lang="en"><p>Individually heat each zone.</p></abstract>')
            return httpx.Response(200, text=f"<exchange-documents>{record}</exchange-documents>")

        first = SearchQuery(terms=["heating"], japanese=["加熱"], purpose="加熱方式")
        second = SearchQuery(terms=["defrost"], japanese=["除霜"], purpose="関連技術")

        class StubModel:
            def ask(self, schema, instruction, payload):
                if schema is ResearchPlan:
                    return ResearchPlan(elements=["個別に加熱する"], queries=[first])
                if schema is FollowupQueries:
                    return FollowupQueries(queries=[second])
                return ModelComparison(findings=[
                    Finding(element=1, status="match", passage=1, quote=payload["箇所"][0]["text"]),
                ])

        with httpx.Client(transport=httpx.MockTransport(ops_handler)) as http:
            state = PatentResearch(
                StubModel(), ops=OpsClient(http, "key", "secret"), eps=None, imported=[],
                ep_numbers=[], plan_only=False, review_limit=8, progress=lambda _: None,
            ).run("個別に加熱する", date(2020, 1, 1), ("JP",))
        self.assertEqual(len(requests), 4)
        self.assertEqual([(query.round, query.total) for query in state["queries"]], [(1, 1), (2, 0)])
        candidate = state["candidates"]["JP2018123456A"]
        self.assertEqual(candidate.patent.publication_date, date(2018, 11, 20))
        self.assertEqual(candidate.patent.priority_date, date(2017, 5, 20))
        self.assertEqual(candidate.findings[0].location, "要約")
        self.assertIn("Individually heat each zone.", render_report(state))

    def test_generic_ops_404_is_not_reported_as_zero_results(self):
        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(
            404, text="<fault><code>CLIENT.NotFound</code><message>Resource not found</message></fault>",
        ))) as http:
            ops = OpsClient(http, "key", "secret")
            ops.token = "token"
            with self.assertRaisesRegex(SourceError, "HTTP 404"):
                ops.search('ta="heat"')

    def test_comparison_uses_remaining_slots_and_continues_after_document_error(self):
        query = SearchQuery(terms=["heating"], japanese=["加熱"], purpose="加熱方式")
        numbers = [f"JP201812345{index}A" for index in range(4)]
        records = [
            Patent(publication_number=number, publication_date=date(2018, 1, 1), title="Heating control",
                   family_id=family, passages=[Passage(location="要約", text="Individually heat each zone.")])
            for number, family in zip(numbers, ("same", "same", "another", "last"))
        ]
        calls = []

        class StubOps:
            def search(self, _):
                return SearchResult(records, len(records))

        class StubModel:
            def ask(self, schema, instruction, payload):
                if schema is ResearchPlan:
                    return ResearchPlan(elements=["個別に加熱する"], queries=[query])
                if schema is FollowupQueries:
                    return FollowupQueries(queries=[])
                calls.append(payload["公報番号"])
                if payload["公報番号"] == numbers[2]:
                    raise ModelResponseError("公報固有の照合エラー")
                return ModelComparison(findings=[])

        state = PatentResearch(
            StubModel(), ops=StubOps(), eps=None, imported=[], ep_numbers=[],
            plan_only=False, review_limit=4, progress=lambda _: None,
        ).run("構成要件", date(2020, 1, 1), ())
        self.assertEqual(calls, [numbers[i] for i in (0, 2, 3, 1)])
        self.assertFalse(state["candidates"][numbers[2]].compared)
        self.assertTrue(state["candidates"][numbers[1]].compared)
        self.assertIn(numbers[2], state["notices"][0])

    def test_azure_api_key_v1_and_versioned_routes(self):
        deployment = "company-patent-model"
        endpoint = "https://tenant.openai.azure.com"
        for version, expected_path, header in (
            ("", "/openai/v1/chat/completions", "Authorization"),
            ("2024-10-21", f"/openai/deployments/{deployment}/chat/completions", "api-key"),
        ):
            with self.subTest(api_version=version):
                calls = []

                def handler(request):
                    calls.append(request)
                    self.assertEqual(request.url.path, expected_path)
                    self.assertIn("mock-test-key", request.headers[header])
                    self.assertEqual(request.url.params.get("api-version"), version or None)
                    request_json = json.loads(request.content)
                    self.assertEqual(request_json["model"], deployment)
                    self.assertEqual(request_json["response_format"], {"type": "json_object"})
                    value = {
                        "id": "mock", "object": "chat.completion", "created": 1, "model": deployment,
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"queries": []}'}}],
                    }
                    return httpx.Response(200, json=value)

                def client(factory, **kwargs):
                    return factory(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))

                with (
                    patch.dict(os.environ, {
                        "AZURE_OPENAI_ENDPOINT": endpoint, "AZURE_OPENAI_DEPLOYMENT": deployment,
                        "AZURE_OPENAI_API_KEY": "mock-test-key", "AZURE_OPENAI_API_VERSION": version,
                    }),
                    patch("patent_research.azure.OpenAI", side_effect=lambda **kwargs: client(OpenAI, **kwargs)),
                    patch("patent_research.azure.AzureOpenAI", side_effect=lambda **kwargs: client(AzureOpenAI, **kwargs)),
                    AzureModel() as model,
                ):
                    self.assertEqual(model.ask(FollowupQueries, "Return JSON", {}).queries, [])
                self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
