import unittest
from datetime import date

import httpx

from patent_research.deep import DeepResearch, NextRound, Observation, Synthesis
from patent_research.literature import CrossrefClient, parse_work, publication_interval
from patent_research.models import Finding, ModelComparison, Passage, Patent, ResearchPlan, SearchQuery
from patent_research.report import render_report
from patent_research.sources import OpsClient, SearchResult, cql_query
from patent_research.workflow import PatentResearch


class DeepResearchTest(unittest.TestCase):
    def test_feedback_reaches_next_search_and_later_documents_stay_out_of_prior_evidence(self):
        cutoff = date(2020, 1, 15)
        seed = Patent(publication_number="US2018123456A1", title="Zoned heating", publication_date=date(2018, 1, 1),
                      cited_publications=["JP2016123456A"], passages=[Passage(location="要約", text="Heat zones independently.")])
        earlier = Patent(publication_number="JP2016123456A", title="Ice detector", publication_date=date(2016, 1, 1),
                         passages=[Passage(location="要約", text="Optical frost detector.")])
        later = Patent(publication_number="US2021123456A1", title="Frost and heating", publication_date=date(2021, 1, 1),
                       passages=[Passage(location="要約", text="Frost detection triggers heating.")])
        calls = []
        literature_terms = []
        final_reference_ids = set()

        class FixtureOps:
            result_limit = 24

            def search(self, cql):
                calls.append(cql)
                return SearchResult([seed], 1)

            def fetch_biblio(self, number):
                return earlier if number == earlier.publication_number else None

            def fetch_family(self, number):
                return [seed, later]

            def search_citing(self, number, offices):
                return SearchResult([later], 1)

        class FixtureCrossref:
            def search(self, terms, reference_date, *, require_abstract=False):
                literature_terms.append(terms)
                paper = parse_work({"DOI": "10.5555/test", "title": ["Frost detection"],
                                    "published": {"date-parts": [[2020]]}, "abstract": "Use a camera to detect frost."})
                return [paper], 1

        class FixtureModel:
            def ask(self, schema, instruction, payload):
                if schema is ResearchPlan:
                    return ResearchPlan(elements=["分割加熱", "画像による着霜検出"], queries=[
                        SearchQuery(terms=["heating"], japanese=["加熱"], purpose="分割加熱"),
                    ])
                if schema is NextRound:
                    if payload["完全一致の根拠が未確認の要件"] != [2]:
                        raise AssertionError(payload)
                    return NextRound(reason="着霜検出を焦点にする", queries=[
                        SearchQuery(terms=["frost", "optical sensor"], japanese=["着霜検出"], purpose="検出方式", mode="any"),
                    ])
                if schema is Synthesis:
                    final_reference_ids.update(doc["id"] for doc in payload["比較根拠"])
                    return Synthesis(observations=[
                        Observation(statement="採用される所見", references=[seed.publication_number]),
                        Observation(statement="基準日後の無効な所見", references=[later.publication_number]),
                    ], next_checks=[])
                index = 1 if payload.get("公報番号") == seed.publication_number else 2
                return ModelComparison(findings=[Finding(element=index, status="match", passage=1, quote=payload["箇所"][0]["text"])])

        base = PatentResearch(FixtureModel(), ops=FixtureOps(), eps=None, imported=[], ep_numbers=[],
                              plan_only=False, review_limit=6, progress=lambda _: None)
        state = DeepResearch(base, FixtureCrossref(), rounds=2, literature_limit=4).run("構成要件の照合", cutoff, ())
        self.assertEqual(len(calls), 2)
        self.assertIn('(ta="frost" or ta="optical sensor")', calls[1])
        self.assertEqual(literature_terms, ["heating", "frost optical sensor"])
        self.assertIn(f"{seed.publication_number} の引用先", state["candidates"][earlier.publication_number].origins)
        self.assertIn(f"{seed.publication_number} を引用", state["candidates"][later.publication_number].origins)
        self.assertEqual(final_reference_ids, {seed.publication_number, earlier.publication_number})
        report = render_report(state)
        self.assertIn("採用される所見", report)
        self.assertNotIn("基準日後の無効な所見", report)
        self.assertIn("公開時期の確認が必要", report)

    def test_crossref_uses_strict_boundary_and_keeps_date_precision(self):
        def respond(request):
            self.assertEqual(request.url.params["filter"], "until-pub-date:2019-12-31,has-abstract:true")
            return httpx.Response(200, json={"message": {"total-results": 1, "items": [{
                "DOI": "10.5555/test(1)", "title": ["Frost sensor"], "published": {"date-parts": [[2019, 6]]},
                "abstract": "<jats:p>First paragraph.</jats:p><jats:p>Second paragraph.</jats:p>",
            }]}})

        with httpx.Client(transport=httpx.MockTransport(respond)) as http:
            works, total = CrossrefClient(http).search("frost sensor", date(2020, 1, 1), require_abstract=True)
        self.assertEqual(total, 1)
        self.assertEqual(works[0].abstract, "First paragraph. Second paragraph.")
        self.assertTrue(works[0].url.endswith("test%281%29"))
        self.assertEqual(works[0].published.display, "2019-06")
        self.assertEqual(works[0].timing(date(2019, 6, 14)), "公開時期の確認が必要")
        self.assertEqual(publication_interval({"date-parts": [[2019]]}).timing(date(2020, 1, 1)), "基準日前")

    def test_ops_reads_citation_family_and_exact_fulltext_identity(self):
        def identity(number):
            return f"<document-id document-id-type='docdb'><country>WO</country><doc-number>{number}</doc-number><kind>A1</kind><date>20180101</date></document-id>"

        def record(number):
            return (
                f"<exchange-document country='WO' doc-number='{number}' kind='A1'><bibliographic-data>"
                f"<publication-reference>{identity(number)}</publication-reference>"
                f"<references-cited><citation><patcit>{identity('2016123456')}</patcit></citation></references-cited>"
                "<invention-title lang='en'>Sensor</invention-title></bibliographic-data></exchange-document>"
            )

        def fulltext(number, value):
            return (f"<fulltext-document><bibliographic-data><publication-reference>{identity(number)}</publication-reference>"
                    f"</bibliographic-data><claims lang='EN'><claim num='1'><claim-text>{value}</claim-text></claim></claims></fulltext-document>")

        def handle(request):
            if request.url.path.endswith("/claims"):
                self.assertEqual(request.headers["Accept"], "application/fulltext+xml")
                return httpx.Response(200, text=f"<root>{fulltext('2019123456', 'Unrelated text')}{fulltext('2018123456', 'Verified claim text')}</root>")
            if "/family/" in request.url.path:
                self.assertEqual(request.headers["Accept"], "application/ops+xml")
                return httpx.Response(200, text=f"<patent-family><family-member>{record('2016123456')}</family-member></patent-family>")
            if request.url.path.endswith("/search/biblio"):
                self.assertEqual(request.url.params["q"], "ct=WO2018123456 and (pn=WO)")
                return httpx.Response(200, text=f"<root><biblio-search total-result-count='1'>{record('2019123456')}</biblio-search></root>")
            return httpx.Response(200, text=f"<root>{record('2018123456')}</root>")

        with httpx.Client(transport=httpx.MockTransport(handle)) as http:
            ops = OpsClient(http, "key", "secret")
            ops.token = "token"
            self.assertEqual(ops.fetch_biblio("WO2018123456A1").cited_publications, ["WO2016123456A1"])
            self.assertEqual(ops.fetch_family("WO2018123456A1")[0].publication_number, "WO2016123456A1")
            self.assertEqual(ops.search_citing("WO2018123456A1", ("WO",)).total, 1)
            self.assertEqual(ops.fetch_section("WO2018123456A1", "claims")[0].text, "Verified claim text")
        cpc = SearchQuery(terms=["sensor"], japanese=["センサ"], purpose="分類探索", cpc="G01N", mode="classification")
        self.assertEqual(cql_query(cpc, date(2020, 1, 1), ()), 'cpc=/low "G01N" and pd < 20200101 and pd > 00000000')
