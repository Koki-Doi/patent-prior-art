from datetime import date

from .budget import TimeBudget
from .deep import DeepProfile, DeepResearch, NextRound, Observation, ResearchLead, Synthesis
from .literature import Literature, PublicationInterval
from .models import DocumentAssessment, Finding, ModelComparison, Passage, Patent, ResearchPlan, SearchQuery, SourcePoint
from .sources import SearchResult
from .workflow import PatentResearch


ELEMENTS = [
    "フロントガラスを複数の加熱ゾーンに分ける。",
    "カメラ画像から着霜したゾーンを検出する。",
    "検出した着霜ゾーンを選択的に通電する。",
]


class DemoModel:
    def ask(self, schema, instruction, payload):
        if schema is ResearchPlan:
            return ResearchPlan(elements=ELEMENTS, queries=[
                SearchQuery(terms=["windshield", "zoned heating"], japanese=["フロントガラス", "分割加熱"], purpose="複数の加熱ゾーンを用いた除霜を探す。"),
                SearchQuery(terms=["frost detection", "camera"], japanese=["着霜検出", "カメラ"], purpose="画像を使った着霜箇所の検出を探す。"),
            ])
        if schema is NextRound:
            return NextRound(reason="着霜位置を画像で得る方式を追加調査します。", queries=[
                SearchQuery(terms=["optical ice sensor", "segmented heater"], japanese=["光学式着氷センサ", "分割ヒーター"],
                            purpose="画像認識に隣接する検知方式", mode="any"),
            ])
        if schema is Synthesis:
            return Synthesis(observations=[
                Observation(statement="窓ガラスのゾーン加熱と画像による着霜検出が、それぞれ基準日前の文献に見つかりました。",
                            references=["ZZ000001A1", "10.0000/patent-demo"]),
            ], next_checks=["着霜位置の検出から通電までの結合を開示する公報を確認する。"], leads=[
                ResearchLead(mechanism="画像の座標を独立通電できる加熱区画に対応付け、着霜を確認した区画を駆動する。",
                             difference="照合した文献では検出結果を個別通電へ渡す条件が未確認。", uncertainty="検出と区画加熱を組み合わせた先行文献を追加確認する。",
                             validation="全面加熱と比べた電力、除霜時間、検出漏れを測る。", references=["ZZ000001A1", "10.0000/patent-demo"]),
            ])
        assert schema in (ModelComparison, DocumentAssessment)
        excerpt = payload["箇所"][0]["text"]
        if payload.get("公報番号") == "ZZ000001A1":
            findings = [
                Finding(element=1, status="match", passage=1, quote=excerpt, note="独立した複数の加熱ゾーンが記載されています。"),
                Finding(element=2, status="unconfirmed"),
                Finding(element=3, status="partial", passage=1, quote=excerpt, note="個別通電を開示していますが、着霜の検出結果による選択は確認できません。"),
            ]
            mechanism = "フロントガラスの加熱ゾーンに個別に通電する。"
        else:
            findings = [
                Finding(element=1, status="unconfirmed"),
                Finding(element=2, status="match", passage=1, quote=excerpt, note="カメラがゾーンごとの着霜を検出します。"),
                Finding(element=3, status="unconfirmed"),
            ]
            mechanism = "カメラ画像から着霜区画を識別する。"
        if schema is DocumentAssessment:
            return DocumentAssessment(findings=findings, points=[SourcePoint(kind="mechanism", statement=mechanism, passage=1, quote=excerpt)],
                                      distinction="着霜検出に基づく加熱区画の選択は提示箇所から確認できません。")
        return ModelComparison(findings=findings)


def run_demo(progress, *, deep: bool = False):
    patents = [
        Patent(
            publication_number="ZZ000001A1", title="分割ゾーン式の窓ガラス加熱器", publication_date=date(2018, 6, 14),
            priority_date=date(2017, 1, 10), passages=[Passage(location="請求項 1", text="複数の加熱ゾーンを設け、独立に通電可能としたフロントガラス。")],
        ),
        Patent(
            publication_number="ZZ000002A1", title="車載カメラによる着霜検出", publication_date=date(2022, 5, 12),
            priority_date=date(2019, 10, 10), passages=[Passage(location="段落 0042", text="カメラ画像から、着霜した区画を区画ごとに識別する。")],
        ),
    ]
    if deep:
        cited = Patent(publication_number="ZZ000003A1", title="車両の熱制御", publication_date=date(2016, 8, 11))
        patents[0].cited_publications.append(cited.publication_number)
        work_date = date(2017, 11, 3)

        class DemoOps:
            result_limit = 24

            def search(self, _):
                return SearchResult(patents, len(patents))

            def fetch_biblio(self, number):
                return next((item for item in [*patents, cited] if item.publication_number == number), None)

            def fetch_family(self, _):
                return []

            def search_citing(self, _, offices):
                return SearchResult([patents[1]], 1)

            def fetch_abstract(self, _):
                return []

        class DemoCrossref:
            def work(self):
                return Literature(
                    doi="10.0000/patent-demo", title="画像によるフロントガラス着霜の区画検出",
                    published=PublicationInterval(work_date.isoformat(), work_date, work_date),
                    publication_type="proceedings-article", abstract="カメラ画像から着霜した区画を識別する。",
                )

            def search(self, terms, reference_date, *, require_abstract=False, rows=8, offset=0):
                return [self.work()], 1

            def lookup(self, doi):
                return self.work(), []

        budget = TimeBudget(1800)
        research = PatentResearch(DemoModel(), ops=DemoOps(), eps=None, imported=[], ep_numbers=[],
                                  plan_only=False, review_limit=6, progress=progress, budget=budget)
        return DeepResearch(research, DemoCrossref(), rounds=3, literature_limit=4, profile=DeepProfile(budget)).run("\n".join(ELEMENTS), date(2020, 1, 1), ())
    return PatentResearch(
        DemoModel(), ops=None, eps=None, imported=patents, ep_numbers=[],
        plan_only=False, review_limit=8, progress=progress,
    ).run("\n".join(ELEMENTS), date(2020, 1, 1), ())
