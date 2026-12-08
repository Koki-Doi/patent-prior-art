import argparse
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, TypeVar

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from .azure import AzureModel
from .budget import TimeBudget
from .deep import DeepProfile, DeepResearch, DeepState
from .demo import run_demo
from .literature import CrossrefClient, LiteratureInput
from .models import Patent, ResearchError, normalize_publication
from .report import report_folder, write_checkpoint, write_reports
from .sources import RESULTS_PER_QUERY, EuropeanPublicationServer, OpsClient
from .workflow import PatentResearch


def reference_date(value: str) -> date:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError("基準日は YYYY-MM-DD 形式で指定してください。")


def office_codes(value: str) -> tuple[str, ...]:
    if value.lower().strip() == "all":
        return ()
    codes = tuple(dict.fromkeys(part.strip().upper() for part in value.split(",")))
    if not all(re.fullmatch(r"[A-Z]{2}", code) for code in codes) or len(codes) > 12:
        raise argparse.ArgumentTypeError("発行機関は JP,US,EP,WO の形式または all を指定してください（最大12コード）。")
    return codes


def ep_number(value: str) -> str:
    try:
        number = normalize_publication(value)
    except ValueError:
        number = ""
    if not re.fullmatch(r"EP\d{7}[AB]\d", number):
        raise argparse.ArgumentTypeError("EP1004359B1 のように種別コードを含む EP 公報番号を指定してください。")
    return number


def parser() -> argparse.ArgumentParser:
    app = argparse.ArgumentParser(prog="patent-research", description="Azure OpenAI を使う特許の先行技術調査")
    commands = app.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("deep", "特許と非特許文献を複数ラウンドで調査"), ("run", "公報取得と構成要件の照合"),
        ("plan", "構成要件と手動検索式を作成"), ("demo", "キー不要のオフラインデモ"),
    ):
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.add_argument("--out", default=Path("reports"), type=Path, help="レポートの保存先（既定は reports）")
        if name != "demo":
            command.add_argument("--claim", type=Path, required=True, help="請求項案または発明概要を入れた UTF-8 テキストファイル")
            command.add_argument("--date", type=reference_date, required=True, help="調査基準日（YYYY-MM-DD）")
            command.add_argument("--offices", type=office_codes, default=(), help="EPO OPS と Google Patents の対象発行機関（例 JP,US,EP,WO）")
            command.add_argument("--env", type=Path, default=Path(".env"), help="設定ファイル（既定は .env。環境変数を優先）")
        if name in ("run", "deep"):
            command.add_argument("--docs", type=Path, help="手元の候補公報を登録する UTF-8 JSON ファイル")
            command.add_argument("--ep", action="append", default=[], type=ep_number, metavar="EP1004359B1", help="番号で取得する EP 公報。複数指定可")
            command.add_argument("--no-ops", action="store_true", help="公報の自動キーワード検索を無効化")
            ceiling, default = (240, 100) if name == "deep" else (16, 8)
            command.add_argument("--max-review", type=int, choices=range(1, ceiling + 1), default=default, metavar=f"1..{ceiling}", help=f"照合する公報数の上限（既定は{default}）")
        if name == "deep":
            command.add_argument("--minutes", type=int, choices=range(1, 121), default=30, metavar="1..120", help="調査とレポートの時間の目安（既定は30分）")
            command.add_argument("--rounds", type=int, choices=range(1, 25), default=12, metavar="1..24", help="調査ラウンド数の上限（既定は12）")
            command.add_argument("--per-query", type=int, choices=range(1, 101), default=40, metavar="1..100", help="EPO OPS 1ページ当たりの公報数（既定は40）")
            command.add_argument("--patent-pages", type=int, choices=range(1, 9), default=3, metavar="1..8", help="EPO OPS の1検索式で取得するページ数（既定は3）")
            command.add_argument("--literature-per-page", type=int, choices=range(1, 51), default=20, metavar="1..50", help="Crossref 1ページ当たりの文献数（既定は20）")
            command.add_argument("--literature-pages", type=int, choices=range(1, 7), default=2, metavar="1..6", help="Crossref の1検索式で取得するページ数（既定は2）")
            command.add_argument("--max-literature", type=int, choices=range(161), default=60, metavar="0..160", help="照合する非特許文献数の上限（既定は60）")
            command.add_argument("--no-literature", action="store_true", help="Crossref での非特許文献検索を無効化")
            command.add_argument("--literature-docs", type=Path, help="DOI と非特許文献の本文・抜粋を含む UTF-8 JSON")
        if name == "demo":
            command.add_argument("--deep", action="store_true", help="複数ラウンド、引用探索、非特許文献のオフラインデモ")
    return app


def read_claim(path: Path) -> str:
    if path.stat().st_size > 100_000:
        raise ResearchError("請求項ファイルは 100 KB 以内にしてください。")
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text or len(text) > 20_000:
        raise ResearchError("請求項案または発明概要を1〜20,000文字で入力してください。")
    return text


Record = TypeVar("Record", bound=BaseModel)


def read_records(path: Path, schema: type[Record], label: str, *, limit: int = 100) -> list[Record]:
    if path.stat().st_size > 5_000_000:
        raise ResearchError(f"{label} JSON は 5 MB 以内にしてください。")
    adapter = TypeAdapter(Annotated[list[schema], Field(max_length=limit)])
    try:
        return adapter.validate_json(path.read_text(encoding="utf-8-sig"))
    except ValidationError as exc:
        first = exc.errors(include_input=False)[0]
        field = ".".join(str(part) for part in first["loc"]) or "JSON 全体"
        raise ResearchError(f"{label} JSON の項目 {field} を読み込めませんでした（{first['type']}）。README の形式を確認してください。") from None


def read_patents(path: Path) -> list[Patent]:
    return read_records(path, Patent, "公報")


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    app = parser()
    args = app.parse_args(argv)
    demo = args.command == "demo"
    deep = args.command == "deep"
    folder: Path | None = None
    output = args.out.resolve()
    try:
        if demo:
            state = run_demo(progress, deep=args.deep)
        else:
            load_dotenv(args.env, interpolate=False)
            description = read_claim(args.claim)
            plan_only = args.command == "plan"
            use_ops = not plan_only and not args.no_ops
            key = os.getenv("EPO_OPS_KEY", "").strip() if use_ops else ""
            secret = os.getenv("EPO_OPS_SECRET", "").strip() if use_ops else ""
            if bool(key) != bool(secret):
                raise ResearchError("EPO OPS を使うには EPO_OPS_KEY と EPO_OPS_SECRET の両方を設定してください。")
            documents = (read_records(args.docs, Patent, "公報", limit=500) if deep else read_patents(args.docs)) if not plan_only and args.docs else []
            papers = [item.work() for item in read_records(args.literature_docs, LiteratureInput, "非特許文献", limit=500)] if deep and args.literature_docs else []
            ep_numbers = list(dict.fromkeys(args.ep)) if not plan_only else []
            if len(ep_numbers) > 16:
                raise ResearchError("--ep で指定できる公報は16件までです。")
            if deep and not key:
                progress("EPO OPS が未設定です。特許のキーワード検索式を出力し、指定された公報と利用可能な文献を調査します。")
            elif not (plan_only or key or documents or ep_numbers):
                progress("公報の取得元が指定されていないため、構成要件と手動検索式を出力します。")
            budget = TimeBudget(args.minutes * 60) if deep else None
            if deep:
                progress(f"調査を開始します。目安は {args.minutes} 分、最大 {args.rounds} ラウンドです。")
            with AzureModel(budget) as model, httpx.Client(timeout=22.0) as http:
                ops = OpsClient(http, key, secret, result_limit=args.per_query if deep else RESULTS_PER_QUERY, budget=budget) if key else None
                research = PatentResearch(
                    model, ops=ops,
                    eps=EuropeanPublicationServer(http, budget), imported=documents, ep_numbers=ep_numbers,
                    plan_only=plan_only, review_limit=args.max_review if not plan_only else 8,
                    progress=progress, budget=budget, patent_pages=args.patent_pages if deep else 1,
                )
                if deep:
                    def checkpoint(snapshot: DeepState) -> None:
                        nonlocal folder
                        if folder is None:
                            folder = report_folder(output)
                            progress(f"途中経過の保存先  {folder / 'report.md'}")
                        try:
                            write_checkpoint(snapshot, folder)
                        except OSError:
                            progress("途中経過ファイルを更新できませんでした。調査は継続します。")

                    crossref = None if args.no_literature else CrossrefClient(http, os.getenv("CROSSREF_MAILTO", "").strip(), budget)
                    profile = DeepProfile(budget, literature_rows=args.literature_per_page, literature_pages=args.literature_pages)
                    state = DeepResearch(research, crossref, rounds=args.rounds, literature_limit=args.max_literature,
                                         profile=profile, imported_literature=papers).run(description, args.date, args.offices, checkpoint=checkpoint)
                else:
                    state = research.run(description, args.date, args.offices)
        folder = write_reports(state, output, demo=demo, folder=folder)
    except ResearchError as exc:
        progress(f"エラー　{exc}")
        return 2
    except (OSError, UnicodeError):
        progress("ファイルを読み書きできませんでした。パス、アクセス権、入力ファイルの UTF-8 エンコーディングを確認してください。")
        return 2
    except KeyboardInterrupt:
        progress("調査を中断しました。")
        return 130
    print(f"調査レポート  {folder / 'report.md'}")
    print(f"公報一覧 CSV  {folder / 'patents.csv'}")
    discovery_errors = False
    if "literature" in state:
        print(f"非特許文献 CSV  {folder / 'literature.csv'}")
        if state["detailed"]:
            print(f"照合根拠 CSV  {folder / 'evidence.csv'}")
        if state["interrupted"]:
            return 130
        discovery_errors = any(log.failed for log in [*state["patent_trail"], *state["literature_log"]])
    if discovery_errors or state["notices"] or any(log.status not in ("手動確認用", "実行済み") and not log.status.startswith("時間上限") for log in state["queries"]):
        progress("一部の取得・分析が完了していません。レポートの実行状況を確認してください。")
        return 2
    return 0
