# 特許出願の先行技術調査ツール

請求項案または発明概要から、構成要件への分解、特許・非特許文献の検索、技術内容の要約と引用箇所の照合を日本語で行います。`deep` は30分を目安に検索と照合を繰り返し、残った論点を次のラウンドに回します。同じ出力先に `report.md`、公報と非特許文献の一覧、全構成要件の `evidence.csv` を保存します。

[Open Deep Research](https://github.com/langchain-ai/open_deep_research/tree/1b7d2e80db9faa586165c60e09096dbbfd483a64) の監督役による再計画と根拠の統合を、LangGraph の特許検索と非特許文献検索の分岐に適用しています。

## すぐに試す

Python 3.11 以上と `uv` を使います。以下は PowerShell での実行例です。

```powershell
git clone https://github.com/Koki-Doi/patent-prior-art.git
cd patent-prior-art
uv sync
uv run patent-research demo --deep
```

デモは架空の公報を使い、ネット接続と API キーなしでレポートを作ります。初回の `uv sync` には依存パッケージのダウンロードが必要です。

## Azure OpenAI の設定

```powershell
Copy-Item .env.example .env
notepad .env
```

| 項目 | 設定値 |
|---|---|
| `AZURE_OPENAI_ENDPOINT` | Azure リソースの HTTPS URL。例 `https://your-resource.openai.azure.com` |
| `AZURE_OPENAI_API_KEY` | 上記リソースの API キー |
| `AZURE_OPENAI_DEPLOYMENT` | Azure 上で作成した Chat Completions のデプロイ名。JSON モード対応のデプロイを使用 |
| `AZURE_OPENAI_API_VERSION` | 通常は空欄で v1 API を使用。旧 API を使用する場合はデプロイに対応するバージョンを指定 |

同名の環境変数があれば優先されます。別の設定ファイルは `--env` で指定できます。 [Microsoft Learn の v1 API 設定](https://learn.microsoft.com/ja-jp/azure/ai-foundry/openai/api-version-lifecycle?tabs=key)

## 調査を実行する

`examples/claim.txt` を自分の請求項案または発明概要のファイルに差し替え、`--date` に調査の基準日を指定します。基準日より前に公開された公報を集計します。

**特許と非特許文献をまとめて深掘りする**

EPO OPS でアプリを登録し、`.env` の `EPO_OPS_KEY` と `EPO_OPS_SECRET` にコンシューマーキーとシークレットを設定します。 [EPO OPS の登録案内](https://www.epo.org/en/searching-for-patents/data/web-services/ops)

```powershell
uv run patent-research deep --claim examples/claim.txt --date 2020-01-01 --offices JP,US,EP,WO --minutes 30
```

- 主要な構成の組合せ、同義語、代替方式、隣接用途、CPC を使って検索します。特許は EPO OPS、論文・会議録・技術文献は Crossref で並行して複数ページを取得します。レポートには、取得範囲と新規の候補数を記録します。 [EPO OPS の取得範囲](https://www.epo.org/en/service-support/faq/searching-patents/open-patent-services/general-information/how-many-results-are) · [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)
- ラウンド間で関連公報から引用先、引用元、INPADOC 拡張ファミリーをたどります。引用元やファミリーには基準日後の公報も含めて調査し、公開時期を表示します。全文 XML が利用できる EP 公報は欧州公報サーバーから、WO など対象庁の請求項・明細書は EPO OPS から取得します。本文が取得できない場合は利用できる要約で照合します。 [EPO OPS の引用検索](https://www.epo.org/en/service-support/faq/searching-patents/open-patent-services/search-queries-tips-and-tricks/how-do-i) · [本文の収録範囲](https://www.epo.org/en/service-support/faq/searching-patents/open-patent-services/coverage/what-coverage-full-text)
- ラウンドごとに原文と照合し、証拠が薄い要件と、取得した公報の分類を次の検索に使います。主要公報では時間が残っていれば別の本文箇所も読み直します。文献ごとに、課題、仕組み、記載された効果、条件、対象発明との差分を根拠付きで記録します。
- 非特許文献は Crossref の書誌・要約と DOI 付き参考文献をたどります。手元にある本文は `--literature-docs` で取り込めます。年月や年だけの記録で基準日前と確定できない場合は、基準日前の根拠に数えません。`--no-literature` を付けると Crossref への自動検索を省略できます。

| 設定 | 既定の上限・目安 |
|---|---|
| `--minutes` | 30分。最大120分まで指定でき、終盤に最終集計の時間を確保 |
| `--rounds` | 12ラウンド |
| `--per-query` / `--patent-pages` | EPO OPS は1式あたり40件×3ページ |
| `--literature-per-page` / `--literature-pages` | Crossref は1式あたり20件×2ページ |
| `--max-review` / `--max-literature` | 公報100件、非特許文献60件の照合 |

設定値は上限です。新しい検索・引用候補が尽きた場合や、時間・接続先の上限に達した場合は、その時点で得られた結果をまとめます。通信の応答とファイル保存により、実行時間が目安から前後する場合があります。計画の作成後と各ラウンドの終了時に同じ `report.md` を更新します。Ctrl+C で中断したときは、確定した途中結果を保存します。EPO OPS と Crossref への要求は公開APIの間隔制限を考慮して送信します。 [EPO OPS の利用制限](https://www.epo.org/en/service-support/faq/searching-patents/open-patent-services/general-information/are-there-any)

AOAI の設定だけでも、Crossref 検索、`--ep` で指定した欧州公報の本文取得、`--docs` で取り込んだ資料の照合を実行できます。EPO OPS の認証情報が空欄なら、特許のキーワード検索式と手動検索リンクを出力します。指定・取込した公報に欧州公報への引用がある場合は、番号から本文 XML の取得を試みます。

```powershell
uv run patent-research deep --no-ops --claim examples/claim.txt --date 2020-01-01 --ep EP1004359B1 --minutes 30
```

**検索式を作る**

```powershell
uv run patent-research plan --claim examples/claim.txt --date 2020-01-01 --offices JP,US,EP,WO
```

検索式と、J-PlatPat 用の日本語キーワード、Google Patents の検索リンクを出力します。`--offices` は省略すると全発行機関が対象です。J-PlatPat では検索画面で公開日の上限を指定します。 [特許庁の検索案内](https://www.jpo.go.jp/e/support/j_platpat/patent_search.html) · [Google Patents の検索方法](https://support.google.com/faqs/answer/7049475?hl=en)

**番号が分かっている欧州公報を取得し、構成要件と照合する**

```powershell
uv run patent-research run --no-ops --claim examples/claim.txt --date 2020-01-01 --ep EP1004359B1
```

`--ep` には種別コード付きの EP 公報番号を指定します。複数の `--ep` を指定できます。EPO の公開サーバーから XML で取得できる請求項・説明・要約を使って照合します。 [European Publication Server](https://www.epo.org/en/searching-for-patents/data/web-services/publication-server)

**日本・米国などの公報を取り込んで照合する**

```powershell
uv run patent-research run --no-ops --claim examples/claim.txt --date 2020-01-01 --docs my-patents.json
```

`my-patents.json` は UTF-8 の配列です。`examples/import.json` の架空例をひな型にして、公報番号 `publication_number`、名称 `title`、公開日 `publication_date`、優先日 `priority_date`、原文の箇所 `passages` を入力します。各箇所は `location` と `text` を指定します。公開日と優先日は `YYYY-MM-DD` 形式で、不明なら省略できます。原文 URL を指定する場合は `url` に HTTPS URL を入れます。`--docs` と `--ep` の併用もできます。

**論文・技術資料の本文抜粋を取り込む**

`deep ... --literature-docs articles.json` に、DOI、名称、公開日または年、原文の箇所を渡します。次は形式を示す架空例です。

```json
[
  {
    "doi": "10.0000/example",
    "title": "文献名",
    "published": "2018-06-14",
    "passages": [{"location": "Methods p. 3", "text": "該当箇所の原文"}]
  }
]
```

**キーワード検索も自動化する**

EPO OPS でアプリを登録し、`.env` の `EPO_OPS_KEY` と `EPO_OPS_SECRET` にコンシューマーキーとシークレットを設定します。 [EPO OPS の登録案内](https://www.epo.org/en/searching-for-patents/data/web-services/ops)

```powershell
uv run patent-research run --claim examples/claim.txt --date 2020-01-01 --offices JP,US,EP,WO --max-review 8
```

初回は最大5式、初回の結果を踏まえた追加検索は最大3式です。各式の先頭12件を取得し、同一公報番号をまとめます。自動取得分は同じ特許ファミリーの照合が重複しにくいように選びます。EP 公報で XML が取得できる場合は本文も照合し、その他の自動取得公報では EPO OPS に収録された要約を使います。照合に必要な本文がある場合は `--docs` で追加できます。

## レポートの読み方

- 公開日を基準日と比較して表示します。優先日だけ早い公報や当日公開の公報の扱いは個別に確認してください。
- `deep` の「基準日前の根拠」には構成要件ごとの文献と、すべての構成要件に一致の根拠が見つかった単独文献を表示します。ラウンドごとの検索判断、引用のたどり方、各取得元の件数は検索履歴で確認できます。
- 一致、部分一致、技術要約には、比較に使った原文との文字列照合に通った引用と、その取得元が付きます。モデルの解釈と原公報全体の開示は別途確認してください。`deep` は初回照合で1件あたり最大42抜粋・34,000文字を扱い、主要公報の追加確認では別の箇所を対象にします。抜粋数と文字数は文献別に記録します。
- 検索件数、実際に取得した件数、照合範囲、検索エラーをレポートに記録します。候補件数は取得範囲の値です。新規性・進歩性の判断には、関連する文献種別と制度に応じた追加調査が必要です。
- 入力した請求項案・発明概要と照合に使う文献の抜粋は Azure OpenAI に送信します。EPO OPS と Crossref には生成した検索語や公開日条件を送ります。EPO OPS には引用やファミリーの取得に使う公報番号も送ります。検索リンクを開くと、その検索条件が Google Patents に送られます。未公開情報を含む案件では、入力内容と送信先を確認してください。
