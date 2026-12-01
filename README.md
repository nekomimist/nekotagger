# nekotagger

[Grio43/OppaiOracle](https://huggingface.co/Grio43/OppaiOracle) と
[Camais03/camie-tagger-v2](https://huggingface.co/Camais03/camie-tagger-v2)
に対応する、拡張可能な画像taggerです。CLIでは、単一画像は標準出力へ、
ディレクトリは画像の相対構造を保った `.txt` ファイルへタグを出力します。
デスクトップGUIでは、画像を見ながらタグを確認・編集できます。

## セットアップ

Python 3.11〜3.13 に対応しています。Python環境と依存関係は `uv` で管理します。

```bash
uv sync
```

初回のモデル利用時にHugging FaceからONNXモデルを取得します。OppaiOracle V1.1は
約1GB、Camie v2は約789MB（別途メタデータ約7.8MB）です。CUDA 12/cuDNN 9の
Pythonランタイムも依存に含まれるため、初回セットアップには数GBの空き容量が必要です。
モデルはHugging Faceの共有キャッシュに保存され、リポジトリ内にはコピーされません。
キャッシュ場所を変える場合は `HF_HOME` を設定してください。

## デスクトップGUI

```bash
uv run --extra gui nekotagger-gui
uv run --extra gui nekotagger-gui ./images -r -o ./tags
```

フォルダーを開くと画像一覧を表示し、既存の `.txt` はその場で編集できます。
タグファイルがない画像はバックグラウンドで解析し、結果が出た行から表を更新します。
出力先は画像と同じフォルダーが既定です。`-o` や画面の「出力先」で別の場所を選べます。
同名の画像には、CLIの `--skip-existing` と同じ順番で `.txt` と `_1.txt` などを割り当てます。
過去に `--numbered` で複数世代を書き出した場合、番号から元画像や世代を判定することはできません。

- ファイルを選ぶと、右側でプレビュー、保存予定のタグ、削除候補と理由を確認できます。
  ウィンドウの高さを広げると、タグと候補を一度に多く表示できます。
- 「プレビューを拡大」で元画像を開き、ホイールでポインター位置を中心に拡大・縮小できます。
  ドラッグで表示位置を移動し、「100%」で等倍に切り替えられます。
- 行のチェックや Shift/Ctrl で画像を複数選び、「一括編集」で同じタグを追加・削除・リネームできます。
  操作を反映する前に、変更する件数と編集待ちの件数を表示します。
- 「推論設定」のAPI URLとモデル名を指定すると、Vision LLMの候補が順次届きます。
  CLIと同じく、画像とタグを指定先に送信します。候補ごとに「保持」または「削除」を選べます。
  「OK」で確定した推論設定は、次回の起動時にも復元します。起動オプションでレビュー先を指定すると、
  その起動時の設定を上書きできます。APIキーは環境変数 `NEKOTAGGER_REVIEW_API_KEY` から読み込みます。
- LLMの設定後に「選択画像を解析」を押すと、タグがある画像は現在のタグをLLMでレビューし、
  タグのない画像はTaggerから処理します。Taggerからやり直すには、ボタン横のメニューで
  「Tagger から再解析」を選びます。新しい予測を採用するには、右側の「予測タグで置き換える」を押します。
- 「元に戻す」で一括操作を含む直前の編集を取り消せます。「保存」または `Ctrl+S` で
  未保存のタグを書き込みます。失敗した行は未保存のまま残ります。

## 使い方

単一画像のタグを標準出力へ出します。診断やモデル取得状況はstderrへ出るため、
タグだけを安全にリダイレクトできます。

```bash
uv run nekotagger image.png
uv run nekotagger image.png > tags.txt
```

ディレクトリ直下を処理します。

```bash
uv run nekotagger /data/images
```

再帰的に処理します。

```bash
uv run nekotagger /data/images --recursive
```

入力が `/data/images`、画像が `/data/images/set/a.png`、カレントディレクトリが
`/work` なら、既定の出力は `/work/set/a.txt` です。

出力ルートを指定する場合:

```bash
uv run nekotagger /data/images -r --output-dir /output
```

画像と同じディレクトリへ保存する場合:

```bash
uv run nekotagger /data/images -r --same-dir
```

既存の `.txt` がある場合、対話端末では一度だけ処理方法を確認します。
`s` を選ぶと、出力先に `.txt` がない画像だけを処理します。途中から再開するときは
`--skip-existing` を指定すると、確認を省いて同じ動作になります。出力済みの画像は
taggerとVision LLMの両方でスキップします。

ほかに上書き（`o`）、連番で保存（`n`）、中止（`a`）も選べます。
非対話実行で既存の出力がある場合は、次のいずれかを指定します。

```bash
uv run nekotagger /data/images -r --overwrite
uv run nekotagger /data/images -r --numbered
uv run nekotagger /data/images -r --skip-existing
```

`--numbered` は `a_1.txt`, `a_2.txt` のように保存します。同じディレクトリに
`a.jpg` と `a.png` がある場合も、片方を失わないよう自動的に連番を付けます。

## モデルとタグ設定

既定はOppaiOracle V1.1（448×448）、threshold 0.65、confidence順の最大50タグです。

```bash
# 高速な320×320版
uv run nekotagger image.png --variant v1

# Camie Tagger v2（512×512、70,527タグ）
uv run nekotagger image.png --tagger camie-v2

# 閾値と件数を変更（0は件数制限なし）
uv run nekotagger image.png --threshold 0.76 --max-tags 0

# モデルのraw tag名を維持
uv run nekotagger image.png --keep-underscores
```

通常はunderscoreを空白へ変換し、カンマと空白で区切ります。`<PAD>` と `<UNK>` は
OppaiOracleの出力から常に除外します。

Camie v2の既定thresholdは、モデル作者がmacro最適化として推奨する `0.492` です。
より頻出タグ寄りのmicro最適化値を使う場合は `--threshold 0.614` を指定します。
`--variant` はOppaiOracle専用で、Camie v2と同時には指定できません。

## タグの除外

characterやartistなどのカテゴリを指定して除外できます。同じオプションを繰り返すと
複数カテゴリを除外します。

```bash
uv run nekotagger image.png \
  --exclude-category character \
  --exclude-category artist

# artist、copyright、characterをまとめて除外
uv run nekotagger image.png --exclude-named
```

利用できるカテゴリは `general`, `artist`, `copyright`, `character`, `meta`,
`rating`, `year` です。`rating` と `year` はCamie v2のモデル内蔵カテゴリです。

カテゴリの意味と代表例:

| カテゴリ | 意味 | 例 |
| --- | --- | --- |
| `general` | 画像に見えている人物、物、特徴、構図 | `1girl`, `long_hair`, `blue_eyes` |
| `artist` | 作者・サークル名 | `kantoku`, `refeia` |
| `copyright` | 作品、シリーズ、フランチャイズ名 | `kantai_collection`, `umamusume`, `onii-chan_wa_oshimai!` |
| `character` | キャラクター名 | `hatsune_miku`, `rem_(re:zero)` |
| `meta` | 画像・投稿・制作方法・管理状態に関する情報 | `highres`, `official_art`, `commentary_request`, `ai-generated` |
| `rating` | Danbooruの閲覧区分 | `rating_general`, `rating_sensitive` |
| `year` | 推定制作・投稿年 | `year_2023`, `year_2024` |

Danbooruの `copyright` は法律上の著作権表示という意味ではなく、主に作品・シリーズ名を
表します。`--exclude-named` は `artist`, `copyright`, `character` をまとめて除外し、
`general` と `meta` は残します。

`meta` は範囲が広いため、`--exclude-category meta` を指定すると `ai-generated` だけでなく
`highres`, `official_art`, `translation_request` なども除外されます。AI生成タグだけを
除外したい場合は、カテゴリではなく個別タグを指定します。

```bash
# 作者名、シリーズ名、キャラクター名を除外
uv run nekotagger image.png --exclude-named

# AI生成を示すタグだけを除外
uv run nekotagger image.png --exclude-tag ai-generated
```

Camie v2はモデルと一緒に配布されるタグメタデータを使用するため、カテゴリ除外に
外部辞書は不要です。70,527タグすべてにモデル固有のカテゴリがあります。

OppaiOracleのカテゴリ情報は
[ThetaCursed/danbooru-2026-clean-metadata](https://huggingface.co/datasets/ThetaCursed/danbooru-2026-clean-metadata)
の `tags_dictionary.parquet`（約7.5MB）を固定revisionから取得します。Danbooru APIへは
アクセスしません。初回だけHugging Faceから共有キャッシュへダウンロードし、2回目以降は
ネットワークへ接続せずキャッシュを使用します。

独自に取得した同じスキーマのファイルを使う場合は `--tag-metadata` を指定します。
Camie v2でも明示指定した場合は、モデル内蔵カテゴリの代わりにそのファイルを使用します。

```bash
uv run nekotagger image.png \
  --exclude-category character \
  --tag-metadata /data/tags_dictionary.parquet
```

カテゴリ辞書に存在しないタグは、誤って除外しないよう残します。現在の固定辞書では
OppaiOracle語彙19,294件のうち18,968件を分類できます。

個別タグはCLIまたはUTF-8テキストファイルで除外できます。ファイルは1行1タグで、
空行と `#` から始まる行を無視します。空白区切りとunderscore区切りはどちらも使えます。

```bash
uv run nekotagger image.png --exclude-tag watermark --exclude-tag "blue eyes"
uv run nekotagger image.png --exclude-tags-file exclude-tags.txt
```

除外はraw tag名に対して行い、その後に `--max-tags` とunderscore変換を適用します。
そのため、上位タグが除外されても件数上限までは次の候補で補われます。

## Vision LLMで削除候補を確認する（実験機能）

`--review-url` と `--review-model` を指定すると、画像とタグを指定先の
OpenAI互換APIに送ります。URLにはAPIのベースURL、モデル名には画像入力に
対応したモデルのIDを指定してください。認証が必要なサーバーでは環境変数
`NEKOTAGGER_REVIEW_API_KEY` にBearerトークンを設定します。

```bash
uv run nekotagger ./images -o ./reviewed --numbered --review-url http://localhost:1234/v1 --review-model your-vision-model
```

既定のOppaiOracle、`--tagger camie-v2` のどちらでも使えます。タグの除外と
`--max-tags` の適用後、画像で確認できる `general` タグを最大50件ずつ送ります。
1回目で誤りの候補を挙げ、候補があった場合だけ、別のリクエストで同じ画像を
再確認します。作者・作品・キャラクター名、辞書にないタグ、元作品との比較が
必要な `aged_down` などは元の出力に残ります。

画像ごとに、再確認を通った候補と理由を標準エラー出力に表示します。

| 入力 | 動作 |
| --- | --- |
| `1,3` または `1 3` | 表示番号1と3のタグを削除 |
| `all` | この画像の候補をすべて削除 |
| Enter | すべてのタグを保持して次へ進む |
| `q` | 現在の画像を出力する前に終了。処理済みのファイルは保存済み |

単一画像では確定したタグを標準出力へ、ディレクトリでは画像ごとの `.txt` へ
出力します。標準入力が端末でない場合は候補と理由の表示だけを行い、全タグを
保持します。通信エラーや不正な応答があった画像にも元のタグを出力し、
ディレクトリでは残りの画像を処理して終了コード1を返します。

## デバイス

```bash
uv run nekotagger image.png --device auto
uv run nekotagger image.png --device cuda:0
uv run nekotagger image.png --device cuda:1
uv run nekotagger image.png --device cpu
```

`auto` はCUDA device 0を試し、利用できなければ警告してCPUへフォールバックします。
`cuda` または `cuda:N` は厳格指定で、CUDAを初期化できなければエラーにします。
ディレクトリ処理の既定バッチサイズはCUDAで4、CPUで1です。必要なら
`--batch-size` で調整できます。

## 対応画像と失敗時の動作

ディレクトリ探索ではJPEG、PNG、WebP、BMP、TIFF、GIFに対応します。GIFは先頭フレームを
使用します。ディレクトリsymlinkは再帰しません。壊れた画像は記録して残りを処理し、
最後に失敗一覧をstderrへ出して終了コード1を返します。

前処理はモデルの学習条件に合わせます。共通でEXIF向き補正を行い、OppaiOracleは
透過部分のRGB `(114, 114, 114)` への合成、拡大しないbilinear letterbox、
padding mask、mean/std 0.5の正規化を行います。Camie v2はRGB
`(124, 116, 104)` のLanczos letterbox（小さい画像は拡大）とImageNet正規化を行います。

## 開発

```bash
uv run --extra gui pytest
uv run ruff check .
uv run --extra gui mypy
```

実モデルを取得してOppaiOracle V1/V1.1とCamie v2をスモークテストする場合:

```bash
NEKOTAGGER_TEST_DEVICE=cuda:0 uv run pytest --run-model tests/test_model_smoke.py
```

モデル固有処理は共通CLI・探索・出力処理から分離されています。別taggerを追加するときは、
`Tagger` protocolを実装しregistryへ登録します。モデル自身がタグカテゴリを持つ場合は
`CategoryProvider` protocolも実装すると、外部のカテゴリ辞書なしで除外できます。

## ライセンス

nekotagger本体は[BSD Zero Clause License（0BSD）](LICENSE)で提供します。外部から
取得するモデル、メタデータ、依存パッケージには、それぞれの配布元が定めるライセンスが
適用されます。

### モデルの注意事項

OppaiOracleモデルはApache License 2.0で配布されています。モデル作者は、色、髪の長さ、
身体サイズ、小物などの隣接タグに学習データ由来の混同があり、出力は人間が確認するよう
明記しています。このツールもモデル出力を正解データとはみなしません。

Camie Tagger v2のモデルリポジトリはGNU GPL v3.0と表示されています。ONNXモデル、
タグメタデータ、作者の参照コードはnekotaggerに同梱・再配布せず、利用時に元の
Hugging Faceリポジトリから共有キャッシュへ取得します。モデルキャッシュを第三者へ
再配布する場合は、Camie v2側のGPL-3.0条件を別途守る必要があります。学習元として
記載されている `p1atdev/danbooru-2024` には、確認時点で明示的なライセンス表示が
ありません。

どちらのアダプタも、モデル配布物の公開I/O・メタデータ仕様に基づく独立実装です。
作者の推論・学習・UIコードは複製していません。
