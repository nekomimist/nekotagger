# nekotagger

[OppaiOracle](https://huggingface.co/Grio43/OppaiOracle)、
[Camie Tagger v2](https://huggingface.co/Camais03/camie-tagger-v2)、
[PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0)
に対応する、拡張可能な画像taggerです。CLIでは、単一画像は標準出力へ、
ディレクトリは画像の相対構造を保った `.txt` ファイルへタグを出力します。
デスクトップGUIでは、画像を見ながらタグを確認・編集できます。

## セットアップ

Python 3.11〜3.13 に対応しています。Python環境と依存関係は `uv` で管理します。

```bash
uv sync
```

初回のモデル利用時にHugging FaceからONNXモデルを取得します。OppaiOracle V1.1は
約1GB、Camie v2は約789MB（別途メタデータ約7.8MB）、PixAI v1.0は約982MBです。CUDA 12/cuDNN 9の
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

- 画面上部の「文字サイズ」で「小」（既定）と「大」（小の約150%）を切り替えられます。
  ツールチップにも同じ文字サイズがすぐに反映され、長いタグ一覧は折り返して表示されます。
  次回起動時も選んだサイズで開きます。
- メインウィンドウは前回のサイズと最大化状態で開きます。小さい画面ではタスクバーを除いた範囲に
  収まるように縮めます。そのまま閉じれば大きい画面で元のサイズに戻り、自分でサイズを変えると
  次回からその寸法を使います。画面に入りきらない操作にはスクロールで移動できます。
- 「推論設定」の「タグ付け方式」で「3モデル統合 + Vision LLM (推奨)」を選ぶと、
  CLI の `--mode consensus` と同じ判定を使います。LLM の API URL とモデル名を入力してください。
  LLM を使わずに投票だけで判定するには「3モデル多数決」を選びます。初期設定は「単一Tagger」です。
- 統合結果は画像を選んで確認できます。「保存するタグ」のタグを選ぶと、票数、投票したモデル、
  採用・保留の理由が表示されます。LLM に照会したタグには観察結果と根拠も付きます。
  「選んだタグを外す」で取り除き、「保留・未追加のタグ」を開くと候補を個別に追加できます。
- 「保存するrating」で区分を1つ選べます。「投票内訳」を開くと、各モデルの投票先、
  しきい値を通った元ラベルとスコア、棄権理由を確認できます。区分を選び直すと既存の
  ratingを置き換え、「保存しない」を選ぶとratingを外します。
- 「選択画像をタグ付け」は選択中の方式で予測をやり直します。既存のタグや手直ししたタグに
  新しい予測を適用するには「予測を反映…」で追加・削除の差分を確認します。
  LLM 確認に失敗したときは「LLM確認だけ再試行」で3モデルの投票結果を再利用できます。
- 「プレビューを拡大」で元画像を開き、ホイールでポインター位置を中心に拡大・縮小できます。
  ドラッグで表示位置を移動し、「100%」で等倍に切り替えられます。
  拡大窓を開いたまま一覧の行を切り替えると、編集中の画像に追従します。
  「画面に合わせる」は次の画像も全体表示し、手動ズームは倍率を保って画像の中央に移ります。
- 行のチェックや Shift/Ctrl で画像を複数選び、「一括編集」で同じタグを追加・削除・リネームできます。
  操作を反映する前に、変更する件数と編集待ちの件数を表示します。
- 保存予定のタグから削除候補を探すには、タグ付けボタン横のメニューで「現在のタグをLLMでレビュー」を
  選びます。単一TaggerでLLMを設定した場合は、新しい予測も自動でレビューします。
  表示された候補ごとに「保持」または「削除」を選べます。
- 「OK」で確定した推論設定は次回の起動時にも復元します。起動オプションでレビュー先を指定すると、
  その起動時の設定を上書きできます。APIキーは環境変数 `NEKOTAGGER_REVIEW_API_KEY` から読み込みます。
- 「元に戻す」で一括操作を含む直前の編集を取り消せます。「保存」または `Ctrl+S` で
  未保存のタグを書き込みます。失敗した行は未保存のまま残ります。

### Vision LLM のエラーを調べる

3モデル統合では、出力上限で終了し（`finish_reason=length`）、かつ回答の末尾に
長い反復がある場合だけ、同じ縮小画像で「各選択肢は1回まで」と指示を加えて
1回だけ自動再試行します。反復の目安は、空白だけではない同じ1〜128文字の並びが
5回以上連続し、合計100文字以上続くことです。途中までの回答は採用しません。
再試行も失敗した場合は、従来どおりGUIで「LLM確認だけ再試行」を選べます。
描法補完と削除候補の確認には、この自動再試行は適用されません。

GUI・CLI 共通で、通信エラー、未完了の応答、JSONの解析失敗などを
`%LOCALAPPDATA%\nekotagger\logs\llm-errors.jsonl` に1行ずつ記録します。
`LOCALAPPDATA` がない環境では `$XDG_STATE_HOME`（既定は `~/.local/state`）を使います。
画面や標準エラーに出た `id` で検索すると、処理の種類、モデル名、HTTPステータス、
終了理由、トークン数、反復の長さと回数、所要時間を確認できます。
ループから復旧した場合は同じ `id` で `failed` と `recovered` が並びます。
このログには画像、画像のパス、タグ、指示文、回答本文、接続先、APIキーを含めません。

### 予測からタグを除外する

「推論設定」→「予測から除外するタグ」で指定します。初期設定では何も除外しません。
設定は次に開始するタグ付けから有効になり、既存のタグや編集中の下書きは変更しません。
「OK」で確定した設定は次回の起動時にも復元され、作業ファイルにも保存されます。

- 「固有名をまとめて除外」は CLI の `--exclude-named` と同じです。作者名、PixAI の
  作者・作風、作品・シリーズ、キャラクターを一括で選択・解除します。たとえば作品名だけ
  残したい場合は、一括選択後に「作品・シリーズ」をオフにします。
- カテゴリは個別に指定できます。単一Taggerでグレー表示の項目は選択を保持しますが、
  そのモデルには適用しません。「年」は Camie のみ、「作者・作風」は PixAI のみです。
- 「個別タグを除外」を開くと、カンマまたは改行で複数のタグを指定できます。
  `blue eyes` と `blue_eyes` は同じタグです。`highres` を残して `ai-generated` だけ
  外すには「メタ情報」をオフにして `ai-generated` を入力します。

単一Taggerでは最大タグ数を適用する前に除外します。3モデル多数決・統合では、
どれかのモデルで除外カテゴリに該当したタグ名を全モデルの投票対象から外します。
たとえば `kantoku` は「作者名」と「作者・作風」のどちらを選んでも外れます。
閲覧区分の除外には[CLI と同じ投票規則](#3モデルのrating投票)を使います。

設定画面には対応する CLI オプションと、キャッシュ済みの語彙・辞書で確認できる場合は
除外件数とタグの例を表示します。件数はモデルの語彙全体に対するもので、画像ごとの
予測件数ではありません。確認のためのダウンロードや画像の送信は行いません。
Vision LLM による描法タグの補完は独立しており、対象は「描法タグの補完」で指定します。

### 描法タグを Vision LLM で補完する

「推論設定」で LLM の API URL とモデル名を指定します。単一Tagger、多数決、統合の
どの方式でも使えます。描法の判定は通常のレビューとは別に、JPEG 1枚と判定用の指示を
同じ接続先へ送ります。ファイル名と既存タグは判定に使いません。

「描法タグの補完」で自動判定と自動採用を設定します。初期設定はどちらもオフです。
以前の「自動補完」の設定は自動判定に引き継がれ、自動採用はオフになります。

- **タグ付けと一緒に判定して後から確認する**には「タグ付け時に Vision LLM で描法を
  自動判定する」だけをオンにします。判定結果は候補として残り、「追加」を選ぶまで
  下書きや保存する `.txt` には入りません。
- **新規の下書きに自動で追加する**には「新規の下書きでは描法タグを自動採用する」も
  オンにします。通常の予測件数とは別に最大1タグを追加します。既存のタグや手直しが
  ある場合、別の描法タグがある場合は候補として表示します。
- **手動で判定する**には画像を選択して「選択画像をタグ付け」横のメニューから
  「描法タグをLLMで補完」を選びます。自動判定がオフでも実行でき、自動採用の設定に
  かかわらず候補を表示します。Tagger の再実行や削除レビューは行いません。

「描法の追加候補あり」で絞り込み、右側の根拠を見て「追加」または「見送る」を選びます。
別の描法がある場合は「両方残す」で追加できます。同じタグがある場合は、空白と `_` の
違いを無視して重複を避けます。未確認の候補を次回も確認するには作業ファイルを使います。

「描法タグの補完」→「モデル別設定」の初期値は「自動」です。LLM モデル名に応じて
描法判定の指示と画像の長辺を切り替えます。手動補完にも同じ設定を使います。

- **Qwen4 向け（長辺512px）**　`qwen4-35b-a3b` などの Qwen4 で選ばれます。
  人物に彩色や陰影があり、背景の広い範囲が白地の細い線描なら `draft`、
  人物を含むほぼ全体が塗りのない輪郭線なら `lineart` と判定するよう指示します。
- **標準（長辺768px）**　Qwen 3.8 Flash Next、Artemis などでは従来の指示を使います。

モデル名に Qwen4 を含まない別名で運用する場合は「Qwen4 向け」を直接選べます。
従来の設定と比較するときは「標準」を選びます。モデル別設定は描法判定にだけ適用し、
3モデル統合のレビューや処理済みのタグは変更しません。

「明確な特徴のみ」はセル塗りがはっきりした絵に絞り、「広めに拾う」は部分的な
グラデーションを許容します。鉛筆画風 `graphite_(medium)`、下描き風 `draft`、
線画 `lineart`、水彩風 `watercolor_effect`、セル塗り `anime_coloring` の順で
主役と背景を見ます。実際に使った画材や制作段階を断定するものではありません。
判定が曖昧な場合や対象から外したタグに該当する場合は、描法を追加しません。

追加と見送りは「元に戻す」で取り消せます。画像ごとの `.txt` への反映は「保存」で行います。
作業ファイルには判定結果・根拠と処理待ちの依頼を記録します。通信に失敗した行は
「描法だけ再試行」で現在の設定を使って候補を取得できます。

### 中断した編集を再開する

1. 画像フォルダーを開き、「作業ファイル」→「作業ファイルを作成…」で、新しい
   `.nekotagger` ファイルを作成します。以降は、下書き、予測と根拠、ratingの票、
   削除候補と確認結果、レビュー待ちの依頼、編集中の画像を自動保存します。
2. ウィンドウを閉じ、次回「作業ファイルを開く…」で同じファイルを開きます。
   コマンドからも `uv run --extra gui nekotagger-gui 作業.nekotagger` で開けます。
3. レビュー済みの画像はそのまま編集できます。Taggerの処理待ちはタグ付けから、
   投票済みの画像は保存した照会内容でLLM確認から再開します。中断時に返答を記録できなかった
   問い合わせは画像単位で再送します。通信エラーで止まった行は「LLM確認だけ再試行」で再開できます。

作業ファイルはSQLite形式です。タグを画像ごとの `.txt` に書き出す操作は「保存」または
`Ctrl+S` です。元画像と出力先は作業ファイルからの相対パス（別ドライブでは絶対パス）で
参照します。元画像のサイズ・更新日時や既存の `.txt` の内容が変わった行は確認待ちになり、
「変更されたファイルを確認…」で手直しを引き継げます。再開先のLLMが現在の設定と異なる場合は
接続先を表示します。APIキーは起動時の環境変数を使用します。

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

### 3モデルを組み合わせる

`--mode consensus` はOppaiOracle V1.1、Camie v2、PixAI v1.0をそれぞれの既定しきい値で動かし、
原則として2票以上のタグを採用します。競合する2票の候補はOppaiOracle＋Camieを優先して確認し、
強い単独票はOppaiOracleを優先して画像あたり最大3タグを確認します。
Vision LLMには画像と対象属性の選択肢を送り、照会した候補は観察結果が裏付けた場合に採用します。
照会しなかった単独票は保留です。CLIは採用タグを出力します。

```bash
uv run nekotagger image.png --mode consensus --review-url http://localhost:1234/v1 --review-model your-vision-model
uv run nekotagger ./images -r -o ./tags --mode majority
```

`--mode majority` は2票以上のタグを採用し、LLMへの問い合わせを省きます。
どちらの方式も集計前に候補を件数で打ち切らず、`--max-tags` は採用判定後に適用します。
既定の件数は無制限です。カテゴリや個別タグの除外は投票前に適用します。
統合モードのLLM確認が失敗した画像は出力を見送り、ディレクトリ処理では残りを続行して終了コード1を返します。

### 3モデルのrating投票

`consensus` と `majority` は閲覧区分を `rating:general`、`rating:sensitive`、
`rating:questionable`、`rating:explicit` の4区分に揃えます。各モデルは既定しきい値を
通ったratingのうち最高点の1区分に投票し、2票以上集まった区分を1つだけ出力します。
最高点が同点、候補なし、第一候補が除外対象の場合、そのモデルは棄権します。
2票に届かなければratingは保留です。ratingの投票にはLLMを使いません。

採用したratingは `--max-tags` の件数に含め、上限内に1枠確保します。
`--exclude-category rating` で全区分を除外できます。`--exclude-tag rating:s` は
`rating_sensitive` と `rating:sensitive` にも効きます。単一Taggerでの出力はモデル固有の表記です。

### 単一Taggerを使う

既定はOppaiOracle V1.1（448×448）、threshold 0.65、confidence順の最大50タグです。

```bash
# 高速な320×320版
uv run nekotagger image.png --variant v1

# Camie Tagger v2（512×512、70,527タグ）
uv run nekotagger image.png --tagger camie-v2

# PixAI Tagger v1.0（1008×1008、30,877タグ）
uv run nekotagger image.png --tagger pixai-v1

# 閾値と件数を変更（0は件数制限なし）
uv run nekotagger image.png --threshold 0.76 --max-tags 0

# モデルのraw tag名を維持
uv run nekotagger image.png --keep-underscores
```

通常はunderscoreを空白へ変換し、カンマと空白で区切ります。`<PAD>` と `<UNK>` は
OppaiOracleの出力から常に除外します。

Camie v2の既定thresholdは、モデル作者がmacro最適化として推奨する `0.492` です。
より頻出タグ寄りのmicro最適化値を使う場合は `--threshold 0.614` を指定します。
`--variant` はOppaiOracle専用です。

PixAI v1.0は、既定でモデル推奨のカテゴリ別しきい値を使います。
一般タグは0.17、キャラクターは0.27、作風は0.15、作品は0.24、メタは0.17、閲覧区分は0.41です。
`--threshold` を指定すると全カテゴリに同じ値を使います。
GUIでは「推論設定」の「Tagger」で「PixAI Tagger v1.0」を選びます。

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
`rating`, `year`, `style` です。PixAI v1.0は作風や作者名を `style` に分類します。
`year` はCamie v2で使えます。

カテゴリの意味と代表例:

| カテゴリ | 意味 | 例 |
| --- | --- | --- |
| `general` | 画像に見えている人物、物、特徴、構図 | `1girl`, `long_hair`, `blue_eyes` |
| `artist` | 作者・サークル名 | `kantoku`, `refeia` |
| `style` | PixAI v1.0が推定した作風 | `bkub`, `ebifurya` |
| `copyright` | 作品、シリーズ、フランチャイズ名 | `kantai_collection`, `umamusume`, `onii-chan_wa_oshimai!` |
| `character` | キャラクター名 | `hatsune_miku`, `rem_(re:zero)` |
| `meta` | 画像・投稿・制作方法・管理状態に関する情報 | `highres`, `official_art`, `commentary_request`, `ai-generated` |
| `rating` | Danbooruの閲覧区分 | `rating_general`, `rating_sensitive` |
| `year` | 推定制作・投稿年 | `year_2023`, `year_2024` |

Danbooruの `copyright` は法律上の著作権表示という意味ではなく、主に作品・シリーズ名を
表します。`--exclude-named` は `artist`, `copyright`, `character` をまとめて除外し、
`general` と `meta` は残します。PixAI v1.0の内蔵カテゴリを使うときは
`style`, `copyright`, `character` を除外します。

`meta` は範囲が広いため、`--exclude-category meta` を指定すると `ai-generated` だけでなく
`highres`, `official_art`, `translation_request` なども除外されます。AI生成タグだけを
除外したい場合は、カテゴリではなく個別タグを指定します。

```bash
# 作者名、シリーズ名、キャラクター名を除外
uv run nekotagger image.png --exclude-named

# AI生成を示すタグだけを除外
uv run nekotagger image.png --exclude-tag ai-generated
```

Camie v2とPixAI v1.0は、モデルに付属するメタデータで全タグのカテゴリを判定できます。

OppaiOracleのカテゴリ情報は
[ThetaCursed/danbooru-2026-clean-metadata](https://huggingface.co/datasets/ThetaCursed/danbooru-2026-clean-metadata)
の `tags_dictionary.parquet`（約7.5MB）を固定revisionから取得します。Danbooru APIへは
アクセスしません。初回だけHugging Faceから共有キャッシュへダウンロードし、2回目以降は
ネットワークへ接続せずキャッシュを使用します。

独自に取得した同じスキーマのファイルを使う場合は `--tag-metadata` を指定します。
Camie v2とPixAI v1.0でも明示指定した場合は、そのファイルのカテゴリを使用します。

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

単一Taggerモードで `--review-url` と `--review-model` を指定すると、画像とタグを指定先の
OpenAI互換APIに送ります。URLにはAPIのベースURL、モデル名には画像入力に
対応したモデルのIDを指定してください。認証が必要なサーバーでは環境変数
`NEKOTAGGER_REVIEW_API_KEY` にBearerトークンを設定します。

```bash
uv run nekotagger ./images -o ./reviewed --numbered --review-url http://localhost:1234/v1 --review-model your-vision-model
```

どのtaggerでも使えます。タグの除外と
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
ディレクトリ処理の既定バッチサイズは単一TaggerでCUDAなら4、CPUなら1、3モデルを使う方式では1です。必要なら
`--batch-size` で調整できます。PixAI v1.0のONNXモデルは入力が1枚固定なので、
バッチ内の画像を順番に推論します。

## 対応画像と失敗時の動作

ディレクトリ探索ではJPEG、PNG、WebP、BMP、TIFF、GIFに対応します。GIFは先頭フレームを
使用します。ディレクトリsymlinkは再帰しません。壊れた画像は記録して残りを処理し、
最後に失敗一覧をstderrへ出して終了コード1を返します。

前処理はモデルの学習条件に合わせます。共通でEXIF向き補正を行い、OppaiOracleは
透過部分のRGB `(114, 114, 114)` への合成、拡大しないbilinear letterbox、
padding mask、mean/std 0.5の正規化を行います。Camie v2はRGB
`(124, 116, 104)` のLanczos letterbox（小さい画像は拡大）とImageNet正規化を行います。
PixAI v1.0は透過部分を白に合成し、縦横比を保ってbilinearでリサイズします。
余白を黒で埋め、画素値を −1〜1 に正規化します。

## 開発

```bash
uv run --extra gui pytest
uv run ruff check .
uv run --extra gui mypy
```

全taggerの実モデルを取得してスモークテストする場合:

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

PixAI Tagger v1.0には、公式モデルをFP16に変換した
[nocturnaのONNX版](https://huggingface.co/nocturna/pixai-tagger-v1.0-onnx/tree/2d0a6a9e85c0152212e07d0c6529bda4ccac21f4)
を使用します。元モデルと変換版のライセンスはApache License 2.0です。

各アダプタは、モデル配布物の公開I/O・メタデータ仕様に基づく独立実装です。
作者の推論・学習・UIコードは複製していません。
