# flode-flybrain

ショウジョウバエの全脳モデルを [flode](https://pypi.org/project/flode/) のブロックとして提供する。

## 概要

| 項目 | 内容 |
|---|---|
| 提供物 | flode のブロック `FlyBrain` (1 個) |
| モデル | 配線図の全ニューロンを、スパイクするニューロン (LIF) として計算する |
| 配線図 | FlyWire 783 (138,639 ニューロン、15,091,983 結合)。任意で MaleCNS v1.0 |
| 動作環境 | Python 3.11 以上。GPU は任意 |
| 位置づけ | 独立したプロジェクト。FlyWire / FlyEM プロジェクトとは無関係 |

## flode

動的システムをブロック線図で組み立てて実行するシミュレータ (Python 製)。
ブラウザ上の GUI でブロックを配置・接続して実行する。Python からの実行も可能。

## 機能

- ニューロン群 (型・左右・ID で指定) への入力
- ニューロン群の発火率・膜電位の記録
- ニューロンの停止、結合の切断 (実行前および実行中)
- あるニューロンの上流・下流にある細胞型の検索
- flode の他のブロック (刺激パターン、制御器、体のモデルなど) との接続

## 導入

```sh
pip install flode

git clone https://github.com/aramoto99/flode-flybrain.git
cd flode-flybrain
pip install -r requirements.txt     # PyTorch ほか
python scripts/prepare_flywire.py   # 配線図のダウンロードと変換

flode
```

| コマンド | 内容 |
|---|---|
| `prepare_flywire.py` | 約 135 MB をダウンロードし、`data/` に計約 370 MB を生成する |
| `flode` | ブラウザに GUI を開く。`flode-flybrain` フォルダ内で起動する (同フォルダの `blocks/` からブロックを読む) |

## 動作確認

1. GUI 左の「ワークスペース」で `examples/shiu2024_sugar_to_mn9.flw.json` を開く。
2. 実行する (F9)。

| 項目 | 内容 |
|---|---|
| 例の内容 | 甘味の味覚ニューロンを 150 Hz で刺激し、運動ニューロン MN9 の発火を記録する |
| 期待される結果 | 表示ブロックの値が 77 前後 (1 秒間の MN9 の発火数) |
| 所要時間 | 5〜7 秒 (CPU) |
| メモリ | 約 1 GB |

### 「不明なブロック」と表示される場合

| 項目 | 内容 |
|---|---|
| 原因 | `data/flywire_783.npz` が無い |
| 対処 | `python scripts/prepare_flywire.py` を実行し、GUI 左の「ライブラリ」下部の「再読み込み」を押す |
| 詳細 | 「ライブラリ」下部の「読み込みエラー」に表示される |

## GPU (任意)

NVIDIA の GPU、CUDA 版の PyTorch、CuPy の 3 つがそろうと高速な方式で動く。
`pip install -r requirements.txt` より前に次を実行する。

```sh
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install "cupy-cuda12x[ctk]"
```

| 項目 | 内容 |
|---|---|
| 効果 | 同梱の例の所要時間が約 0.1 秒になる (RTX 4070 SUPER で計測。起動後の初回のみ準備に数秒) |
| `cu132` | CUDA の版。環境に合う指定は https://pytorch.org/get-started/locally/ を参照。CuPy は `cupy-cuda12x` のままでよい (上の組み合わせで確認) |
| CPU 版の PyTorch が導入済みの場合 | 先に `pip uninstall torch` を実行する (そのままでは CUDA 版に入れ替わらない)。Windows では `requirements.txt` だけだと CPU 版が入る |
| CuPy が無い場合 | PyTorch が CUDA 版でも速くならない |
| 確認方法 | 実行後、GUI 下部の「ログ」に `on cuda (kernel engine)` と表示される |

## FlyBrain ブロック

場所: GUI 左の「ライブラリ」→「ワークスペース」→ flybrain。

`inputs` と `outputs` は 1 行が 1 ポート。書式は `名前@モード: 条件`。

| 行の例 | 種別 | 意味 |
|---|---|---|
| `sugar: type=LB3b\|LB3c` | 入力 | 甘味ニューロンへのポアソン入力 [Hz] |
| `MN9: type=CB0701` | 出力 | MN9 の発火率 [Hz] |
| `MN9v@voltage: type=CB0701` | 出力 | MN9 の膜電位 [mV] |
| `stop@silence: type=CB0701` | 入力 | 値が 0.5 を超えている間、MN9 を停止する |
| `dn2mn9: type=DNge062 -> type=CB0701` | 出力 | DNge062 から MN9 へ送られたシナプス入力 [mV] |

- 行の作成: インスペクタの「+ 追加」(細胞の型を検索して選択する)。
- 全引数の説明: インスペクタ、および `blocks/fly_brain.py` の docstring。
- 入力が強すぎると、入力を止めても多数のニューロンが発火し続ける状態になることがある。
  この場合「ログ」に警告 (runaway) が出る。対処は、入力の率を下げるか、入力するニューロンを絞る。

## MaleCNS (任意)

MaleCNS v1.0 の配線図 (オスの脳 + 腹側神経索、166,700 ニューロン) を同じブロックで使用できる。

1. 次の 3 ファイル (計約 1.1 GB) を `data/raw/` に置く。
   取得元: `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/` + ファイル名
   - `body-annotations-male-cns-v1.0-minconf-0.5.feather`
   - `body-neurotransmitters-male-cns-v1.0.feather`
   - `connectome-weights-male-cns-v1.0-minconf-0.5.feather`
2. `pip install pandas` の後、`python scripts/prepare_malecns.py` を実行する
   (約 1 分。`data/malecns_v1.0.npz`、約 440 MB を生成する)。
3. ブロックの `data_file` を `data/malecns_v1.0.npz` に変更し、`inputs` と `outputs` を選び直す。

注意:

- 細胞の型の名前は FlyWire と異なる (例: MN9 は FlyWire で `CB0701`、MaleCNS で `MN9`)。
- `data_file` の変更後、該当するニューロンが無い行は赤く表示される。「+ 追加」で選び直し、赤い行は「削除」する。
- `w_syn` の既定値 (0.275) は FlyWire 用。MaleCNS 用には未調整で、同じ入力でも活動が広がりやすく、上記の警告が出やすい。
- `data/flywire_783.npz` は MaleCNS のみを使う場合も必要 (ブロックの既定値が参照する。無いとブロックが読み込まれない)。

## データとライセンス

リポジトリに含まれるのはコードのみ。配線図のデータは各提供元から取得し、各提供元の条件に従う。

| 対象 | 提供元 | ライセンス・条件 |
|---|---|---|
| このリポジトリのコード | — | MIT (`LICENSE` を参照) |
| モデルの式と定数、例のニューロン ID | Shiu et al. 2024 とそのコード [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) | 論文: CC BY 4.0。コード: MIT, Copyright (c) 2023 Philip Shiu and Nico Spiller |
| FlyWire 783 の結合 (`Connectivity_783.parquet`, `Completeness_783.csv`) | [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) (FlyWire 由来) | FlyWire の条件。[FlyWire のガイドライン](https://flywire.ai/guidelines)は CC BY-NC 4.0 (非営利)、[783 版の Zenodo の記録](https://zenodo.org/records/10676866)は CC BY 4.0 と記載 |
| FlyWire の細胞型の注釈 (v3.2.0) | [flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations) | ライセンスファイルなし。同リポジトリが求める文献を引用する (下記) |
| MaleCNS v1.0 (任意) | [Janelia FlyEM](https://www.janelia.org/project-team/flyem) | CC BY 4.0 |

FlyWire のデータから得た結果・図は、同データの派生物にあたる。下記の文献を引用し、該当する場合は非営利の条件に従う。

## 引用

FlyWire のデータを使う場合:

- Shiu, P. K. et al. A Drosophila computational brain model reveals sensorimotor processing.
  *Nature* 634, 210–219 (2024). doi:10.1038/s41586-024-07763-9
- Dorkenwald, S. et al. Neuronal wiring diagram of an adult brain. *Nature* 634, 124–138 (2024).
  doi:10.1038/s41586-024-07558-y
- Schlegel, P. et al. Whole-brain annotation and multi-connectome cell typing of *Drosophila*.
  *Nature* 634, 139–152 (2024). doi:10.1038/s41586-024-07686-5
- Zheng, Z. et al. A complete electron microscopy volume of the brain of adult *Drosophila
  melanogaster*. *Cell* 174, 730–743 (2018). doi:10.1016/j.cell.2018.06.019
- Eckstein, N. et al. Neurotransmitter classification from electron microscopy images at
  synaptic sites in *Drosophila melanogaster*. *Cell* 187, 2574–2594 (2024).
  doi:10.1016/j.cell.2024.03.016 (興奮性・抑制性の符号)

細胞型の注釈 (v3.2.0) が追加で求める文献:

- Matsliah, A. et al. Neuronal parts list and wiring diagram for a visual system. *Nature* 634,
  166–180 (2024). doi:10.1038/s41586-024-07981-1
- Berg, S. et al. Sexual dimorphism in the complete *Drosophila* male central nervous system
  connectome. *Cell* 189, 5504–5526 (2026). doi:10.1016/j.cell.2026.08.015
- Tastekin, I. et al. The complete gustatory connectome of adult *Drosophila* reveals how taste
  guides feeding, foraging, and social behavior. *Cell* 189, 5527–5551 (2026).
  doi:10.1016/j.cell.2026.08.016

全体の一覧: [FlyWire の引用表](https://codex.flywire.ai/about_flywire)。

MaleCNS のデータを使う場合: 上記の Berg et al. (2026)。
