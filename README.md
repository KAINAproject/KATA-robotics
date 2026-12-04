# KATA — 型

Knowledge-guided Assembly for Task Acquisition。Jetsonで技能を組み合わせて実行するロボット制御プロジェクト。最初のタスクは、現行のカップとやかんの教示軌道を使う `SadoCupYakan v2 AnchorReplay`。スマホで開始・停止・初期姿勢への移動を操作できる。

## 起動

Jetsonの `~/KATA` にモデル・参照データ・Dockerイメージを配置してある。

```bash
cd ~/KATA
make dry-run
```

起動時に表示されたURLを、Jetsonと同じTailscaleネットワークに参加しているスマホで開く。既定のポートは18991。Tailscaleが使えない場合はループバックにバインドする。LANのアドレスなどを使う場合は `KATA_WEB_IP` と `KATA_WEB_PORT` で公開先を指定できる。

| コマンド | 動作 |
|---|---|
| `make dry-run` | 6サービスを起動。「ドライランを開始」で録画・教示データを使い、実機と同じタスク定義を50 Hzの模擬関節フィードバックで再生する。 |
| `make live` | 同じWeb操作を実機モードに切り替え、4台のカメラと制御PC向けネットワークを追加する。関節指令の送信は「再生を開始」か「初期姿勢へ移動」で始まる。 |
| `make status` / `make down` | KATAのコンテナの状態を表示する / KATAを終了する。 |
| `make test` | 一時的な別のComposeプロジェクトで回帰試験・GPU試験を実行する。模擬制御PCと合成RGB-D試験は実機から隔離して動く。 |

実機で使うときは、4台のカメラをKATAが取得でき、制御PCの指令入力を使う送信元がKATAだけであることを確認する。KATAは同時に1つの操作を受け付ける。旧環境のプロセスと排他制御を共有しない。

## モジュールと通信

`trajectory` は軌道スキルの分類で、配下の各サービスが独立したDockerコンテナとして動く。スキルIDの呼出先に対応する階層を枠で示す。実線は通常の呼び出し、点線は実機モードで追加される接続。

```mermaid
flowchart TB
    phone["スマホのブラウザ"]
    pc["外部制御PC"]
    subgraph kata["Jetson / KATA"]
        web["web<br/>操作画面"]
        executor["executor<br/>タスク定義の順にスキルを実行"]
        perception["perception<br/>物体認識・時刻同期"]
        subgraph trajectory["trajectory / 軌道スキル"]
            ik["reference-ik<br/>Pinocchio IK・参照軌道の再生"]
            dp["wrist-dp<br/>カップ把持位置の補正"]
        end
        io["robot-io<br/>50 Hzの補間・送信"]
        subgraph cameras["カメラ取得 / 実機モード"]
            d435["d435"]
            gemini["gemini"]
            wl["wrist-left"]
            wr["wrist-right"]
        end
    end
    phone -->|HTTP| web
    web -->|開始・停止・状態| executor
    executor -->|観測・再観測| perception
    executor -->|計画・接近・搬送・ホーム| ik
    executor -->|左右の把持補正| dp
    executor -->|停止・終了| io
    dp -->|画像履歴・マスクを要求| perception
    ik -->|参照軌道の区間| io
    dp -->|把持補正の区間| io
    cameras -.->|共有メモリ| perception
    perception -.->|関節実測履歴を要求| io
    io -.->|Zenoh / UDP・指令送信と実測受信| pc
```

観測済みアンカー、接近終了時の姿勢、補正後の軌道は実行ID・ステップ番号付きで `/runs` に保存する。両方の軌道スキルが同じ送信セッションを使い、切り替え中の保持は `robot-io` が担当する。

| サービス | 実装と通信 |
|---|---|
| `web` | スマホ画面と開始・停止・初期姿勢・状態取得の4つのHTTP経路。外部へ公開するのはこのWebポートだけ。 |
| `executor` | タスクJSONを展開し、スキルを順に呼んで結果と実行状態を記録する。コンテナはPython標準ライブラリで動く。 |
| `perception` | D435の机・カップの位置推定、左右手首・Geminiのカップと手のマスク生成、画像と関節実測の時刻合わせを担当する。ライブではカメラ用メモリを読む。 |
| `trajectory/reference-ik` | アンカーから参照軌道を変換し、Pinocchio IKで38関節の軌道を作る。初期姿勢、把持前の接近、補正後の搬送・設置、やかんの教示区間を再生する。 |
| `trajectory/wrist-dp` | カップ把持用。接近終了時の姿勢を受け取り、同期マスク・手先実測姿勢からGPUで局所補正を推論する。実機では5 Hzで補正のIKを解いてI/Oに送り、把持から教示軌道へ戻るための関節列を保存する。 |
| `robot-io` | 実機モードで唯一制御PC向けのネットワークに参加する。ROS 2 CDRで `joint_states` を読み、既存のPC入力 `kaina/policyhub/command` へ直接送信する。録画モードでは同じ送信ループをコンテナ内の模擬関節に接続する。 |

50 Hzの補間・送信は `robot-io` の専用スレッドで動く。推論やスキル切替の間は直前の指令を保持する。スマホの停止操作は実行IDを指定してI/Oへ直接伝わる。実行器の終了は実行ごとのファイルロックでも検出し、遅れて届いた区間による再開を防ぐ。

## AnchorReplayの実行順

`library/tasks/sadocupyakan-v2.json` の14ステップを `executor` が直接呼ぶ。

| ステップ | 呼出先と動作 |
|---|---|
| 1〜5 | `perception` で右側のカップと机を観測 → `reference-ik` で540フレームを計画 → `perception` で照合 → `reference-ik` で初期姿勢へ移動 → `perception` で再照合 |
| 6〜8 | 右手で `reference-ik` が接近 → `wrist-dp` が把持位置を補正 → `reference-ik` が搬送・設置 |
| 9〜10 | `reference-ik` がやかんの教示区間を再生し、フレーム328を送信 → `perception` が送信時刻より後の観測でカップの位置を更新 |
| 11〜14 | 左手で `reference-ik` が新しいアンカーに合わせて接近 → `wrist-dp` が把持位置を補正 → `reference-ik` が搬送・設置 → `reference-ik` が初期姿勢に復帰 |

D435と手首DPは異なる新しい観測で3回連続してカップを検出できない場合に `target_not_detected` を返す。新しい観測が取得できない場合は `observation_unavailable` となる。画面の「完了」は再生の完了を示す。把持・設置の物理的な成否判定は今後の実装項目。

録画ドライランのD435アンカーには以前のドライランと同じ教示アンカーと既定オフセットを使う。左右の手首GPU推論は実際の録画JPEGを認識サービスでマスク化して期待値と比較する。送信する模擬軌道には基準計画を使う。実機の閉ループ補正には動作中に取得した新しい画像と関節実測を使う。

## タスクとスキルの追加

`library/skills.json` はスキルごとのサービスと操作を定義する。タスクJSONの各ステップは `skill`、`profile`、必要に応じて腕や区間などの `args` を持つ。`service` の階層名を実際のDockerサービスへ解決する。従来の `anchor-replay-v1` と、腕を指定する `replay-anchored` も、個別のスキル呼び出しに展開する。実行に使ったプロファイルは実行ごとに保存する。

実行状態は `runs/<実行ID>/state.json`。各ステップは小さな成果物参照を渡し、観測は `step-N/scene.json`、軌道は計画ステップの `plan/trajectory.npz`、フレーム境界の指令・送信時刻は `boundary.json` に記録する。接近スキルと補正スキル間では `handoff.json`・`approach.npz`、補正スキルと搬送スキル間では `correction.json`・`correction.npz` を渡す。各受け手が腕、発行元ステップ、データのSHA-256を照合する。I/Oの全指令と実測値は `robot-io.jsonl`、送信件数と終了理由は `robot-io.json` に保存する。

## 再構築と検証

`kata/` に実行器、観測の再試行、送信ログ処理、手首カメラの起動処理を置く。`compat/` は現行版から移したアンカー計画・視覚補正・送信処理・推論サービス、`vendor/` は推論と手首カメラに必要な既存Pythonモジュール。Pinocchio・CUDA・Zenoh/CDRなどは検証済みのJetson用ベースイメージを使う。

既存Jetsonから初めて移行するときのコマンドは `./scripts/import-baseline /path/to/kaina-policy-platform`。教示とエンコーダのSHA-256、diffusion-policyのコミットを確認し、資産をKATAの `assets/` にコピーする。4つの既存Dockerイメージに固定IDからKATA専用タグを付ける。移行後の起動とビルドはKATAのソース、コピーした資産、Jetson内のDockerイメージで完結する。別のJetsonへの移設にはGit管理のソースに加え、`assets/` と対応するイメージ（およびWeb用の `python:3.12-slim`）が必要になる。

`make test` は軌道互換性、GPU推論、未検出・再検出、停止・再起動を確認する。合成の空の机を別コンテナのD435共有メモリから認識する試験と、隔離した模擬制御PCへ実際の `robot-io` がZenoh UDPで連続送信する試験を含む。最後にWebから停止と再生を行い、14回の直接呼び出し、旧版の関節軌道・時刻・手先姿勢のSHA-256、左右のGPU出力、7つの再生区間の全指令と受け渡し姿勢、328の送信と再観測の時刻順、実機送信0件を検証する。
