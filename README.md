# KATA — 型

Knowledge-guided Assembly for Task Acquisition。Jetsonで技能を組み合わせて実行するロボット制御プロジェクト。最初のタスクは、現行のカップとやかんの教示軌道を使う `SadoCupYakan v2 AnchorReplay`。通し教示を使う `sadocomplete` も、Foxgloveまたはスマホから開始・停止・初期姿勢への移動を操作できる。

## 起動

Jetsonの `~/KATA` にモデル・参照データ・Dockerイメージを配置してある。

```bash
cd ~/KATA
make dry-run
```

起動時に表示されたURLを、Jetsonと同じTailscaleネットワークに参加しているスマホで開く。既定のポートは18991。Tailscaleが使えない場合はループバックにバインドする。LANのアドレスなどを使う場合は `KATA_WEB_IP` と `KATA_WEB_PORT` で公開先を指定できる。

| コマンド | 動作 |
|---|---|
| `make dry-run` | 7サービスを起動。「ドライランを開始」で録画・教示データを使い、実機と同じタスク定義を50 Hzの模擬関節フィードバックで再生する。 |
| `make live` | 同じWeb操作を実機モードに切り替え、4台のカメラと制御PC向けネットワークを追加する。関節指令の送信は「再生を開始」か「初期姿勢へ移動」で始まる。 |
| `make status` / `make down` | KATAのコンテナの状態を表示する / KATAを終了する。 |
| `make test` | 一時的な別のComposeプロジェクトで回帰試験・GPU試験を実行する。模擬制御PCと合成RGB-D試験は実機から隔離して動く。 |

実機で使うときは、4台のカメラをKATAが取得でき、制御PCの指令入力を使う送信元がKATAだけであることを確認する。推論・初期位置移動は同時に1件、教示録画は独立して1件受け付ける。旧環境のプロセスと排他制御を共有しない。

## Foxglove で推論と録画を操作する

Jetson の Foxglove WebSocket は `ws://100.123.82.89:18992`。Foxglove に KATA Operator 拡張をインストールし、`foxglove/operator-layout.json` をインポートすると推論と録画をタブで切り替えられる。接続先ポートは `KATA_FOXGLOVE_PORT` で変更できる。[拡張と操作方法](foxglove/README.md)

## モジュールと通信

Executor がタスクの順番と各スキルの入出力を管理する。KATA の枠内で、名前が付いた各サービスはそれぞれ独立した Docker コンテナ。`trajectory` の枠は2種類の軌道スキルの所属を示す。

```mermaid
flowchart TB
    phone["スマホのブラウザ"]
    pc["外部制御PC"]
    subgraph studio["Foxglove デスクトップ"]
        subgraph extension["KATA Operator 拡張"]
            inferencePanel["推論パネル"]
            recordingPanel["録画パネル"]
        end
    end
    subgraph kata["Jetson / KATA"]
        web["web<br/>操作画面"]
        subgraph operator["Foxglove 操作"]
            bridge["foxglove<br/>サービスと実行ログの配信"]
        end
        executor["executor<br/>タスク実行・スキル呼び出し"]
        perception["perception<br/>物体認識・観測の時刻同期"]
        subgraph trajectory["trajectory / 軌道スキル"]
            ik["reference-ik<br/>Pinocchio IK・参照軌道再生"]
            dp["wrist-dp<br/>カップ補正・左右の茶碗・やかん・茶巾の把持接近DP"]
        end
        io["robot-io<br/>50 Hz の補間・送信"]
        replayCam["camera-replay<br/>ドライランの教示カメラ"]
        subgraph cameras["カメラ取得 / 実機モード"]
            d435["d435"]
            gemini["gemini"]
            wl["wrist-left"]
            wr["wrist-right"]
        end
    end
    d435 -->|共有メモリのXYZ・カラー| bridge
    replayCam -->|ドライランの同形式共有メモリ| bridge
    bridge -->|教示の再生位置| replayCam
    inferencePanel <-->|推論操作・関節・EE・観測点群・認識位置| bridge
    recordingPanel <-->|教示録画の操作・保存結果| bridge
    bridge <-->|推論・教示録画の操作と状態| executor
    phone <-->|Web 操作・表示| web
    web <-->|開始・停止・初期姿勢・状態| executor
    executor -->|観測・画像認識・教示録画| perception
    perception -.->|観測結果・同期マスク・録画の保存結果| executor
    executor -->|観測結果を渡して計画・接近・搬送| ik
    ik -.->|関節軌道の参照・再生する区間| executor
    executor -->|参照区間・把持側の同期観測を渡してDPを実行| dp
    dp -.->|DPの指令区間・最終指令と教示への復帰点| executor
    executor -->|区間の再生・実測取得・停止| io
    io -.->|関節実測・送信済みの姿勢と時刻| executor
    cameras -->|共有メモリの画像| perception
    io <-->|Zenoh / 指令・関節実測| pc
```

実線はスキルの呼び出しと外部接続、点線は Executor が受け取る結果。各スキル用 Docker ネットワークに Executor が参加し、Web・Perception・Reference IK・Wrist-DP・Robot I/O の接続先を分けている。

| サービス | 役割 |
|---|---|
| `web` | スマホの操作を Executor に送り、実行状態を表示する。 |
| `executor` | タスクをスキルに展開し、結果を次の入力に渡す。実行中のスキルが観測や区間再生を必要とすると、定義の `uses` から呼出先を決定し、その結果を待機中のスキルに返す。Python 標準ライブラリで動く。 |
| `foxglove` | 推論と教示録画の操作を Executor に渡し、実際のスキル呼び出しと関節指令の EE 軌跡を拡張へ配信する。 |
| `perception` | D435 から机・カップの姿勢を推定する。左右手首・Gemini のカップと手をマスク化し、Executor から受け取った関節実測と時刻を合わせる。通しのお点前では、茶碗を把持側の手首で確認して左右の手首RGBを返す。やかんと茶巾にはそれぞれの専用セグメンターを使う。 |
| `trajectory/reference-ik` | Executor から受け取ったアンカーで参照軌道を変換し、Pinocchio で38関節の軌道を生成する。ホーム・接近・搬送・やかんの各区間を Executor に返す。 |
| `trajectory/wrist-dp` | 接近終了時の姿勢と同期観測から、左右それぞれの把持位置を GPU で補正する。実機では5 Hzで補正と局所IKを解き、Executor に次の区間を返す。通しのお点前の茶碗には左右のCup Pick DPを使う。やかん・茶巾のスキルは対象別の学習済みDPで10点の掌軌道を予測し、先頭点を局所IKで関節指令に変換する。 |
| `robot-io` | Executor が指定した区間をローカルの50 Hzで補間・送信し、最後に送った関節姿勢と時刻を返す。実機では Zenoh で `joint_states` を受信し、制御PCの既存入力 `kaina/policyhub/command` へ送信する。録画モードは同じ周期で模擬関節を更新する。 |

スキルの切替中や次の補正の計算中は Robot I/O が直前の指令を保持する。スマホで停止すると、Executor が実行IDを指定して `stop-motion` を呼ぶ。実行器が終了した場合は実行ごとのファイルロックで検知する。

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

## sadoComplete の通し再生

Foxglove の推論ページまたはスマホのタスク欄で「通しのお点前（sadoComplete v0.1）」を選ぶ。API は既存の `POST /api/start` に `{"task":"sadocomplete","request_id":"<新しいUUID>"}` を渡す。

教示は v0.1 のエピソード6。MCAP の5分割（000008〜000012）を同一時計でつなぎ、教示指令を10 Hzで抽出した。参照の長さは267.2秒、2,673フレーム。v0.2 エピソード0には関節指令・実測ともに約2.16秒の欠落があった。

| 教示上の時刻 | Executor が呼ぶスキル | 動作 |
|---|---|---|
| 開始 | `plan-taught-reference` → `reference-home-v1` | 教示とロボットモデルを照合し、初期姿勢へ移動する。 |
| 0〜6.5秒 | `replay-taught-section` | 右手を茶碗の把持範囲まで近づける。 |
| 6.5〜9.4秒 | `grasp-right-cup-dp` | 右手用Cup Pick DPで茶碗へ接近する。 |
| 9.4〜39.3秒 | `replay-taught-section` | 指を閉じて茶碗を移し、やかんに向かう。 |
| 39.3〜51.0秒 | `grasp-kettle-dp` | 左手首でやかん全体をマスクし、左掌の接近軌道を更新する。 |
| 51.0〜87.2秒 | `replay-taught-section` | やかんを傾けて戻し、左手を茶碗へ近づける。 |
| 87.2〜92.5秒 | `grasp-left-cup-dp` | 左手用Cup Pick DPで移動後の茶碗へ接近する。 |
| 92.5〜136.1秒 | `replay-taught-section` | 茶碗の指閉じ・搬送から茶巾の接近開始までを再生する。 |
| 136.1〜140.0秒 | `grasp-chakin-dp` | 右手首で茶巾をマスクし、右掌の接近軌道を更新する。 |
| 140.0〜267.2秒、終了 | `replay-taught-section` → `reference-home-v1` | 茶巾の指閉じから最後まで再生し、初期姿勢に戻る。 |

4区間とも、撮影時刻に関節実測を合わせた2時刻の手首観測を使う。観測間隔は75〜125 ms。やかんと茶巾は把持側の手首マスクから1秒先までの掌軌道を10点予測し、100 ms先の点を指令に使う。逆の腕と指は教示指令に従う。次の参照区間はRobot I/Oが最後に送った38関節から始まり、0.8秒かけて教示に復帰する。把持側の新しい画像で3回続けて対象が未検出なら `target_not_detected` で停止する。

茶碗には `cup_pick_ee15cm_20261202` の右手用・左手用の重みを使う。学習半径は15 cm、開始条件は実測の掌が教示の把持目標から10 cm以内にあること。Perceptionは把持側の手首で茶碗を確認し、左右の元画像と関節実測をExecutorに返す。Wrist-DPは各画像を320×180に縮小し、8ステップのDDIMで10 Hz・20点の関節列を予測する。予測の先頭姿勢からの掌の移動と回転を現在の掌に合わせ、把持側の7関節をPinocchioで解く。教示10フレームごとに観測を取り直す。v0.1のエピソード6にはGemini映像がなく、茶碗の2区間はこの両手首モデルで実行する。

ドライランは同じ教示の生JPEGと関節実測から推論する。各DPの `predictions.npz` に観測時刻、予測、ロボット座標の掌軌道、各区間の最終指令を保存する。実行後は `docker compose run --rm --no-deps -v "$PWD/tests:/tests:ro" --entrypoint python wrist-dp /tests/grasp_path_replay.py /runs/<実行ID>` で、保存した予測を元画像から再計算し、次のスキルへ渡した最終指令を照合できる。

別のJetsonでは既存の参照資産をインポートした後、KATAのルートで次を実行する。インポーターは全MCAP、DP・マスク重み、生成するバンドルのSHA-256を照合する。

```bash
PYTHONPATH="$HOME/kaina-policy-platform" "$HOME/kaina-policy-platform/.venv/bin/python" scripts/import-sadocomplete "$HOME/kaina-policy-platform"
PYTHONPATH="$PWD:$HOME/kaina-policy-platform" "$HOME/kaina-policy-platform/.venv/bin/python" scripts/import-operator-clouds "$HOME/kaina-policy-platform/data/recordings/sadoCompletev0.1" assets/reference library/profiles/sadocomplete.json
```

## タスクとスキルの追加

`library/skills.json` はスキルごとのサービス、操作、実行中に利用できるスキル（`uses`）を定義する。タスクJSONの各ステップは `skill`、`profile`、必要に応じて腕や区間などの `args` を持つ。`service` の階層名を実際のDockerサービスへ解決する。従来の `anchor-replay-v1` と、腕を指定する `replay-anchored` も、個別のスキル呼び出しに展開する。実行に使ったプロファイルは実行ごとに保存する。

`runs/<実行ID>/state.json` の `results` に各ステップの戻り値が残る。最初の机・カップの4×4姿勢行列は `results[0].outputs.initial.anchors`、受け渡し位置の再観測は `results[9].outputs.handover`。各ステップの `request.json` で、次の呼出先が受け取った値を確認できる。例えばステップ10は、ステップ9でフレーム328を実際に送った時刻を受け取り、それより後のカップ姿勢を返す。ステップ11はその姿勢を左手の接近に使う。

Executor の全スキル呼び出し・戻り値の要約・エラーは `skill-calls.jsonl` に残る。`id` と `parent` で、把持補正から観測や区間再生までを追跡できる。観測と送信境界の記録は各ステップの `scene.json` と `boundary.json`。大きな軌道配列は `plan/trajectory.npz`、`approach.npz`、`correction.npz` に置き、Executor が参照を引き渡す。受け手が腕・ステップ・SHA-256を照合する。I/Oの全指令と実測値は `robot-io.jsonl`、送信件数と終了理由は `robot-io.json` に保存する。

## 再構築と検証

`kata/` に実行器、観測の再試行、送信ログ処理、手首カメラの起動処理を置く。`compat/` は現行版から移したアンカー計画・視覚補正・送信処理・推論サービス、`vendor/` は推論と手首カメラに必要な既存Pythonモジュール。Pinocchio・CUDA・Zenoh/CDRなどは検証済みのJetson用ベースイメージを使う。

既存Jetsonから初めて移行するときのコマンドは `./scripts/import-baseline /path/to/kaina-policy-platform`。教示とエンコーダのSHA-256、diffusion-policyのコミットを確認し、資産をKATAの `assets/` にコピーする。4つの既存Dockerイメージに固定IDからKATA専用タグを付ける。移行後の起動とビルドはKATAのソース、コピーした資産、Jetson内のDockerイメージで完結する。別のJetsonへの移設にはGit管理のソースに加え、`assets/` と対応するイメージ（およびWeb用の `python:3.12-slim`）が必要になる。

`make test` は軌道互換性、GPU推論、未検出・再検出、停止・再起動を確認する。合成の空の机を別コンテナのD435共有メモリから認識する試験と、隔離した模擬制御PCへ実際の `robot-io` がZenoh UDPで連続送信する試験を含む。最後にWebから停止と再生を行い、14回の直接呼び出し、旧版の関節軌道・時刻・手先姿勢のSHA-256、左右のGPU出力、7つの再生区間の全指令と受け渡し姿勢、328の送信と再観測の時刻順、実機送信0件を検証する。
