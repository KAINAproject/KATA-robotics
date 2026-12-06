# KATA — 型

Knowledge-guided Assembly for Task Acquisition。Jetsonで技能を組み合わせて実行するロボット制御プロジェクト。最初のタスクは、現行のカップとやかんの教示軌道を使う `SadoCupYakan v2 AnchorReplay`。通し教示を使う `sadocomplete` も、Foxgloveまたはスマホから開始・停止・初期姿勢への移動を操作できる。 [学習済み重み（Hugging Face）](https://huggingface.co/Hidemitsu-Nishioka/KATA-robotics-weights)

## 起動

Jetsonの `~/KATA` にモデル・参照データ・Dockerイメージを配置してある。

```bash
cd ~/KATA
make dry-run
```

起動時に表示されたURLを、Jetsonと同じTailscaleネットワークに参加しているスマホで開く。既定のポートは18991。Tailscaleが使えない場合はループバックにバインドする。LANのアドレスなどを使う場合は `KATA_WEB_IP` と `KATA_WEB_PORT` で公開先を指定できる。

| コマンド | 動作 |
|---|---|
| `make dry-run` | Qwenを含む10サービスを起動。「ドライランを開始」で教示に対応する計画を読み込み、50 Hz の模擬関節フィードバックで再生する。 |
| `make live` | 同じWeb操作を実機モードに切り替え、4台のカメラと制御PC向けネットワークを追加する。実機モードで待機し、Web・FoxgloveまたはMakeからの開始・初期姿勢移動を受け付ける。 |
| `make status` / `make down` | KATAのコンテナの状態を表示する / KATAを終了する。 |
| `make test` | 一時的な別のComposeプロジェクトで回帰試験・GPU試験を実行する。模擬制御PCと合成RGB-D試験は実機から隔離して動く。 |

### 実機で通しのお点前を動かす

JetsonにSSH接続し、KATAを実機モードで起動する。

```bash
ssh KainaJetson
cd ~/KATA
make live
```

起動が完了したら、`make live-start` で「通しのお点前」（`sadocomplete`）を開始する。タスクは初期姿勢への移動、参照動作とAI微調整、ホーム復帰の順に進む。コマンドはExecutorが開始を受け付けた時点で実行IDを返す。

| コマンド | 操作 |
|---|---|
| `make live-home` | 初期姿勢への移動だけを実行する。 |
| `make live-start` | 通しのお点前を開始する。別の登録済みタスクは、例えば `make live-start TASK=sadocupyakan-v2` で選ぶ。 |
| `make live-status` | Executorの現在のモードと、実行中または直近のタスクの状態・実行IDを表示する。 |
| `make live-stop` | 実行中の再生または初期姿勢移動を停止する。Web・Foxgloveから始めた動作にも使える。 |

`make live-home` も `TASK` で対象を選べる。停止後は `make live-status` で状態を確認できる。録画モードに戻すときは `make dry-run` を実行する。

実機で使うときは、4台のカメラをKATAが取得でき、制御PCの指令入力を使う送信元がKATAだけであることを確認する。推論・初期位置移動は同時に1件、教示録画は独立して1件受け付ける。旧環境のプロセスと排他制御を共有しない。

## MuJoCoで把持モデルを試す

JetsonのKATAで、通し教示 `sadoCompletev0.1` エピソード6の把持区間を再現できます。実行には、KATAのビルド済み `kata-wrist-dp:v3`、教示・参照資産、学習済み重みを使います。専用のDockerコンテナは `network_mode: none` で動作します。

```bash
cd ~/KATA
make mujoco                              # 左手のやかん、教示の配置、RGB物体認識
make mujoco TARGET=kettle DX=0.03        # やかんを前方に3 cm移動
make mujoco TARGET=right-cup MASK=sim    # 茶碗の可視画素を把持DPに入力
make mujoco-view                         # Tailscaleの動画プレーヤーを起動
```

`TARGET` は `kettle`、`chakin`、`right-cup`、`left-cup` に対応します。`DX` と `DY` は対象物の初期位置に加えるメートル単位の変位で、ロボット前方と左方が正です。教示の把持位置は元の座標を使います。

基準の机と教示で位置を観測した茶道具のGLBを配置し、MuJoCoが接触と物体姿勢を更新します。仮想手首カメラの画像と関節フィードバックから公開済みのDPが10点を予測し、実機スキルと共通のPinocchio IKで先頭1点を指令します。補正の開始・収束には同じ10 cm・5 mmの条件を使います。`MASK=rgb` は学習済みの画像認識を通し、3回続けて未検出になると停止します。`MASK=sim` はMuJoCoで実際に見えている対象の画素を入力し、認識の影響を切り分けます。

`runs/mujoco/<実行>/` に動画、終了理由・接触の記録、推論時のマスク・掌姿勢・10点予測を保存します。動画では水色が仮想ロボットの掌、橙が予測、黄色が先頭点です。既定の試行上限は補正60周期（6秒）で、`STEPS` で変更できます。道具の質量と接触形状は近似し、茶巾は剛体として扱います。

動画プレーヤーの **教示と仮想の手首カメラを比較** から、把持補正開始時の対照画像（`camera-comparison.jpg`）を開けます。左列は教示、右列は同じ関節実測と教示の道具位置を使ったMuJoCoです。上段が1280×720の魚眼映像、下段が実機と共通の処理で補正した392×224のモデル入力です。

手首の内部パラメータと魚眼歪み係数は、左右のシリアル別に校正した `assets/reference/visual_servo_dp/camera.json` を読みます。元のチェッカーボード校正はJetsonの `~/kaina-policy-platform/data/wrist_dp/calibrated.json` にあります。校正とMCAPは撮影時に180°回転済みの画素を使います。仮想側もこの向きで魚眼を生成し、学習時と同じデコーダに渡します。

掌からカメラへの取付位置・姿勢は、教示画像の指関節・指先とURDFの対応から推定しました。推定に使わなかった左右各3フレームでの手指の投影誤差は、中央値で左5.8 px（13点）、右9.6 px（14点）です。机上の道具には正面D435の追跡位置とGLBを使います。右手の茶碗では教示と仮想の画面内の位置にずれが残ります。

## Foxglove で推論と録画を操作する

Jetson の Foxglove WebSocket は `ws://100.123.82.89:18992`。Foxglove に KATA Operator 拡張をインストールし、`foxglove/operator-layout.json` をインポートすると推論と録画をタブで切り替えられる。接続先ポートは `KATA_FOXGLOVE_PORT` で変更できる。[拡張と操作方法](foxglove/README.md)

Foxgloveの **パネルを追加 → Image** で、表示するカメラをトピックから選ぶ。複数の視点を並べるには Image パネルを追加する。

| カメラ | 画像トピック |
| --- | --- |
| 正面 D435 | `/camera/center/rgb` |
| Gemini 336 | `/kaina/camera/gemini336/color` |
| 左手首 | `/camera/wrist/left/rgb` |
| 右手首 | `/camera/wrist/right/rgb` |

実機では各カメラの共有メモリから最新のJPEGを最大10 Hzで配信する。ドライランでは参照フレームに合わせて元の撮影時刻付きJPEGを配信する。通しのお点前には正面と両手首、SadoCupYakan v2には正面とGeminiの画像が収録されている。録画画像は `scripts/import-operator-clouds` で点群と一緒に生成する。

## モジュールと通信

最上位のタスク理解をローカルQwen4が担当する。Executor は受け取った計画に従って各スキルを呼び、結果を次のスキルへ渡す。KATA の枠内で、名前が付いた各サービスはそれぞれ独立した Docker コンテナ。`trajectory` の枠は2種類の軌道スキルの所属を示す。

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
        subgraph understanding["タスク理解 / 最上位"]
            interpreter["task-understanding<br/>教示イベント・タスク計画"]
            qwen["qwen-model<br/>Ollama / Qwen4"]
            saved[("保存した実行計画<br/>永続ファイル runs/plans")]
        end
        executor["executor<br/>計画の実行・スキル呼び出し"]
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
    executor -->|開始要求・選択した教示またはレシピ| interpreter
    interpreter -->|照合・生成結果の保存| saved
    saved -.->|一致した計画と生成元の実行ID| interpreter
    interpreter -->|一致する保存計画がないとき、教示の観察根拠・使用可能なスキル| qwen
    qwen -.->|動作・順番・把持補正の選択| interpreter
    interpreter -.->|教示区間とスキルを含む計画| executor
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

実線は呼び出しと外部接続、点線は呼び出し元へ戻る結果。各スキル用 Docker ネットワークに Executor が参加し、Web・Perception・Reference IK・Wrist-DP・Robot I/O の接続先を分けている。

| サービス | 役割 |
|---|---|
| `web` | スマホの操作を Executor に送り、実行状態を表示する。 |
| `task-understanding` | 教示に対応する保存計画をExecutorへ返す。初回は教示イベントと候補スキルをQwenに渡し、スキルの実行順と受け渡しフレームを保存する。 |
| `qwen-model` | JetsonのGPUで `qwen4:35b-a3b-q4_K_M` を思考オンで実行する。Ollamaはタスク理解用の内部ネットワークで待ち受ける。 |
| `executor` | Qwenの計画に沿ってスキルを呼び、結果を次の入力に渡す。実行中のスキルが観測や区間再生を必要とすると、定義の `uses` から呼出先を決定し、その結果を待機中のスキルに返す。Python 標準ライブラリで動く。 |
| `foxglove` | 推論と教示録画の操作を Executor に渡し、実際のスキル呼び出しと関節指令の EE 軌跡を拡張へ配信する。 |
| `perception` | D435 から机・カップの姿勢を推定する。左右手首・Gemini のカップと手をマスク化し、Executor から受け取った関節実測と時刻を合わせる。通しのお点前では、茶碗を把持側の手首で確認して左右の手首RGBを返す。やかんと茶巾にはそれぞれの専用セグメンターを使う。 |
| `trajectory/reference-ik` | Executor から受け取ったアンカーで参照軌道を変換し、Pinocchio で38関節の軌道を生成する。ホーム・接近・搬送・やかんの各区間を Executor に返す。 |
| `trajectory/wrist-dp` | 接近終了時の姿勢と同期観測から、左右それぞれの把持位置を GPU で補正する。実機では5 Hzで補正と局所IKを解き、Executor に次の区間を返す。通しのお点前の茶碗には左右のCup Pick DPを使う。やかん・茶巾のスキルは対象別の学習済みDPで10点の掌軌道を予測し、先頭点を局所IKで関節指令に変換する。 |
| `robot-io` | Executor が指定した区間をローカルの50 Hzで補間・送信し、最後に送った関節姿勢と時刻を返す。実機では Zenoh で `joint_states` を受信し、制御PCの既存入力 `kaina/policyhub/command` へ送信する。録画モードは同じ周期で模擬関節を更新する。 |

スキルの切替中や次の補正の計算中は Robot I/O が直前の指令を保持する。スマホで停止すると、Executor が実行IDを指定して `stop-motion` を呼ぶ。実行器が終了した場合は実行ごとのファイルロックで検知する。

### タスク理解から再生まで

Foxgloveまたはスマホから推論を開始すると、`task-understanding` が教示、タスク・スキル定義、プロファイル、モデルと計画処理の版を照合する。保存済みの計画が一致すれば、その動作・補正DP・参照区間をそのままExecutorに返す。初回はQwenが計画を作る。通し教示の理解には指の開閉、保持中の手首の傾き、カメラ画像、同時刻のD435で測った器の位置を使う。更新前に完走した実行も、入力とスキル列を照合して引き継ぐ。

Executorは `task-plan.json` を保存してから最初のスキルを呼ぶ。`/api/status` の `run.understanding.plan_result` に今回の取得方法（`generated` または `reused`）、計画を生成した実行ID（`source_run_id`）、今回の準備時間（`elapsed_ms`）が入る。`run.current_actions` と `run.next_actions` で今・次の動作を確認でき、Foxgloveのスキル履歴にも動作名が出る。計画の準備中にも停止できる。新規の計画を生成できない場合は `task_understanding_failed` を返す。同じリクエストIDの再送には既存の実行結果を返す。

`runs/plans/<タスクID>/<キー>.json` にQwenの最終回答、生成元の実行ID、動作とスキルを対応づけた計画を保存し、コンテナの再起動後も再利用する。各実行の `runs/<実行ID>/qwen-decision.json` と `task-plan.json` にも使用した結果とその出所が残る。`inference.duration_ns` は生成時のモデル推論時間。各動作に属するスキルは `steps[].action_ids` で引ける。50 Hz の指令生成はRobot I/Oが担当する。

## AnchorReplayの実行順

Qwenが `library/tasks/sadocupyakan-v2.json` の14ステップを意味のある動作にまとめ、Executorがレシピの依存順に各スキルを直接呼ぶ。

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

保存した計画には各動作の補正DPと教示区間が含まれる。最初に `plan-taught-reference` と `reference-home-v1` を呼び、続いて動作ごとの `replay-taught-section` と選ばれたDPを実行する。最後の退避まで再生してホームへ戻る。通し教示では、指の屈曲から特定した把持時刻に関節実測を補間し、順運動学で左右それぞれの掌の把持位置を求める。各接近動作の参照指令を順運動学に通し、その位置から10 cm以内に初めて入るフレームで補正スキルを呼ぶ。

| 対象 | 補正開始（教示時計） | 教示で掴んだ時刻 | 補正スキル |
|---|---:|---:|---|
| 右手の茶碗 | 6.1秒 | 11.0秒 | `grasp-right-cup-dp` |
| 左手のやかん | 41.9秒 | 52.0秒 | `grasp-kettle-dp` |
| 左手の茶碗 | 87.1秒 | 95.0秒 | `grasp-left-cup-dp` |
| 右手の茶巾 | 136.9秒 | 142.0秒 | `grasp-chakin-dp` |

補正を使わない動作も元の教示区間を再生する。Qwenは95秒で左手が茶碗を掴み、109〜116秒で茶碗を建水に傾けて戻し、127秒で中央に置くと判定した。湯捨ての参照区間は接近を含めて99〜116秒。水流の視認は記録されていない。

4つの補正スキルは、把持側の手首画像2枚と撮影時刻に同期した関節実測を使う。観測間隔は75〜125 ms。手首で見た対象のマスクと掌姿勢から、0.1〜1.0秒先の掌軌道を10点予測する。Pinocchioが先頭の1点を解き、Robot I/Oが50 Hzでそこへ補間する。次の新しい観測で10点を予測し直す。左右の茶碗には別々に学習した `cup_pick_anchor_path_20261206_v2` を使い、開始時の6フレームで直前の指令との差を吸収する。学習・評価は `scripts/train-cup-path OUTPUT_DIRECTORY prepare`、`train`、`evaluate` の順に実行する。

補正を終えるには、先頭1点の予測並進量が5 mm以下で、かつ関節実測から求めた掌が教示把持位置の半径5 mm以内に留まる必要がある。掌が落ち着いたかは推論間に得た関節実測も使って判定する。掌の位置同士の距離が最大5 mmの範囲に新しい実測3回以上かつ0.2秒以上留まり、その時点の先頭予測が5 mm以下なら終了する。掌が範囲を外れた場合や、実測の間隔が0.2秒を超えた場合は、安定時間を数え直す。回転量は実行結果に記録する。元論文のビジュアルサーボでは予測並進と回転を終了判定に使っている。[原論文のVisual Servoing節](https://arxiv.org/html/2604.22235v1#S4.SS1.SSS1)

補正中は反対の腕と指の参照時刻を教示の把持直前で止める。収束した観測では新しい移動指令を出さず、Robot I/Oが最後に送った38関節の指令をExecutorに返す。次の参照区間はそこから教示の把持フレームへつなぎ、0.8秒かけて教示に復帰する。把持側の新しい画像で3回続けて対象が未検出なら `target_not_detected`、録画の把持観測を使い切っても収束しなければ `grasp_not_converged` で停止する。

ドライランは元のMCAPの生JPEGと実測関節を使う。各DPの `predictions.npz` に撮影時刻、予測10点、先頭点の移動量、掌位置、目標までの距離、送出済み指令を保存する。`convergence.json` には終了理由、最後の観測時刻と参照復帰フレームが残る。実行後は `docker compose run --rm --no-deps -v "$PWD/tests:/tests:ro" --entrypoint python wrist-dp /tests/grasp_path_replay.py /runs/<実行ID>` で、元の手首画像から予測を再計算し、最初に収束条件が成立した観測と次のスキルに渡した指令を照合できる。

別のJetsonでは既存の参照資産をインポートした後、KATAのルートで次を実行する。インポーターは全MCAP、DP・マスク重み、生成するバンドルのSHA-256を照合する。

```bash
PYTHONPATH="$HOME/kaina-policy-platform" "$HOME/kaina-policy-platform/.venv/bin/python" scripts/import-sadocomplete "$HOME/kaina-policy-platform"
PYTHONPATH="$PWD:$HOME/kaina-policy-platform" "$HOME/kaina-policy-platform/.venv/bin/python" scripts/import-operator-clouds "$HOME/kaina-policy-platform/data/recordings/sadoCompletev0.1" assets/reference library/profiles/sadocomplete.json
```

通常起動用の教示入力は `assets/sadocomplete/task-evidence/` に配置する。新規インストールでは教示のインポート後に次を実行する。ローカルモデルは `assets/local-qwen/models/` に置く。

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/scripts:/scripts:ro" -v "$HOME/kaina-policy-platform/data/recordings:/recordings:ro" \
  -v "$PWD/assets/sadocomplete:/output" --entrypoint python kata-reference-ik:v1 \
  /scripts/export-event-evidence /recordings/sadoCompletev0.1 6 /output/task-evidence
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/source:ro" -v "$PWD/assets/sadocomplete/task-evidence:/evidence" -w /source \
  --entrypoint python kata-reference-ik:v1 scripts/build-operator-tool-tracks \
  --teaching-vessels sadocomplete --evidence /evidence
```

### 通し教示からイベントと参照区間を抽出する

中央・左右手首の映像、左右の指関節実測、実測から求めた手首姿勢を同じ教示時計で扱う。指を閉じた区間と開いた区間を先に固定し、保持候補ごとに物体、設置先、注水先、湯捨て先を判定する。予備閉じが複数ある場合は同じ候補に含める。

Jetson の KATA ディレクトリで、次の例は episode 6 の観測と幾何イベントを保存する。出力先には新しいディレクトリを指定する。

```bash
work="$PWD/runs/sado-events-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$work"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/scripts:/scripts:ro" -v "$HOME/kaina-policy-platform/data/recordings:/recordings:ro" \
  -v "$work:/output" --entrypoint python kata-reference-ik:v1 \
  /scripts/export-event-evidence /recordings/sadoCompletev0.1 6 /output/evidence
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/source:ro" -v "$work/evidence:/evidence" -w /source \
  --entrypoint python kata-reference-ik:v1 scripts/build-operator-tool-tracks \
  --teaching-vessels sadocomplete --evidence /evidence
python3 -m kata.hand_events "$work/evidence" "$work/geometry.json"
```

1秒刻みの左右各4関節（人差し指・中指のMP/PIP）の屈曲絶対値の平均を使う。3点中央値を取り、同方向の変化をまとめ、8度以上の開閉を候補にする。代表時刻はその振幅の半分に初めて達した標本。保持中は掌に対する鉛直方向を調べ、前後5秒以内に16度以上傾いて戻る箇所を抽出する。傾きごとに同じ手の把持結果を引き継ぎ、把持・傾き・復元時の映像と `vessel-positions.json` のD435実測位置から、傾けた器と受け器の関係を判定する。受け器を特定できなければ判定を保留できる。水流の視認は別項目の `liquid_visible` に残す。

ローカルOllamaに `qwen4:35b-a3b-q4_K_M` をロードし、次の順で実行する。Ollamaの既定のポートは11434。別のポートを使う場合は推論コマンドに `--endpoint` を渡す。各呼び出しの最終回答と入力条件は出力ディレクトリに残り、同じ条件での再実行は完了済みの回答を再利用する。

```bash
scripts/infer-teaching-events "$work/evidence" "$work/holds"
scripts/infer-teaching-events "$work/evidence" "$work/tilts" --mode tilts --hold-events "$work/holds/qwen.raw.json"
python3 -m kata.teaching_events "$work/holds/qwen.raw.json" "$work/evidence" assets/sadocomplete \
  "$work/qwen.events.json" --author Qwen4 --profile sadocomplete --tilt-review "$work/tilts/qwen.raw.json"
python3 -m kata.teaching_events library/annotations/sadocomplete.json "$work/evidence" assets/sadocomplete \
  "$work/astra.events.json" --author ASTRA --profile sadocomplete
```

`actions` に動作・手・物体・行先・代表時刻と各動作の参照フレームを記録する。開閉には `finger_event_id` と `finger_change_s`、保持中の傾きには `geometry_tilt` が付く。`visual_event_s` は映像側の推定。`reference_sections` のフレーム区間は開始を含み終了を含まず、同時に使う左右の動作IDを並べる。動作前の移動は次の動作に含め、最後の退避も参照に残す。`other_events` と `unassigned_finger_changes` で準備動作や物体に対応しなかった開閉を確認できる。

`terminal_refinement` は任意の把持接近DP候補。動作・手・物体とプロファイルの接近区間が合った場合に、DPへ渡すフレームと教示へ復帰するフレームを記録する。設置・注水・湯捨てには教示の参照軌道を使う。この抽出コマンドはファイルを出力するオフライン処理。

## タスクとスキルの追加

`library/skills.json` はスキルごとのサービス、操作、実行中に利用できるスキル（`uses`）を定義する。通し教示のタスクJSONは `profile` と `teaching_events.evidence` を持ち、照合済み注釈があれば `verified` を指定できる。固定レシピの各ステップは `skill`、`profile`、必要に応じて腕や区間などの `args` を持つ。`service` の階層名を実際のDockerサービスへ解決する。従来の `anchor-replay-v1` と、腕を指定する `replay-anchored` も、個別のスキル呼び出しに展開する。実行に使ったプロファイルは実行ごとに保存する。

`runs/<実行ID>/state.json` の `results` に各ステップの戻り値が残る。最初の机・カップの4×4姿勢行列は `results[0].outputs.initial.anchors`、受け渡し位置の再観測は `results[9].outputs.handover`。各ステップの `request.json` で、次の呼出先が受け取った値を確認できる。例えばステップ10は、ステップ9でフレーム328を実際に送った時刻を受け取り、それより後のカップ姿勢を返す。ステップ11はその姿勢を左手の接近に使う。

Executor の全スキル呼び出し・戻り値の要約・エラーは `skill-calls.jsonl` に残る。`id` と `parent` で、把持補正から観測や区間再生までを追跡できる。観測と送信境界の記録は各ステップの `scene.json` と `boundary.json`。大きな軌道配列は `plan/trajectory.npz`、`approach.npz`、`correction.npz` に置き、Executor が参照を引き渡す。受け手が腕・ステップ・SHA-256を照合する。I/Oの全指令と実測値は `robot-io.jsonl`、送信件数と終了理由は `robot-io.json` に保存する。

## 学習済み重み

把持・物体認識・エンコーダーの重み12個と推論設定6個（計4.27 GB）を公開しています。[固定版 `77cf75a` のファイル一覧](https://huggingface.co/Hidemitsu-Nishioka/KATA-robotics-weights/tree/77cf75a3d3a14df356d948d7660aebb169653fcc)・[ファイルごとのSHA-256](library/model-weights.sha256)

初めて取得する場合は、KATAのルートで次を実行してください。

```bash
hf download Hidemitsu-Nishioka/KATA-robotics-weights --revision 77cf75a3d3a14df356d948d7660aebb169653fcc --local-dir ../kata-robotics-weights
```

取得した重みは、次の手順で検証し、推論用の `assets/` に配置します。Git LFSでモデルリポジトリをクローンした場合は、そこで `git lfs pull` を実行し、下の `weights_dir` にクローン先を指定してください。

```bash
weights_dir=../kata-robotics-weights
manifest="$PWD/library/model-weights.sha256"
(cd "$weights_dir" && sha256sum -c "$manifest") &&
  rsync -a "$weights_dir/assets/" ./assets/ &&
  sha256sum -c "$manifest"
```

タスク理解にはOllama `0.40.21` の `qwen4:35b-a3b-q4_K_M` を使います。配布元マニフェストのSHA-256は `2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd` です。モデル本体と画像プロジェクターの取得先・ハッシュ、Jetsonにインストールしたマニフェストはモデルリポジトリに収録しています。[Ollamaの配布元](https://registry.ollama.ai/v2/library/qwen4/manifests/35b-a3b-q4_K_M)

## 再構築と検証

`kata/` に実行器、観測の再試行、送信ログ処理、手首カメラの起動処理を置く。`compat/` は現行版から移したアンカー計画・視覚補正・送信処理・推論サービス、`vendor/` は推論と手首カメラに必要な既存Pythonモジュール。Pinocchio・CUDA・Zenoh/CDRなどは検証済みのJetson用ベースイメージを使う。

既存Jetsonから初めて移行するときのコマンドは `./scripts/import-baseline /path/to/kaina-policy-platform`。教示とエンコーダのSHA-256、diffusion-policyのコミットを確認し、資産をKATAの `assets/` にコピーする。4つの既存Dockerイメージに固定IDからKATA専用タグを付ける。移行後の起動とビルドはKATAのソース、コピーした資産、Jetson内のDockerイメージで完結する。別のJetsonへの移設にはGit管理のソースに加え、`assets/` と対応するイメージ（およびWeb用の `python:3.12-slim`）が必要になる。

`make test` は軌道互換性、GPU推論、未検出・再検出、停止・再起動を確認する。合成の空の机を別コンテナのD435共有メモリから認識する試験と、隔離した模擬制御PCへ実際の `robot-io` がZenoh UDPで連続送信する試験を含む。最後にWebから停止と再生を行い、14回の直接呼び出し、旧版の関節軌道・時刻・手先姿勢のSHA-256、左右のGPU出力、7つの再生区間の全指令と受け渡し姿勢、328の送信と再観測の時刻順、実機送信0件を検証する。
