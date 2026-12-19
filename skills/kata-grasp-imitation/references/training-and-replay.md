# 茶碗モデルの再学習と把持スキルの録画検証

以下のパスはJetsonのKATAチェックアウト（`KainaJetson` の `~/KATA`）を基準にする。

## 手首Pitch補正後の茶碗DP（2026-12-14）

成果物は [bowl-wrist-pitch-20261214](../../../assets/training-results/bowl-wrist-pitch-20261214/) にある。[モデル一覧](../../../assets/training-results/bowl-wrist-pitch-20261214/models.json) に、重みのパスとSHA-256、条件別の推論設定、保留録画の評価を収めた。

| 条件名 | 把持側と教師位置 |
|---|---|
| `right-cup` | CupMoveとお点前の右手。指を閉じる時刻の実測掌 |
| `left-cup` | CupMoveとお点前の左手。受け渡し後に指を閉じる時刻の実測掌 |
| `tall-tea-bowl` | 普通の深い茶碗に接近した右手。実演終端の実測掌 |
| `flat-tea-bowl` | 平茶碗に接近した右手。実演終端の実測掌 |
| `left-bowl-approach` | 器種名を記録していない左手単独接近11本。手首画像と同期する終端の実測掌 |

`all-bowls` は上の5条件を同じU-Netで学習した統合重み。推論時に条件名を指定すると、対応する手首エンコーダ、条件のone-hot表現、学習実演から求めた茶碗中心と最終掌位置のオフセットを選ぶ。例えば学習用コンテナで `load_path("/work/all-bowls/goal.pt", bowl_task="flat-tea-bowl")` として読み込める。KATAの `GraspPolicies` を通す場合は、モデル一覧の `grasp_specs` が対象ごとの設定になる。全モデルが最新の掌座標で最終位置1点（XYZ、m）を返す。

実機の `sadocomplete` と `sadocupyakan-v2` は `live_bowl_policy_sha256` で統合DPを選ぶ。手首サービスの `/health` では左右把持が `preloaded_cups`、右手の深い茶碗・平茶碗への接近が `preloaded_pickups` に出る。v2の通し教示を使った左右の補正、単独接近の終端の向き、重みと学習元のハッシュは[実機配備ファイル](../../../library/references/bowl-policy-72111f9a4f60.json)にある。

再学習は新しい出力先で次の順に実行する。各収録のD435深度と手首画像を読み直し、現行のv4 URDFとSTL表示の関節符号で画像時刻・教師時刻の掌を計算する。左右で同じ物理実演を同じ分割に置き、開発実演の位置誤差で採用エポックを選ぶ。

```bash
out=$(mktemp -d assets/training-results/bowl-wrist-XXXXXXXX)
for side in right left; do
  ./scripts/train-cup-relative-position "$out/$side-cup" prepare-bowl "$side"
done
./scripts/train-cup-relative-position "$out/left-bowl-approach" prepare-bowl left-approach
for shape in tall-tea-bowl flat-tea-bowl; do
  ./scripts/train-cup-relative-position "$out/$shape" prepare-pickup "$shape"
done
./scripts/train-cup-relative-position "$out" train-bowls
./scripts/train-cup-relative-position "$out" check-bowls
```

各条件の `evaluation.json` に、専用DP・統合DP・従来DPの同一観測での比較、実演別の誤差、元JPEG・D435・関節実測を使った専用DPと統合DPの再生、IKの到達結果がある。`check-bowls` はオフラインで実行できる。

## 茶筅・普通の茶碗・平茶碗への単独接近

| 対象 | KATAスキル・タスクID | 2026-12-10の収録（`~/kaina-policy-platform/data/recordings/`） |
|---|---|---|
| 茶筅 | `approach-chasen-dp` | `20261210T111305Z-16c2555b_pick_up_tea_whisk` |
| 普通の茶碗 | `approach-tall-tea-bowl-dp` | `20261210T113752Z-a286c9ca_pick_up_tall_tea_bowl` |
| 平茶碗 | `approach-flat-tea-bowl-dp` | `20261210T113229Z-88fb6ea8_pick_up_flat_tea_bowl` |

各30実演とも右腕の接近教示で、教師は実演終端の関節実測から求めた右掌位置。終端から15 cm以内にある右手首マスク2枚を75〜125 ms間隔で組にし、接近前のD435深度で測った対象中心を最新の掌座標に変換する。学習・開発・テストは実演単位で20・5・5に割り付ける。深度で対象を特定できなかった実演と理由は各runの `dataset/manifest.json` に残す。

再学習はKATAのルートで、新しい出力先と対象名を指定する。下の例の `target` には `chasen`、`tall-tea-bowl`、`flat-tea-bowl` が使える。

```bash
target=chasen
out=$(mktemp -d "assets/training-results/pickup-${target}-XXXXXXXX")
./scripts/train-cup-relative-position "$out" prepare-pickup "$target"
./scripts/train-cup-relative-position "$out" train-goal
./scripts/train-cup-relative-position "$out" check-pickup
```

`training.json` で開発実演による採用エポックと保留実演の基準モデル比較、`runtime-replay.json` で元画像からの位置誤差とIK成立数を確認する。採用するrunは `./scripts/register-pickup-approach "$out"` で登録する。配備した重み・録画例のハッシュと学習元は `library/references/pickup-<対象>.json` で確認できる。

Foxglove「KATA 推論」のタスク一覧、または `sadocomplete` プロファイルのレシピから対象のIDで呼び出す。右掌の目標姿勢には、対象中心が最も近い学習実演の終端の向きを使う。指を開いた接近姿勢から使うと、指の指令を保ったまま接近し、送信したIK終点の30 mm以内で実測が0.3秒安定したところで完了する。

## 2026-12-10の比較元となる右手単一点モデル

当時の学習成果物は `assets/training-results/sadocomplete-right-final-xyz-20261209/`。モデル名は `cup_pick_right_final_xyz_v1`。記録した `goal.pt` のSHA-256は当時の配備重みと一致する。[現在の実機標準](../SKILL.md)

- `dataset/manifest.json` に固定深度中心、把持時の実測掌位置、エピソード別の分割、初期重み、手首マスク・エンコーダのハッシュがある。学習・開発・テストはそれぞれ315・130・169窓。手首の2時刻で同じ茶碗中心を最新の右掌座標へ変換し、把持時の掌までの並進XYZを教師にする。
- `config.json` と `training.json` を再学習の基準にする。64エポック、バッチ64、学習率0.0003、学習seed 140、U-Net幅32/64/96、拡散32段・推論DDIM 8段。開発群で採用したのはエポック32。実機では固定seed 156のノイズで推論する。
- 標準にした時点の `library/profiles/sadocomplete.json` のSHA-256は `6e3a76b519eda6e977edeb6e18a316a792c6756f87ec7a4bad03d6e41566bba5`。教示の右掌把持位置は `[0.296846269, -0.313137103, -0.374902224]`、対応する教示の茶碗中心は `[0.355630541, -0.267491125, -0.402553415]`（ともに `R_shoulder_pitch_v4.0` 基準、m）。D435の校正と茶碗検出の設定は `library/cup-grasp-d435.json` で照合する。
- この学習の入力を再構成する場合は、`scripts/train-cup-relative-position` の `prepare-tea-goal` にマニフェストの `parent_run` を渡し、新しい出力先で `train-goal` を使う。右手の1点出力、IK終点の30 mm境界、v2.2 所作01の連続3予測による指閉じ判定、親指MPF・CMの順序は `tests/test_grasp_geometry.py`、`tests/test_grasp_tracking.py`、`tests/test_taught_reference.py` で検証できる。

## 2026-12-10の比較元となる所作06の左手茶碗モデル

当時の実機重みは `assets/sadocomplete/left-cup-mask-final-xyz-20261210-goal.pt`。SHA-256は `64c0e3ef8c83609b4cbdd0c90718e04332fbe16be40e71a8446ea6ba4256fced`。受け渡し後の茶碗中心は教示 v0.1 エピソード6のフレーム780で `[0.271885, 0.043663, -0.406210]` m、教示把持時の左掌はフレーム950で `[0.256213, 0.188126, -0.350008]` m。これらの位置は録画の評価に使う。手首には左カメラの茶碗マスク、深度には `localize_depth_cup(..., handover=True)` を使う。

- 元のマスクデータは `assets/training-results/cup-wrist-mask-d435-xyz-20261209-kyb4Il`。まず `scripts/train-cup-relative-position "$base" prepare-left-goal "$masks"` と `train-goal` でCupMoveの左手モデルを学習する。通し教示を追加するには別の出力先で `prepare-left-tea-goal "$base"` と `train-goal` を使う。元JPEGは実機と同じ2枚単位でマスク・エンコードする。v0.2を留保した検証は `assets/training-results/sadocomplete-left-handover-live-masks-20261210/runtime-replay.json` にある。
- 配備版は `scripts/train-cup-relative-position "$final" refit-left-cup "$evaluation"`、続いて `train-goal`。通し教示2実演とCupMoveを合わせて学習583組、開発64組。学習・開発から外したCupMoveの6実演109組を `check-left-cup` で元JPEGから実機の推論器と左腕IKへ通した。IKは109組で成立し、実演の把持位置に対する誤差は中央値20.8 mm、95パーセンタイル55.3 mm。両方の通し教示を再生した159組ではIKが全組で成立し、誤差は3.1 mm・8.0 mmだった。
- 配備版の記録は `assets/training-results/sadocomplete-left-two-demonstrations-20261210/` にある。`runtime-replay.json` は独立した6実演、`tea-fit-runtime-replay.json` は学習した通し教示2実演の再生。v0.2で実測した把持点には、v0.1を茶碗中心の差だけ移した照合点から34.7 mmの差がある。通し教示159組でIK終点が照合点から30 mm以内に入ったのは69組。実機の指閉じには、送信したIK終点に対する掌の実測を使う。

## 所作03の左手やかん単一点モデル

実機重みは `assets/sadocomplete/kettle-yakancatch-20261210-goal.pt`。教示の胴体中心はロボット基準で `[0.553295, 0.237786, -0.342805]` m。左手が掴む位置は同じ教示で実測した左掌の `[0.433586, 0.284154, -0.256626]` m。モデルはこの中心から把持点へのオフセットを最新の掌座標に変換し、深度で移した教示把持点からの残差を学習する。出力は最終把持位置1点。深度観測は `library/kettle-grasp-d435.json` と一致する校正を使う。

成果物は `assets/training-results/sadocomplete-kettle-yakancatch-live-masks-20261210/`。学習643組は `sadoCompletev0.1` エピソード6の207組と `data/recordings/yakancatch` の15実演436組。YakanCatchでは接近初期の有効な深度1枚を両方の手首観測より前に固定し、接近実演の最後に実測した左掌位置を教師にする。元の実演単位の分割を使い、初期の深度で本体中心が特定できなかった9実演の理由はマニフェストの `yakancatch_takes` に残す。開発は旧 `SadoCupYakanv2` の空マスク209組とYakanCatchの2実演66組。テストは独立した `sadoCompletev0.2` エピソード0の43組とYakanCatchの4実演92組。

再現には `scripts/train-cup-relative-position "$out" prepare-kettle-yakancatch assets/training-results/sadocomplete-kettle-body-wrist-final-xyz-20261210`、続いて `scripts/train-cup-relative-position "$out" train-goal` を実行する。配備前は `check-kettle-candidate`、配備後は `check-kettle-goal` で、テスト全組の元JPEGから実機推論器と照合する。

## 所作09の茶巾と所作11の茶筅

深度の測定条件は `library/utensil-grasp-d435.json`、把持位置と手の向きは `library/profiles/sadocomplete.json` の `grasps.chakin` と `grasps.chasen` で確認する。どちらも通し教示 v0.1 のエピソード6と v0.2 のエピソード0がある。v0.2の茶巾は、いったん放した後の2回目の握りを教師にした。茶筅の教示には補助者が支える場面がある。

| 対象 | 最終モデルの学習 | 実機推論器とIKでの録画検証 |
|---|---|---|
| 茶巾 | 通し教示2実演と `chakincatch` の20実演、計517組 | 学習・開発に使わなかった専用録画5実演の73組すべてでIK成立。実測の把持点に対する予測誤差は中央値11.2 mm、95パーセンタイル29.2 mm。 |
| 茶筅 | 通し教示2実演、計440組 | 同じ2実演の440組すべてでIK成立。未知の配置に対する評価には別撮りの実演が必要。 |

再学習では道具ごとに評価用と配備用の出力先を分ける。茶筅は先に評価用の出力先で `train-chasen-mask` を実行する。右手首の教師領域は `training/chasen-mask-polygons.json` にある。続いて `scripts/train-cup-relative-position "$evaluation" prepare-chakin` または `prepare-chasen` と `train-goal` を実行すると、通し教示 v0.2 を留保した初回評価が得られる。配備版を作るときは `scripts/train-cup-relative-position "$deployment" refit-utensil "$evaluation"` と `train-goal` を実行する。`check-utensil` は配備済みのプロファイルで元の手首JPEGからマスク・最終位置・IK終点を照合し、出力先に `runtime-replay.json` を保存する。

## 録画用の左右の10点軌道モデルを再現する

1. `training/cup_path.py` が元のCup Pick教示の手首JPEGとMCAPの `/joint_states` を照合する。茶碗のマスクと固定UMIエンコーダで把持側の画像特徴を作る。現在のマスクで対象が見え、手首画像に関節実測を同期でき、掌の履歴と教師点が把持位置の15 cm以内にある窓を使う。
2. 各教師点は把持直前の教示ランドマークまでの実測から作る。そこを越える予測時刻は終端姿勢に揃え、最初の終端だけを有効な終端点として扱う。元の教示エピソード単位の分割を保つ。元の検証用エピソードを最終テストに残し、元の学習群からチェックポイント選択用の開発群を分ける。
3. `training/train_cup_path.py` では直前2姿勢の動きを減衰係数0.8で外挿し、その軌道に対する残差を条件付き1D U-Netで学習する。正規化統計は学習群から求め、残差は予測時点ごとに正規化する。損失は有効点に対するSmooth L1で、先頭点の重みは3倍、終端後の保持点は0.15倍。今回の茶碗は96エポック、バッチ64、学習率0.0008、拡散32段、推論DDIM 8段。開発群で先頭点の並進・回転誤差を重視して重みを選ぶ。

左右を再現する場合は新しい出力先を用意する。

```bash
cd "$HOME/KATA"
out=$(mktemp -d "$HOME/kaina-policy-platform/outputs/wrist_dp/cup-pick-path-XXXXXXXX")
./scripts/train-cup-path "$out" prepare
./scripts/train-cup-path "$out" train
./scripts/train-cup-path "$out" evaluate
```

`$out/{right,left}/training/training.json` に採用エポックとチェックポイントのSHA-256、同じ側の `evaluation/summary.json` に未使用エピソードでの評価が残る。先頭1点と有効な全点それぞれで並進（mm）・回転（度）のRMSE、中央値、95パーセンタイルを読む。再現例 `cup_pick_anchor_path_20261206_v2` の先頭点の並進RMSEは右1.96 mm、左2.00 mm。これは将来の教示姿勢に対する開ループ予測誤差である。

## 録画用の10点軌道モデルを参照再生につなぐ

- 共通契約は `vendor/policies/wrist_dp/anchor_grasp_io.py` の `anchor_grasp_io(side)`。手首、掌リンク、履歴順、座標系と出力 `[10, 6]` を学習時と実行時で合わせる。新しい道具には、その道具の把持側マスク・実測教示・対象別チェックポイントを用意する。茶碗用の再学習コマンドは左右の茶碗データを読む。
- `library/skills.json` の `teaching_refinement` で手・物体・把持区間を対応付け、`library/profiles/sadocomplete.json` の `grasps` と `grasp_control` で資産と閾値を確認する。新しいモデル名を追加するときはローダーの対応プロファイルと対象別マスクの経路も確かめる。既存のやかんは `yakancatch_left_path_1000ms_v1`、茶巾は `chakincatch_path_1000ms_v1`。
- 把持位置の抽出は `kata/recorded_grasps.py`、接近と収束の幾何判定は `kata/grasp_geometry.py`、観測は `kata/grasp_observation.py`、指令への変換と引き渡しは `kata/trajectory/grasp_path.py` を参照する。その試行の保存プロファイルで、開始半径は `grasps.<対象>.entry_radius_m`、省略時は `grasp_control.entry_radius_m` を読む。予測並進の閾値と実測の安定条件も `grasp_control` にある。録画では先頭予測の並進量と教示把持位置に対する実測を使う。新しい画像で3回連続して対象が未検出なら `target_not_detected`、観測を使い切れば `grasp_not_converged` で停止する。

## 録画で検証する

`sadocomplete` の `recorded` 実行を使う。`tests/grasp_path_replay.py` は、各把持の代表観測で元画像からモデルの出力を再現する。茶筅は最終位置1点、従来の軌道モデルは10点を照合する。保存済みの通し教示（v0.1、エピソード6）で再検証するには、その実行のディレクトリを指定する。

```bash
cd "$HOME/KATA"
run=/runs/evaluations/grasp-convergence/9afc911f-991f-4cb4-901d-6d16946591a9
docker compose run --rm --no-deps -v "$PWD/tests:/tests:ro" \
  --entrypoint python wrist-dp /tests/grasp_path_replay.py "$run"
```

各把持の `step-*/predictions.npz` に予測と掌の実測履歴、`convergence.json` に終了理由と安定時間がある。例の保存済み実行は茶筅を追加する前のもので、左右の茶碗・やかん・茶巾が収束してホームに復帰している。
