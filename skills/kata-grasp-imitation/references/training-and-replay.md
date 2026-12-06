# 茶碗モデルの再学習と把持スキルの録画検証

以下のコマンドはJetsonのKATAチェックアウト（`KainaJetson` の `~/KATA`）で実行する。学習データと学習成果物は同じホストの `~/kaina-policy-platform` にある。

## 左右の茶碗モデルを再現する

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

## 対象別のモデルを参照再生につなぐ

- 共通契約は `vendor/policies/wrist_dp/anchor_grasp_io.py` の `anchor_grasp_io(side)`。手首、掌リンク、履歴順、座標系と出力 `[10, 6]` を学習時と実行時で合わせる。新しい道具には、その道具の把持側マスク・実測教示・対象別チェックポイントを用意する。茶碗用の再学習コマンドは左右の茶碗データを読む。
- `library/skills.json` の `teaching_refinement` で手・物体・把持区間を対応付け、`library/profiles/sadocomplete.json` の `grasps` と `grasp_control` で資産と閾値を確認する。新しいモデル名を追加するときはローダーの対応プロファイルと対象別マスクの経路も確かめる。既存のやかんは `yakancatch_left_path_1000ms_v1`、茶巾は `chakincatch_path_1000ms_v1`。
- 把持位置の抽出は `kata/recorded_grasps.py`、接近と収束の幾何判定は `kata/grasp_geometry.py`、観測は `kata/grasp_observation.py`、指令への変換と引き渡しは `kata/trajectory/grasp_path.py` を参照する。原論文のビジュアルサーボは予測並進5 mm未満と予測回転0.5°未満を用いる。KATAの終了基準はこのスキル本文の予測並進と実測掌の安定条件に従う。[原論文のVisual Servoing節](https://arxiv.org/html/2604.22235v1#S4.SS1.SSS1)

## 録画で検証する

`sadocomplete` の `recorded` 実行を使う。`tests/grasp_path_replay.py` は、全区間の実測掌と終了判定を再計算し、各把持の代表観測で元画像から10点予測を再現する。あわせて収束した観測で新しい移動指令が出ず、次のスキルが最後の送信済み指令を受け取ることを照合する。保存済みの通し教示（v0.1、エピソード6）で再検証するコマンドは次のとおり。新しい実行には `/runs/<実行ID>` を指定する。

```bash
cd "$HOME/KATA"
run=/runs/evaluations/grasp-convergence/9afc911f-991f-4cb4-901d-6d16946591a9
docker compose run --rm --no-deps -v "$PWD/tests:/tests:ro" \
  --entrypoint python wrist-dp /tests/grasp_path_replay.py "$run"
```

各把持の `step-*/predictions.npz` に予測10点と掌の実測履歴、`convergence.json` に終了理由と安定時間がある。上の実行の `result.json` では左右の茶碗・やかん・茶巾すべてが収束してホームに復帰した。記録された開始・終了時刻はこの教示の検証例として扱う。
