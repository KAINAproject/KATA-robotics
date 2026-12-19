# KATA の手首RGBで VGM-VS を学習・評価する

[VGM-VS 論文](https://arxiv.org/abs/2609.28312) を基にした録画専用の実装。公式の [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) の 1B-512 を使い、固定した学習側の教示画像と現在の手首RGB画像から、現在掌基準の目標姿勢を出力する。実機へのコマンドは送信しない。

## 再実行

KATA のルートで実行する。別のデータ、分割、コード、重みでは新しい出力先を使う。既存の事前学習重みへの読み取り権限と、KATA の学習環境（kata-wrist-dp:v3、隣接する kaina-policy-platform の録画、既存の可視化アセット）が必要。

```bash
out=$(mktemp -d "$PWD/runs/vgm-vs-XXXXXXXX")
git clone https://github.com/facebookresearch/vggt-omega.git "$out/omega"
git -C "$out/omega" checkout --detach 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
mkdir "$out/weights"
cp --reflink=auto runs/vgm-vs-20261216/weights/vggt_omega_1b_512.pt "$out/weights/"
for phase in prepare features train evaluate media; do
  ./scripts/train-vgm-vs "$out" "$phase" || break
done
./scripts/train-vgm-vs "$out" predict --check
python3 training/vgm_vs/report.py "$out"
node training/vgm_vs/check_viewer.cjs "$out"
```

手元の1枚から推論する例。入力画像は出力先から読み込む。表示用JPEGは再圧縮されている。保存した評価値との照合には、学習時と同じRGB配列とバッチ構成を使う `predict --check` を用いる。

```bash
./scripts/train-vgm-vs runs/vgm-vs-20261216 predict --ref chasen-1006 --image site/chasen-1100/0.jpg
```

## 条件

- 各データセットの録画単位の分割を保持。手首映像のない旧ヤカン開発録画だけを除外する。録画間で同一セッション・同一エピソードが異なる分割に入る場合は停止する。録画の右手と左手は別の把持区間として数える。
- 学習側で通しと個別接近の参照画像を分ける。各系列で最初の学習実演の最終観測を固定し、正解は各実演でラベル付けされた把持時または接近終了時の実測姿勢。テスト録画の最終画像は参照に使わない。時刻と元ファイルのハッシュは dataset/manifest.json にある。
- 論文の専用螺旋収録の代わりに既存の実演だけを使用。魚眼画像の全体を512×288、次に256×144に縮小。深度と関節値はネットワークに入力しない。凍結したVGGT-Ωのカメラ・レジスタトークンを保存し、カメラヘッドの出力部を60 epoch、そのあとヘッド全体を12 epoch学習する。両段階でカメラから掌への変換を同時に学習。訓練のみ同じ実演内の任意のペアと同一画像ペアを追加する。学習は AdamW、バッチ64、seed 156。開発群の平均位置誤差 mm ＋ 2 × 平均角度誤差 ° が最小の重みを選ぶ。
- 出力部だけの候補では固定部分を公式の重みから復元する。models/*.json に学習曲線・選択エポック・識別情報、models/*.pt に適応済みパラメータがある。姿勢はメートル、CSVの四元数はxyzw。評価時は小行列積を倍精度で計算する。
- 実測の掌姿勢に相対予測を右から掛けて毎フレーム基準を更新する。within30 は実測掌から正解までが30 mm以内の観測。remaining_mm は補正量ゼロのときの誤差。実機DPとは入力条件が異なり、今回の結果から優劣は判定できない。閉ループ収束・指の接触・把持成功も判定できない。
- open_loop/open_loop.html は自己完結型の全区間ビューア。水色が現在の実測掌、緑が教示終点、橙が予測終点。予測全身姿勢は合成しない。点群はD435のRGB・深度・手首時刻の各差が50 ms以内のときだけ表示する。机は同一収録セッションから配置を確認できた場合だけ表示する。表示用カメラはD435で、モデルの手首カメラ取り付け推定値の可視化ではない。

## 比較版の再現と入出力の確認

上記で元の評価を作った後、同じ出力先を使う。比較版は refit 以下に保存される。

```bash
for phase in spatial diagnose refit prior dual compare audit_io audit_reference; do
  ./scripts/train-vgm-vs "$out" "$phase" || break
done
./scripts/train-vgm-vs "$out" refit_predict --check
python3 training/vgm_vs/refit_report.py "$out"
node training/vgm_vs/check_viewer.cjs "$out/refit"
```

元の画像からの推論例。入力ファイルは出力先のディレクトリ内に置く。

```bash
./scripts/train-vgm-vs "$out" refit_predict --ref chasen-1006 --image site/chasen-1100/0.jpg
./scripts/train-vgm-vs "$out" refit_predict --ref chasen-1006 --image site/chasen-1100/0.jpg --palm palm.json
```

- 所作・左右・通しと単独接近に応じて、学習録画の固定参照を13通りから選ぶ。例の chasen-1006 は通し茶筅の学習録画。現在の生の手首RGBと参照画像を512×288に縮小し、ペア特徴は256×144、追加の現在画像の空間特徴は400×224から抽出する。魚眼の歪み補正、物体マスク、深度、カメラ内部パラメータ、過去フレームは使わない。
- 教師は各録画に固有の目標姿勢を、観測時点の実測掌から見た相対姿勢に変換したもの。行列は `inv(T_root_palm(t)) @ T_root_palm(goal)`。正解の終点は各録画の把持ラベルまたは接近終了時で、非接触の待機点を指定していない。次の一動作や指の開閉信号も含まない。
- 推論スクリプトの各出力は4×4の同次変換で、並進は m。ビューアの入出力欄は同じ値を並進 mm と回転ベクトル ° に換算する。CSVの予測位置はこれを現在の実測掌に右から掛けたロボット基準の終点。ビューアの XYZ グラフと位置誤差ベクトルもロボット基準。palm.json は R_shoulder_pitch_v4.0 基準の時刻同期済み掌姿勢を m 単位の4×4配列で与える。省略すると RGB のみの予測を返す。
- 比較版は凍結した VGGT-Ω の特徴に参照ごとのカーネルリッジ回帰を学習する独自の実装。RGB 版は画像ペア・現在画像の局所特徴と色を使い、fusion は実測掌を併用する。参照特徴と完全一致したときの相対予測は恒等変換。別バッチでの再抽出では丸め差が生じる。学習の再現には dataset、features、refit/spatial、weights、omega、refit/models が必要。
- 修正①（adapted）は予測の大きな外れを学習した把持位置・回転分布で抑える。修正②（dual）は複数実演がある8系列のみ、ロボット基準で現位置からの移動量と参照位置からの終点差を別々に学習し、実演ごとの分散に応じて組み合わせる。通しの5系列は各1実演のため修正①を利用。選択パラメータ、開発群の成績、重みのハッシュは refit/models 内の selection.json、prior.json、dual.json にある。
- refit/input-output.json は学習・開発・評価誤差、評価区間内で画像だけを並べ替えた対照、各区間の冒頭・末尾の入力時刻と相対姿勢を記録。refit/future-reference-diagnostic.json は元モデルに評価録画の最終画像を与えた、未来情報を含む診断専用の結果。モデル選択・通常評価・配信ビューアの予測にこの画像を渡さない。refit/rgb-replay.json は各参照の評価録画から最大16枚を再推論した差分。
- 評価は従来の42区間を繰り返し使用した開発中の比較。モデルと設定値の学習・選択には train と dev を使う。各観測を1件ずつ集計するため、長い区間の影響が大きい。実機での精度、収束、物体との接触有無や把持成功を保証しない。比較ビューアは refit/open_loop/open_loop.html または refit/site のみを配信して使用する。
