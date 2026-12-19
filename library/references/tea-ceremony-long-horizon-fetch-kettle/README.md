# やかんを掴む・注ぐ・戻すための左腕軌道

2026年12月10日22時38分（日本時間）に収録した、通しのお点前（`sadocomplete`）の所作03〜05用の参照軌道。所作03で左手でやかんを掴み、04で茶碗に注ぎ、05で台に戻して離す。[実測軌道を開く](trajectory.npz)

この収録を使った実行では、通し教示のフレーム330〜780（33.0〜78.0秒）に、左肩から手首までの7軸を合わせた。収録とフレームの対応は、その実行で保存したプロファイルの `grasps.kettle.arm_reference` にある。

`trajectory.npz` はエピソード0の `/joint_states` を50 Hzに補間した1,242フレームを収める。`names` は軸名、`commands` は38軸の関節実測角（ラジアン）、`time_s` は収録開始からの秒数。収録IDと、元MCAP・抽出後の軌道のSHA-256はマニフェストに記録している。[出典とSHA-256](manifest.json)

元MCAPのローカル保存先はKATA直下の `assets/recordings/20261210T133857Z-2d4ca058_tea_ceremony_long_horizon_fetch_kettle/segment_000000/segment_000000.mcap`。
