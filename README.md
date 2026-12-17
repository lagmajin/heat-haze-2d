# 熱揺らぎ — 2D / 2.5D 光屈折エフェクト研究

温度分布による屈折率の変化を画像上で再現し、空気の熱揺らぎ（heat haze / mirage）を2D〜2.5Dの軽量なエフェクトとして研究するプロジェクトです。

## デモ

`index.html` をブラウザで開くと、背景画像、深度マップ、熱源マスクを読み込み、熱揺らぎの屈折をリアルタイムで調整できます。各画像は中央基準で16:9に切り抜きます。深度マップは白を手前、黒を奥として変位を減衰させます。熱源マスクは白が屈折領域、黒が影響なしです。マップの値はグレースケール輝度にアルファを掛けて読み、透明部分は黒として扱います。マップを指定しない場合は、深度なら画面位置、熱源なら中央道路の形を使います。屈折強度、揺らぎスケール、上昇速度、深度の影響、熱源マスクの輪郭勾配によるレンズ成分を調整できます。背景補間はlinear-light、sRGB値、ニアレストを切り替えられます。表示レイヤーは合成・深度・熱源マスクを選び、PNG書き出しで現在の表示を保存できます。「マスク外の計算を省略」をOFFにすると、同じ画質のまま計算負荷を比較できます。外部依存はありません。

背景、深度マップ、熱源マスクは同じ構図・アスペクト比の素材を使ってください。動作確認用に [道路のサンプル深度画像](assets/sample-road-depth.png)、[グレースケール熱源マスク](assets/sample-road-heat-mask.png)、[透明度付き熱源マスク](assets/sample-road-heat-mask-alpha.png) を用意しています。

現在の2.5D深度は実測深度マップではなく、画面上の縦位置を使った遠近の近似です。スライダーを0にすると深度による変位減衰を無効にできます。

ノイズのみ、輪郭勾配のみ、50:50合成の固定フレーム比較: [PNGを見る](assets/lens-comparison.png)

補間方式の比較: [linear-light・sRGB・ニアレスト](assets/sampling-comparison.png)。レイヤー確認用: [熱源マスク](assets/heat-layer-preview.png) / [深度マップ](assets/depth-layer-preview.png)。

デモの「固定条件でCPU比較」ボタンで、固定時刻のフレームを5回暖機した後に30回測り、マスク外スキップON/OFFの中央値・p95と画像差をJSONへ書き出せます。ブラウザー/CPU上のCanvas計測で、GPU計測ではありません。今回の記録は [ベンチマークJSON](assets/canvas-skip-benchmark.json) です。手続き背景にサンプル深度・熱源マスクを使った固定時刻1.2秒のレンダーは [PNG](assets/heat-haze-fixed-frame.png)。

低解像度ノイズ場の空間・60fps時間誤差も比較しました。計測条件・結果JSON・再生成スクリプトは[本番レンダリング計画](docs/production-rendering.md)と[`experiments/noise_temporal_study.py`](experiments/noise_temporal_study.py)、[比較図](assets/half-res-noise-render-comparison.png)、[時間誤差グラフ](assets/half-res-noise-temporal-study.png)を参照してください。

ノイズfield解像度（1/2・1/3・1/4）、ノイズ尺度、変位強度を組み合わせた固定時刻比較も追加しました。[誤差ヒートマップ](assets/noise-resolution-quality-sweep.png)、[レンダー比較](assets/noise-resolution-render-comparison.png)、[全条件JSON](assets/noise-resolution-quality-sweep.json)。

最終出力解像度960×540・1280×720・1920×1080で、内部field全解像度/1⁄2/1⁄4を比較しました。画素固定と画面比率固定の条件、誤差、計算点数は[本番レンダリング計画](docs/production-rendering.md)と[再生成スクリプト](experiments/output_resolution_study.py)を参照。[比較画像](assets/output-resolution-render-comparison.png)、[グラフ](assets/output-resolution-study.png)、[全条件JSON](assets/output-resolution-study.json)。

熱源マスクの空間タイル判定を4〜64pxで集計しました。[カバー図](assets/mask-tile-coverage.png)、[比較グラフ](assets/mask-tile-study.png)、[数値JSON](assets/mask-tile-study.json)、[再生成コード](experiments/mask_tile_study.py)。GPU実行時間ではなく、静的マスクに対する理想的なカバレッジ計数です。

HLSLのactive tile compaction prepassを追加し、DXIL/SPIR-Vへコンパイルしました。[shader](shaders/heat_haze_tile_cull.hlsl)、[ビルド検証記録](assets/tile-cull-shader-validation.json)。GPUでの実行・速度計測は未実施です。

同じマスクを複数フレーム使う場合のtile list再利用について、画素チェックと熱源内の効果評価を分けた[下限コストモデル](assets/tile-cull-amortization-study.json)と[再生成スクリプト](experiments/tile_cull_amortization_study.py)を追加しました。

出力処理ROIと背景texture cropのsample範囲を分け、タイル限定レンダーの全画面出力との差が0になる条件を確認しました。[比較画像](assets/output-roi-safety-study.png)、[条件・誤差JSON](assets/output-roi-safety-study.json)、[再生成スクリプト](experiments/output_roi_safety_study.py)。

ノイズ尺度12/28/50pxと強度8/18/32pxで、固定フレームの最大変位成分とsource crop余白を比較しました。[余白グラフ](assets/source-crop-scale-sweep.png)、[全条件JSON](assets/source-crop-scale-sweep.json)、[再生成スクリプト](experiments/source_crop_scale_sweep.py)。

さらに0〜2秒を60fpsで走査し、時間方向に必要なsource crop余白とピーク時画像差を確認しました。[時間余白グラフ](assets/source-crop-temporal-sweep.png)、[全条件JSON](assets/source-crop-temporal-sweep.json)、[再生成スクリプト](experiments/source_crop_temporal_sweep.py)。

道路・単一円・分離島・密集島・細波・分散点の6種マスクで、heatまたはgradient supportに対するタイル処理率と外接矩形ROIを比較しました。[被覆画像](assets/mask-morphology-tile-coverage.png)、[計算量グラフ](assets/mask-morphology-tile-cost.png)、[全数値JSON](assets/mask-morphology-tile-study.json)、[再生成スクリプト](experiments/mask_morphology_tile_study.py)。

同じ6種マスクを背景画像へ適用し、全画面レンダーと16px active-tile ROIレンダーを強度8px/18pxで比較しました。[画像比較](assets/mask-morphology-roi-render-study.png)、[差分JSON](assets/mask-morphology-roi-render-study.json)、[再生成コード](experiments/mask_morphology_roi_render_study.py)。

GPU側のcopy+cull+tile composite一式をHLSLで作成しDXIL/SPIR-Vコンパイルを確認しました。copyとtile処理の[shader群](shaders/heat_haze_copy.hlsl)、[名目resource payloadモデル](assets/tiled-gpu-access-model.png)、[コンパイル記録](assets/tiled-hlsl-pipeline-validation.json)を参照。GPU実時間ではなく形式サイズに基づくアクセス数モデルです。

cull側はgradient値を生成せず`right != left || down != up`で同じsupportを判定するよう最適化しました。DXIL静的IRでfsub/fmul各2件を除去、867端数寸法条件と6 maskでsupport一致です。[比較値](assets/shared-gradient-tile-study.json)。

1px halo付きshared-memory tileからgradientを計算するHLSL案を追加しました。端数寸法867条件と6種maskでCPU gradient一致、DXIL/SPIR-V 12変種をcompile検証しました。[payload/共有memory比較図](assets/shared-gradient-tile-model.png)、[JSON](assets/shared-gradient-tile-study.json)、[再生成・compile script](experiments/shared_gradient_tile_study.py)。GPU時間ではありません。

DXIL最適化後のdirect-gradient callsiteを数え、cull/compositeのtexture Loadが2→5/3→6になることを確認しました。[DXIL JSON](assets/dxil-gradient-opcode-study.json)、[再生成スクリプト](experiments/dxil_gradient_opcode_study.py)。静的命令列でありGPU時間ではありません。

gradient fieldの生成、cull、compositeを通した再利用回数別payloadモデルを追加しました。[全条件JSON](assets/gradient-storage-amortization-study.json)、[比較図](assets/gradient-storage-amortization-study.png)、[再生成コード](experiments/gradient_storage_amortization_study.py)。論理payload式で、GPU実測ではありません。

8bit勾配のゼロ中心RG8_UNORM符号化を追加比較し、SNORMおよびRG16Fと画質差を確認しました。HLSL decode variantもDXIL/SPIR-V検証済みです。結果は[gradient比較JSON](assets/gradient-storage-quality-study.json)と[compile記録](assets/gradient-storage-shader-validation.json)。

動くroad/thin-waves/dispersed-dots maskを60fps・31 frame追跡し、縮小率と勾配計算順による変位誤差・時間増分残差を比較しました。さらに縮小heat textureのfloat32対R8 UNORMを対にし、量子化による追加差分も記録しました。[誤差図](assets/moving-mask-temporal-resolution-study.png)、[R8量子化差分図](assets/moving-mask-r8-quantization-study.png)、[中間フレームrender sheet](assets/moving-mask-temporal-render-comparison.png)、[JSON](assets/moving-mask-temporal-resolution-study.json)、[再生成コード](experiments/moving_mask_temporal_resolution_study.py)。細波や点群では1/2でもp95誤差が約4px。CPU計算でGPU時間や主観ちらつきの評価ではありません。

R8 heat maskへσ=0/0.5/1/2px Gaussian prefilterを適用し、画像差、support、輪郭曲率、8/16/32px active tile数を比較しました。[画質・support図](assets/mask-edge-blur-quality-study.png)、[active tile図](assets/mask-edge-blur-tile-support.png)、[レンダーシート](assets/mask-edge-blur-render-comparison.png)、[全数値JSON](assets/mask-edge-blur-quality-study.json)、[再生成コード](experiments/mask_edge_blur_quality_study.py)。細線・点群でblurがsupport/tile数を増やすため、処理削減にはならない条件があります。CPUモデルでGPU時間は未計測。

sigma blurを付けたmaskをサブピクセル移動し、60fps・31 frameで変位増分残差と各frameの平均support/active tile数を集計しました。[時間誤差/area図](assets/mask-edge-blur-temporal-study.png)、[動画render sheet](assets/mask-edge-blur-temporal-render-sheet.png)、[全数値JSON](assets/mask-edge-blur-temporal-study.json)、[再生成コード](experiments/mask_edge_blur_temporal_study.py)。roadと細波/点群でblur後のtile面積の傾向が異なります。GPU時間・主観ちらつきの評価ではありません。

熱源maskを低解像度化した際の「先に縮小して勾配算出」と「先に勾配算出して縮小」を6形状・3縮尺で比較し、境界距離とレンダー差を保存しました。[比較図](assets/gradient-resampling-order-study.png)、[render sheet](assets/gradient-resampling-render-comparison.png)、[JSON](assets/gradient-resampling-order-study.json)、[再生成コード](experiments/gradient_resampling_order_study.py)。細波・点群は縮小率が上がるとsupportを大きく失います。CPU画像モデルでGPU時間は未計測。

熱源gradientのRG32F/RG16F/RG8_SNORM/隣接maskからの直接計算を6 mask・2強度で比較しました。[誤差図](assets/gradient-storage-quality-study.png)、[レンダー比較](assets/gradient-storage-render-comparison.png)、[JSON](assets/gradient-storage-quality-study.json)、[HLSL compile validation](assets/gradient-storage-shader-validation.json)、[再生成コード](experiments/gradient_storage_quality_study.py)。

元画像・noise-only・contour-lens-only・50:50合成とdepth weight比較の注釈付き[レンダーシート](assets/heat-haze-component-render-sheet.png)を追加しました。[数値JSON](assets/heat-haze-component-render-sheet.json)、[再生成コード](experiments/heat_haze_component_render_sheet.py)。

深度weight 0/35/65/100%とdepth map/screen-Y fallbackを比較し、2.5Dレンダー画像と変位・画素差を保存しました。[比較PNG](assets/depth-weight-render-study.png)、[全数値JSON](assets/depth-weight-render-study.json)、[再生成コード](experiments/depth_weight_render_study.py)。

tile dispatchの端数寸法、list容量、異なるtile edgeによる取りこぼしをCPUで49,923条件検証しました。[契約JSON](assets/tile-dispatch-contract-study.json)、[再生成コード](experiments/tile_dispatch_contract_study.py)。

8/16/32px tile edgeを6種類maskの名目payload式へ反映し、support bounding ROIとも比較しました。連結maskではROI、疎な散在maskでは再利用後の小tileが有望というモデル結果です。[reuse回数×形状×寸法のJSON](assets/tile-edge-payload-sweep.json)、[比較図](assets/tile-edge-payload-sweep.png)、[再生成スクリプト](experiments/tile_edge_payload_sweep.py)。GPU時間の計測ではありません。

tile listのuint2 append、線形index append、dense bitsetを最大容量と常駐metadata bytesで比較しました。[比較図](assets/tile-metadata-encoding-study.png)、[JSON](assets/tile-metadata-encoding-study.json)、[再生成コード](experiments/tile_metadata_encoding_study.py)。bitsetは最小ですが、active tile indirect dispatchには別のcompact段が必要です。GPU時間は未計測。

row-major linear uint indexを実際のHLSL cull/composite両passへ追加し、uint2座標版と8/16/32px×DXIL/SPIR-Vを比較しました。[byte差・最大容量図](assets/tile-linear-index-shader-study.png)、[hash/compile JSON](assets/tile-linear-index-shader-study.json)、[再生成コード](experiments/tile_linear_index_shader_study.py)。DXIL validation通過。metadata容量は半減しますがSPIR-V binaryは大きくなり、実GPU速度は未測定です。

HLSL cull/composite shaderを8/16/32px tile edgeでDXIL・SPIR-V生成し、12 variantのサイズと制約を記録しました。[全hash・サイズJSON](assets/tile-edge-shader-variants.json)と[再現条件](docs/production-rendering.md)。実機速度ではありません。

compute compositeのsRGB SRV＋analytic encodeと参照LUT encodeを比較しました。[画像差分](assets/tile-color-encode-image-comparison.png)、[条件別グラフ](assets/tile-color-encode-parity-study.png)、[全数値JSON](assets/tile-color-encode-parity-study.json)。copyのUNORM code value往復は256値すべて差0でした。

深度画像を読み込んだデモ画面:

![深度マップを使った熱揺らぎデモ](assets/heat-haze-study.png)

## 研究のねらい

実写の熱揺らぎでは、温度差が生む屈折率勾配によって背景の光線がわずかに曲がり、背景が局所的にゆらいで見えます。本研究では、物理現象の印象を保ちながら、画像・映像に適用できる制御可能なスクリーンスペース手法を検討します。

## スコープ

- **2D**: 画像を入力し、時間変化する変位場で背景を再サンプリングする。
- **2.5D**: 深度または高さマスクを使い、効果の強度、遮蔽、熱源との距離依存を制御する。
- **対象表現**: 道路上の陽炎、炎・排気の上昇気流、熱源周辺の局所的な歪み。
- **非目標**: 流体や光線の完全な物理シミュレーション。まず視覚的に説得力のある近似を作る。

## 初期仮説

1. 低周波のゆっくりした歪みと、高周波の小さな揺れを重ねると熱気らしさが出る。
2. ノイズの時間変化だけでなく、熱源から上向きに流れる速度場を加えると、単なる水面ゆらぎとの差が明確になる。
3. 屈折変位を温度（または熱源）マスクと深度で減衰させれば、前景や遠景への不要な歪みを抑えられる。

## 実験ロードマップ

1. **基準実装**: 単一の2D画像、2成分の滑らかなノイズ、時間依存のUV変位。
2. **流れの導入**: 上向きの移流、熱源ごとの速度、複数スケールのノイズ。
3. **マスク制御**: 熱源マスク、距離減衰、エッジのソフト化。
4. **2.5D化**: 深度マップによる強度・速度制御と前景保護。
5. **比較・調整**: パラメータ比較シーンを作り、自然さ・安定性・速度を記録。

詳細は [`docs/research-plan.md`](docs/research-plan.md) を参照してください。
本番品質、画質と計算量の比較、および HLSL / CUDA の移行方針は [`docs/production-rendering.md`](docs/production-rendering.md) にまとめています。

熱マスク重み付き上昇流と一様上昇流のレンダー・時間比較は[画像](assets/updraft-velocity-render-comparison.png)、[JSON](assets/updraft-velocity-study.json)、[再現script](experiments/updraft_velocity_study.py)にあります。

2/4/8秒の周期再生と継ぎ目誤差比較は[レンダー](assets/periodic-time-loop-render-comparison.png)、[継ぎ目plot](assets/periodic-time-loop-seam-study.png)、[数値](assets/periodic-time-loop-study.json)、[再現script](experiments/periodic_time_loop_study.py)を参照してください。

source UVの画面端clamp、fade、fallback比較は[端部render](assets/uv-boundary-render-comparison.png)、[数値](assets/uv-boundary-study.json)、[再現script](experiments/uv_boundary_study.py)を参照してください。

noise周波数floorと1/2〜1/16 fieldのエイリアシング比較は[render sheet](assets/noise-frequency-alias-render-comparison.png)、[時間誤差plot](assets/noise-frequency-alias-temporal-study.png)、[JSON](assets/noise-frequency-alias-study.json)、[再現script](experiments/noise_frequency_alias_study.py)を参照してください。

noise octaveと縦揺れ成分のablationは[render sheet](assets/noise-component-ablation-render-comparison.png)、[時間誤差plot](assets/noise-component-ablation-temporal-study.png)、[JSON](assets/noise-component-ablation-study.json)、[再現script](experiments/noise_component_ablation_study.py)にあります。

tile cullの1/255〜8/255閾値によるtile savingsと画素差は[coverage](assets/tile-cull-threshold-coverage.png)、[plot](assets/tile-cull-threshold-sweep.png)、[JSON](assets/tile-cull-threshold-study.json)、[再現script](experiments/tile_cull_threshold_study.py)に記録しました。

GPU実測時の条件・raw CSV項目・集計方法は[GPU benchmark protocol](docs/gpu-benchmark-protocol.md)と[analyzer](experiments/analyze_gpu_benchmark.py)を参照してください。

heat依存の上昇流profile比較は[render](assets/updraft-profile-render-comparison.png)、[時間誤差](assets/updraft-profile-temporal-study.png)、[JSON](assets/updraft-profile-study.json)、[再現script](experiments/updraft_profile_study.py)にあります。

周期sinの7次/9次最小最大誤差近似による画質・時間安定性比較も追加しました。最終画像と2秒の時間比較、巨大位相での精度低下は[`production rendering notes`](docs/production-rendering.md#周期sin近似の品質と静的shader出力)、全数値と再現scriptはそれぞれ[JSON](assets/sine-approximation-study.json)と[experiment](experiments/sine_approximation_study.py)を参照してください。

## ライセンスと素材

コードのライセンス、サンプル画像、参照資料の扱いは、利用する素材を決めてから明記します。出典とライセンスが不明な素材はコミットしません。
