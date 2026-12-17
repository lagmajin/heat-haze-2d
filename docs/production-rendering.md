# 本番レンダリングへの移行計画

## 温度から屈折へ：薄層光路積分の基準

温度場を屈折へ結ぶ最小モデルとして、一定圧力の理想気体とGladstone–Dale近似から `n(T)-1=(n_air,0-1) T_ambient/T` を置き、背景空気との差分屈折率を光路方向に積分する。薄層・小角近似では偏向角を `alpha ~= grad_perp(OPL)`、投影変位を `f_pixels*(1-z_layer/z_background)*alpha` とする。これにより、screen-space displacementは温度そのものではなく、温度由来の光路長差の横勾配に対応する。

960×540の合成上昇Gaussian plume（300K ambient、最大+80K、光路5m）を256点CPU積分に対して比較した。1/2/4/8点の変位誤差p95は0.00992/0.00229/0.000562/0.000140px。中央の道路画像差も1点でMAE 0.00100/255、4点で0.000071/255だった。1点なら基準比99.61%、4点なら98.44%の積分field評価数を省く名目計数となる。ただしこの場は奥行き方向に滑らかで、N=256も連続積分の真値ではない。層内の急変や乱流に必要な点数を決める結果ではない。

このモデルは直線光路上で一度だけ勾配を積分するfirst-order thin screenで、ray path feedback、熱輸送、乱流、波長依存、実カメラ校正を含まない。sample count×pixel countは演算回数の代理値で、CPU/GPU時間・帯域・shader性能ではない。GPU実装ではまずdepth samplesを固定し、同じ温度場から生成したOPL/変位とlinear-light合成画像をCPU基準に照合してから、実デバイスtimestampを取る。図・JSON・再生成コードは [`assets/thermal-optical-path-integration-study.png`](../assets/thermal-optical-path-integration-study.png)、[`assets/thermal-optical-path-integration-render-sheet.png`](../assets/thermal-optical-path-integration-render-sheet.png)、[`assets/thermal-optical-path-integration-study.json`](../assets/thermal-optical-path-integration-study.json)、[`experiments/thermal_optical_path_integration_study.py`](../experiments/thermal_optical_path_integration_study.py)。

### 可視光の分散とレイ曲がり

同じ温度依存屈折率に可視波長分散を加え、450/550/650nmの3波長で屈折変位を比較した。空気分散は587.6nmで `n-1=2.77e-4`、Abbe V=90となるCauchy式に合わせた例示値である。300K背景、合成上昇plume、0.025m刻みの近軸Euler ray marchでは、450–650nmの最大変位差は20K/1mで0.029px、80K/5mで0.107px、150K/10mで0.205pxだった。通常寄りの条件で色別UVを使う利得は小さく、HLSLの最初の実装は単一変位fieldを維持する判断が妥当。極端条件や色縁を演出として求める場合だけ、色別samplingを追加測定する。

同じ80K/5mの550nmについて、ray pathを曲げた計算と平行直線rayの積分差はp95=0.00027px、最大=17.9px。最大差は非常に局所的で、単一最大値だけから全画面の必要品質を判断しないこと。150K/10mでは最大差=67.9px、p95=0.00614pxへ広がり、強い温度勾配・長い光路では一枚の固定screenへまとめる近似の外れ値に注意が要る。高パーセンタイルに加え、熱源境界・背景エッジ近傍の誤差を別に見る。

これはsynthetic profileと例示的Abbe値を使ったCPU studyで、湿度・圧力校正、乱流、実レンズ色収差、物理的camera spectral responseを含まない。3波長をRGBへ割当てたPNGは色分離を見やすくした可視化で、物理的な色再現ではない。Euler step 0.025mの収束やGPU時間も未検証。条件別画像・比較図・JSON・再現コードは [`assets/spectral-ray-path-demo.png`](../assets/spectral-ray-path-demo.png)、[`assets/thermal-spectral-ray-path-study.png`](../assets/thermal-spectral-ray-path-study.png)、[`assets/thermal-spectral-ray-path-study.json`](../assets/thermal-spectral-ray-path-study.json)、[`experiments/thermal_spectral_ray_path_study.py`](../experiments/thermal_spectral_ray_path_study.py)。

### 温度勾配fieldの解像度と格子位相

解析微分を基準に、0.25/0.5/1/2 sample per output pixel per axisの格子で屈折率勾配を中央差分し、出力pixel位置へbilinear再構成した。格子位相を0/0.25/0.5/0.75pxずらしても、滑らかな合成plumeのactive support内変位p95は0.5 sample/axisで0.00029〜0.00031px、1/axisで0.00005〜0.00008px。半解像度格子の勾配field評価数はborder込みでfull outputの約25.3%。この条件ではhalf-resolution gradient fieldが候補になるが、field workを約75%減らす算術値はGPU時間短縮を意味しない。

画像全体のRGB MAEはhalf-resolution/phase 0で0.00186/255と小さい一方、最大RGB差は56 codeで道路の高コントラストedgeに出る。平均値だけの評価では少数edge pixelの差を隠すため、変位p95と画像MAE/maxを併記する。1/4軸ではactive support変位p95が約0.0013px、RGB max差79〜82 codeへ増え、強く縮小するほど高周波画像edgeのsampling差が目立つ。

これは滑らかな単一の解析Gaussian、単一背景でのstatic CPU比較。格子位相はx/y同位相で動的時間ちらつきを代表せず、mask rasterization/R8、texture precision、GPU filtering/timeは未検証。supportは温度上昇が最大の1%を超える画素と定義した。JSON・図・位相比較画像・再生成コードは [`assets/thermal-gradient-grid-phase-study.json`](../assets/thermal-gradient-grid-phase-study.json)、[`assets/thermal-gradient-grid-phase-study.png`](../assets/thermal-gradient-grid-phase-study.png)、[`assets/thermal-gradient-grid-phase-render.png`](../assets/thermal-gradient-grid-phase-render.png)、[`experiments/thermal_gradient_sampling_phase_study.py`](../experiments/thermal_gradient_sampling_phase_study.py)。

この試作を本番品質へ進めるときは、画質と計算量を同じ入力、解像度、時刻、変位上限で比較する。CPU Canvas は参照実装として残し、最終ターゲットは HLSL を使う GPU のフルスクリーン・パスとする。CUDA は次点候補で、オフライン連番処理や NVIDIA 専用パイプラインが要件になった場合に検討する。

## 現在の参照実装

- 960×540 の Canvas 2D、1出力ピクセルにつき1回の変位評価。
- 熱源マスクは8-bitグレースケールに揃え、中央差分の勾配を事前計算する。
- 出力ピクセルごとにノイズ関数、深度減衰、変位合成を計算し、背景を最近傍またはバイリニアで再サンプリングする。
- 背景再サンプリングはニアレスト、sRGB値上のバイリニア、linear-lightバイリニアを比較できる。linear-lightを既定とする。
- 熱源値と勾配がともにゼロの画素は背景をそのままコピーし、ノイズ・屈折の計算を省く。チェックボックスで同じ出力のまま無効化して比較できる。
- 合成、深度、熱源を個別にグレースケール表示し、PNGへ書き出せる。
- 1920×1080は2,073,600出力ピクセル、3840×2160は8,294,400出力ピクセル。後者は現在の960×540比で16倍のピクセル計算になる。
- ブラウザでは背景・深度・熱源マスクを個別に読み込める。合成結果に加え、深度と熱源レイヤーをグレースケールで表示してPNGへ出せる。

Canvas 実装の時間は測定していない。上記はピクセル数の計数であり、実行時間やGPU実装の性能を意味しない。

## 画質と計算量の比較軸

| 変更 | 画質の観察 | 計算・メモリの観察 |
| --- | --- | --- |
| ニアレスト / sRGBバイリニア / linear-lightバイリニア | 小さいサブピクセル変位での階段、細線の安定性、明暗境界 | CPUでは4 texel相当と色変換。GPUはsRGB SRVのlinear samplerを基本案とする |
| 全解像度 → 低解像度変位場 | 境界の位置誤差、細いマスクの消失、時間ちらつき | 変位・ノイズ計算の評価ピクセル数。1/2幅・高さなら場の評価数は75%減るが、拡大費用が加わる |
| 解析ノイズ → ノイズテクスチャ | 周期性、反復、フレーム間の滑らかさ | sin/cos評価とテクスチャ帯域の交換 |
| 各フレームでマスク勾配 → 事前計算 | マスク更新時の境界追従 | 4近傍サンプルと勾配テクスチャの追加帯域・保存費用の交換 |
| sRGB値の補間 → linear-light補間 | 明暗境界の光量とコントラスト | sRGB texture formatとSRV/RTV変換の利用可否 |

比較時は同じフレーム時刻、背景、深度、マスク、変位上限を固定し、画像差（MAE/RMSE）、輪郭位置差、時間差分を記録する。速度は出力解像度ごとに複数回計測し、GPU timestamp の中央値と p95 を残す。画素数の削減率だけを速度改善として扱わない。

### 参照画像での補間品質比較

960×540の同じ道路画像、サンプル深度・熱源マスク、時刻1.2秒、変位上限18px、マスク外スキップONで、linear-light結果を基準に比べた。

| 比較 | MAE (0–255 RGB) | RMSE (0–255 RGB) | 異なる画素 | 最大差 |
| --- | ---: | ---: | ---: | ---: |
| sRGB値バイリニア | 0.0110 | 0.3398 | 0.977% | 39/255 |
| ニアレスト | 0.0286 | 0.9702 | 1.295% | 125/255 |

平均差は小さいが、最大差は道路の高コントラスト境界に集まる。単一の手続き画像での数値だけでは見た目の好みや実写素材の品質は決められない。比較画像は [`assets/sampling-comparison.png`](../assets/sampling-comparison.png)。

### マスク外計算の省略

サンプル道路マスクでは、960×540の518,400画素中32,130画素（6.198%）が非ゼロ、93.802%はゼロだった。同じマスク・深度・強度8px・linear-lightで5フレームを暖機した後、Canvas描画30回を計測した。

| 補間 | スキップON 中央値 / p95 | スキップOFF 中央値 / p95 |
| --- | ---: | ---: |
| linear-light | 16.6 / 17.9 ms | 18.9 / 22.5 ms |
| sRGB値 | 8.8 / 10.2 ms | 17.1 / 19.0 ms |
| ニアレスト | 8.5 / 16.9 ms | 18.0 / 20.1 ms |

linear-light条件でON/OFFの出力画素差は0だった。これはヘッドレスChromium上の同期JavaScript時間であり、GPU計測でも実運用の安定したフレーム時間でもない。別バッチでは線形補間の中央値が揺れたため、割合はこのマシンと負荷に限った参考値とする。GPU側ではマスク外ピクセルを早期returnする分岐と、波面内の分岐発散を実測して判断する。

デモには固定時刻ベンチボタンを追加した。時刻1.2秒、5フレーム暖機、30フレーム計測、960×540、強度8px、揺らぎスケール28px、速度42/100、熱源幅30%、深度影響65%、レンズ混合50%、手続き背景・手続き熱源・画面Y深度近似で行った、HeadlessChrome 156/Linux x86_64の連続測定は次の通り。各方式でONとOFFのRGB出力差は0だった。

| 補間 | スキップON 中央値 / p95 | スキップOFF 中央値 / p95 |
| --- | ---: | ---: |
| linear-light | 11.9 / 17.1 ms | 17.0 / 19.2 ms |
| sRGB値 | 8.5 / 11.7 ms | 15.7 / 19.1 ms |
| ニアレスト | 8.5 / 10.9 ms | 15.5 / 17.3 ms |

計測JSONは [`assets/canvas-skip-benchmark.json`](../assets/canvas-skip-benchmark.json)。同じブラウザー内で方式を順番に測り、ホスト負荷やJIT状態の影響を受ける。補間モード間の時間比較はCPU実装コストの比較であり、画像品質の順位ではない。デモのボタンは選択中の補間方式を同じ条件で計測し、JSONを保存できる。GPU timestampの代わりにはならない。

## 疎なマスクを矩形ROIにまとめる案

sample-road-heat-mask.png（960×540、8-bit grayscale）で非ゼロの熱源値は32,130画素（6.198%）。熱源値または中央差分勾配が非ゼロの外接矩形は x=403..557、y=315..539、155×225画素で、画面全体の6.727%を覆う。矩形の内部は空白を含む。このためCPU参照では同じ画素値を保ったまま、全画面ループをこの矩形へ切り詰めればピクセル単位の場計算を最大93.27%減らせる幾何条件にある。ただしこの範囲は変位場の支持域だけである。後続のROI試験で、出力側は熱源または輪郭勾配が有効なpixelを覆えば足り、フルサイズ背景textureをsampleする場合は変位量で出力ROIを膨張させなくてよいことを確認した。背景texture自体をcropするときは、そのcrop範囲を変位量とbilinear filter footprint分だけ膨張させる。

この数値はマスクファイルから直接集計した矩形面積で、実行時間や見た目の改善を計測したものではない。Canvas出力のROI対全画面画像差、および時間計測はこの環境のブラウザー起動制約で未実施。ROIの安全な境界は「出力処理ROI」と「背景texture crop」を分けて扱う（後述）。GPUでは1画素ごとの早期returnに加え、マスク由来のタイル活性判定で波面の分岐発散を避けられるかを候補にする。タイル粒度ごとに余分に処理する画素数、追加マスク帯域、GPU timestampを比較する。

### 出力ROIと背景texture cropの境界安全性

変位のため出力領域そのものを最大変位分だけ広げる必要があるかを固定フレームで比較した。正しい出力supportは`HeatMask != 0 OR HeatGradient != 0`。960×540サンプルでsupport bboxはx=403..557、y=315..539（exclusive bounds [403,315,558,540]）。8px強度では各軸の変位上限が8pxなので、背景textureを別途cropするときはbilinear footprint 1pxも含め9px余白を付けた。16px tileでの出力処理bboxは[400,304,560,540]、画面の7.28%。対応するsource cropは[391,295,569,540]、8.41%。

出力はsupport外を元背景pixelのまま残し、tile bbox内だけfull-size sourceからsampleした結果が全画面Python参照と完全一致（changed pixels=0, max RGB diff=0）。cropした背景から同じ出力tileをsampleした場合も0差だった。strength 8/18/32pxで出力tile boundsは不変、source cropのみ拡大した。従って「出力処理範囲」と「背景の読み取り範囲」は別々に計算する。フルサイズsource SRVがある通常のfullscreen passなら出力tile boundsを変位量で広げない。source textureをcrop/streamする場合のみ、各成分の最大変位+filter footprintだけsource boundsを広げ、画面端では元のglobal clamp規則を保つ。

| strength | 16px tileの出力面積 | source crop余白/面積 | 全画面差分画素 / 最大RGB差 |
| ---: | ---: | ---: | ---: |
| 8px | 7.28% | 9px / 8.41% | 0 / 0 |
| 18px | 7.28% | 19px / 9.74% | 0 / 0 |
| 32px | 7.28% | 33px / 11.73% | 0 / 0 |

| tile edge | 出力tile bounds | 出力面積 | source crop (+9px) | source crop面積 | 全画面差分画素 / 最大RGB差 |
| ---: | --- | ---: | --- | ---: | ---: |
| 8 px | [400,312,560,540] | 7.04% | [391,303,569,540] | 8.14% | 0 / 0 |
| 16 px | [400,304,560,540] | 7.28% | [391,295,569,540] | 8.41% | 0 / 0 |
| 32 px | [384,288,576,540] | 9.33% | [375,279,585,540] | 10.57% | 0 / 0 |
| 64 px | [384,256,576,540] | 10.52% | [375,247,585,540] | 11.87% | 0 / 0 |

CPU画像試験1フレームの結果でGPU時間や別maskでの支持域サイズは測っていない。tile support判定に勾配textureを含める。全結果JSONは [`assets/output-roi-safety-study.json`](../assets/output-roi-safety-study.json)、可視化は [`assets/output-roi-safety-study.png`](../assets/output-roi-safety-study.png)、再生成コードは [`experiments/output_roi_safety_study.py`](../experiments/output_roi_safety_study.py)。

### noise scaleとsource crop余白

16px tile、同じsupport・時刻1.2秒・depth 65%・lens mix 50%でnoise scale 12/28/50px、strength 8/18/32pxを比較した。観測した最大変位成分は、強度8pxで5.12/6.70/5.27px、18pxで11.51/15.08/11.85px、32pxで20.46/26.82/21.06px（scale順）。source cropの固定フレーム用余白を`ceil(max(|dx|,|dy|))+1`、全フレーム向け保守余白を`ceil(strength)+1`（1pxはbilinear footprint）とした。各noise scaleで画像cropを変えても、両余白とも全画面参照との差分画素0・最大RGB差0だった。

| strength | scale 12/28/50pxの観測余白 | 保守余白 | 保守crop面積 | 観測crop面積 (scale 12/28/50px) |
| ---: | ---: | ---: | ---: | ---: |
| 8px | 7 / 8 / 7px | 9px | 8.41% | 8.16 / 8.28 / 8.16% |
| 18px | 13 / 17 / 13px | 19px | 9.74% | 8.93 / 9.47 / 8.93% |
| 32px | 22 / 28 / 23px | 33px | 11.73% | 10.15 / 11.00 / 10.29% |

観測余白による節約量は固定時刻・このnoise実現に限る。アニメーション全体の変位範囲が別時刻で広がる可能性があるため、production cropはshaderが保証するstrength boundを使うか、時間domain全体を解析する。noise scale変更で出力support bboxは変わらず、必要な安全余白を直接変えるのは最大変位成分である。9条件のJSONとグラフは [`assets/source-crop-scale-sweep.json`](../assets/source-crop-scale-sweep.json) / [`assets/source-crop-scale-sweep.png`](../assets/source-crop-scale-sweep.png)、再生成コードは [`experiments/source_crop_scale_sweep.py`](../experiments/source_crop_scale_sweep.py)。GPU runtime未計測。

### 時間domainでのsource crop余白

0〜2秒を60fps相当でサンプリングした121フレームについて、同じnoise scale/strength条件の最大変位成分を追跡した。noise scale 12pxの最大時刻はt=0、28pxは0.883秒、50pxは0.4秒。各スケールの8/18/32px強度で必要になった余白（ceil(max component)+1 filter texel）はそれぞれ12px scaleで9/18/31px、28px scaleで8/17/29px、50px scaleで8/15/26px。各組のピークsample時刻でstrength+1の保守cropと時間サンプルから得たcropを描画し、両方とも全画面出力との差分0を確認した。

| noise scale | sampled peak time | sampled margin, strength 8/18/32px | conservative margin |
| ---: | ---: | ---: | ---: |
| 12px | 0.000s | 9 / 18 / 31px | 9 / 19 / 33px |
| 28px | 0.883s | 8 / 17 / 29px | 9 / 19 / 33px |
| 50px | 0.400s | 8 / 15 / 26px | 9 / 19 / 33px |

この走査は連続時間極値を証明しない。特にphase間のピークを見逃す可能性があるので、任意アニメーションを保証するcropは宣言strength上限を使う。時間domain走査は映像duration/fps内で実効的に余白を削れるかを見る予備検査。全9条件の数値と比較グラフは [`assets/source-crop-temporal-sweep.json`](../assets/source-crop-temporal-sweep.json) と [`assets/source-crop-temporal-sweep.png`](../assets/source-crop-temporal-sweep.png)、再生成コードは [`experiments/source_crop_temporal_sweep.py`](../experiments/source_crop_temporal_sweep.py)。GPU未計測。

### 熱源マスクのタイル活性率

8-bitマスクで1画素でも非ゼロならタイルを処理対象にし、4/8/16/32/64pxタイルを集計した。各タイルを個別にdispatch/scissorできた場合のカバー面積はそれぞれ画面の6.35/6.64/7.04/8.94/10.52%。非ゼロ熱源は6.20%なので、処理対象画素の上乗せは約2.4/7.2/13.5/44.2/69.7%。タイルをひとつの外接矩形へまとめる場合の面積は6.74/7.16/7.41/9.48/11.85%で、空洞を跨ぐ余分処理が増える。タイル判定数を減らす粗い粒度は対象面積を増やすため、粒度の選定はGPU上で判断する。

この集計は固定画像マスクに対するCPU上の理想カバレッジであり、タイルリスト構築・GPU dispatch・マスク帯域・wave内分岐発散・速度を測っていない。出力処理ROIは熱源または輪郭勾配が有効な出力pixel supportを覆う。背景textureはその変位先をフル画像からsampleできるので、出力ROI自体を変位量だけ膨らませる必要はない。一方、背景texture自体をcropする場合は最大変位とfilter footprint分だけcrop boundsを拡張する。再生成スクリプトは [`experiments/mask_tile_study.py`](../experiments/mask_tile_study.py)、数値は [`assets/mask-tile-study.json`](../assets/mask-tile-study.json)、可視化は [`assets/mask-tile-study.png`](../assets/mask-tile-study.png) と [`assets/mask-tile-coverage.png`](../assets/mask-tile-coverage.png)。

### mask blurが輪郭とtile活性に与える影響

R8 heat maskへGaussian sigma 0/0.5/1/2pxを適用し、同じ960×540 scene・時刻1.2s・strength 18pxで出力画像、1-code thermal support、輪郭曲率、8/16/32px tile活性を比較した。blurはnearest boundary・3σ truncateのfloat32 prefilter。tile活性supportは`heat > 1/255 OR abs(gradient component) > 1/255`。

roadではsigma=2pxでimage MAE=0.0168/255、edge-band curvature p95は0.00784→0.00173、16px active tilesは137→142と小幅増に留まった。thin wavesではsigma=1pxでMAE=0.3875、support 6.67%→9.92%、16px tiles 401→467、curvature p95 2.0→0.218。dispersed dotsは同じsigmaでMAE=0.6511、support 8.37%→15.62%、tiles 1,141→1,300。sigma=2pxではdots support 25.76%、tiles 1,496まで広がった。したがってblurで輪郭を滑らかにすると、細線・散在shapeでは効果領域とtile coverageが増え、work削減にならない。roadのような広く滑らかなmaskでは見た目差・tile増とも小さかった。

blurはart-direction/edge smoothing knobとして有用だが、視覚上の好みや実写品質を数値差だけで決めない。静的maskなら前処理・cache化できるが、dynamic maskではblur convolutionのbuild費と更新頻度が追加される。本試験はGaussian filter費を計算量モデルへ含めず、tile geometryのみ測った。threshold 1/255を使わないexact-zero supportではactive areaがさらに増える可能性がある。図・JSON・再生成コードは [`assets/mask-edge-blur-quality-study.png`](../assets/mask-edge-blur-quality-study.png)、[`assets/mask-edge-blur-tile-support.png`](../assets/mask-edge-blur-tile-support.png)、[`assets/mask-edge-blur-render-comparison.png`](../assets/mask-edge-blur-render-comparison.png)、[`assets/mask-edge-blur-quality-study.json`](../assets/mask-edge-blur-quality-study.json)、[`experiments/mask_edge_blur_quality_study.py`](../experiments/mask_edge_blur_quality_study.py)。CPU image modelでGPU時間は未計測。

### 動くmaskのedge blurと時間誤差

前項のGaussian prefilterをroad、thin waves、dispersed dotsの60fps/0.5秒/31 frame subpixel translationへ拡張した。blurred static maskを先に生成してからframeごとにbilinear shiftし、変位fieldを求めた。時間誤差はblurred候補の隣接frame displacement incrementからunblurred基準のincrementを引いた値。これは時間方向の差であり、主観的flicker scoreではない。active support/tile countは移動全frameで各frame計算し、mean/maxを集計した。

road/σ=2pxのtemporal residual p95は0.0876px、1-code effect support平均5.84%、16px active tile平均139.6で、σ=0の6.11%/146.7より小さかった。一方、thin wavesはσ=2でtemporal residual p95=3.55pxだが、effect support 7.46%→14.05%、16px tiles 416→549（約32%増）。dispersed dotsもresidual 3.41px、support 10.07%→26.34%、tiles 1,131→1,509（約33%増）。mask morphologyによりblurとsubpixel threshold crossingの関係が異なり、輪郭smoothだけで全形状のtemporal stabilityやtile workを改善できない。

blurred maskがunblurred referenceから動くために生じるdifference residualであり、blur自体が不安定かどうかの判定ではない。static convolution費用、dynamic mask blur更新、frame-to-frame知覚評価、GPU timestampは未計測。全frame JSON・render sheet・図・再生成コードは [`assets/mask-edge-blur-temporal-study.json`](../assets/mask-edge-blur-temporal-study.json)、[`assets/mask-edge-blur-temporal-render-sheet.png`](../assets/mask-edge-blur-temporal-render-sheet.png)、[`assets/mask-edge-blur-temporal-study.png`](../assets/mask-edge-blur-temporal-study.png)、[`experiments/mask_edge_blur_temporal_study.py`](../experiments/mask_edge_blur_temporal_study.py)。

### mask形状によるtile efficiencyの変化

HLSL cull passと同じく、tileをactiveにするsupportを`heat != 0 OR central-difference gradient != 0`として6形状を比較した。支持面積は全ケース6.27〜8.37%と近いが、16px tileで処理する面積はroad 7.09%、single disk 7.51%、four islands 8.59%、clustered islands 10.72%、thin waves 19.80%、dispersed dots 55.94%。単一外接rectangle ROIは同じ順に7.28%、9.68%、33.58%、11.11%、80.00%、100.00%。

この結果から、単一の疎なroad supportなら16px tileまたはbboxが詰まるが、分離した/細長い/点在するmaskはbboxを大きく処理してしまう。tile listは分散dotでも改善する一方、16px tileでもsupportの6.68倍を処理し、4px tileへ細分するとtile数とGPU管理コストが増えるため、自動的な速度優位とは言えない。形状adaptiveなtile粒度か、mask近傍に密なregionを合併する方法が候補。数値・可視化・再現コードは [`assets/mask-morphology-tile-study.json`](../assets/mask-morphology-tile-study.json)、[`assets/mask-morphology-tile-coverage.png`](../assets/mask-morphology-tile-coverage.png)、[`assets/mask-morphology-tile-cost.png`](../assets/mask-morphology-tile-cost.png)、[`experiments/mask_morphology_tile_study.py`](../experiments/mask_morphology_tile_study.py)。これはCPU上の面積計数と合成maskであり、GPU timestamp/分岐効率の測定ではない。

### 異なるmask形状での16px tile画像一致

同じ6種maskを手続き道路背景へ適用し、960×540・time 1.2s・noise scale28px・depth65%・lens mix50%で全画面参照と16px active-tile coverageのみを描く経路を比較した。強度8pxと18pxの両方、計12ケースで差分画素0・最大RGB差0。active tile判定は`heat != 0 OR gradient != 0`を使うため、mask境界で熱値0でも勾配のみ残る画素を落とさない。

これはCPU画像シミュレーションで、GPUのdispatchや実時間を評価しない。画面では全画面とtile限定画像が一致しても、形状別の処理面積差は残る（前節）。レンダー画像一覧は [`assets/mask-morphology-roi-render-study.png`](../assets/mask-morphology-roi-render-study.png)、全差分値は [`assets/mask-morphology-roi-render-study.json`](../assets/mask-morphology-roi-render-study.json)、再生成コードは [`experiments/mask_morphology_roi_render_study.py`](../experiments/mask_morphology_roi_render_study.py)。

### HLSL active tile compactionの試作

[`shaders/heat_haze_tile_cull.hlsl`](../shaders/heat_haze_tile_cull.hlsl)は16×16スレッド群ごとに熱源maskまたは勾配が有効な画素を検査し、groupshared flagでタイルを1回だけactive listへatomic appendするcompute prepass。DXC 1.10.2611でDXILとVulkan 1.2 SPIR-Vを生成し、DXIL validatorを通した。DXIL 5,088 bytes、SPIR-V 2,796 bytes。再現コマンド・hashは [`assets/tile-cull-shader-validation.json`](../assets/tile-cull-shader-validation.json)。

これはコンパイル検証で、実機dispatchや出力画像一致は未確認。cull前に12-byte indirect argument bufferを`{0,1,1}`へ初期化し、counter xはshaderがatomic incrementする。dispatch group数分のlist capacity、追加Texture Load、barrier、group内atomic、list-driven後段dispatchの管理も必要。cull後はUAV書き込みからindirect argument/readへbarrier/state transitionを行う。atomic appendの順序は非決定的で、順序依存の描画を避ける。従って疎マスク向けでも必ず速いとは限らない。GPU環境では(1)全画面pixel早期return、(2)全画面でtile active flag参照、(3)本prepass+active-list dispatchを同じ入出力・解像度で比較し、前処理込みtimestamp中央値/p95と出力差を測る。

### copy+cull+tile compositeパイプライン案

[`shaders/heat_haze_copy.hlsl`](../shaders/heat_haze_copy.hlsl)は背景をUNORM UAVへ初期化し、[`shaders/heat_haze_tile_cull.hlsl`](../shaders/heat_haze_tile_cull.hlsl)はheat/gradient有効タイルの座標をactive listへ詰め、[`shaders/heat_haze_tile_composite.hlsl`](../shaders/heat_haze_tile_composite.hlsl)は`DispatchIndirect`相当でactive tileだけを再描画する。未処理タイルも元背景を保持するため、動的背景では毎フレームのcopyが必要。maskが固定ならlist buildはmask更新時だけに償却できる。実装順はindirect argsを`{0,1,1}`に初期化 → cull build（args.xをcounterとしてatomic increment）→ UAV/indirect barrier → source-to-output copy → copy完了barrier → active tile compositeのindirect dispatch。copyはnon-sRGB UNORM SRVからUNORM UAVへencoded値を写す。compositeはsRGB SRVでlinear-light sampleし、結果を手動sRGB encodeしてUNORM UAVへ格納する。alphaはsRGB変換しない。

DXC 1.10.2611で3 shaderすべてのDXILとVulkan 1.2 SPIR-Vを生成し、DXIL validatorを通過。出力サイズとhashは [`assets/tiled-hlsl-pipeline-validation.json`](../assets/tiled-hlsl-pipeline-validation.json)。これはコンパイルだけで、実GPU descriptor、UAV format support、resource barrier、画像一致は未検証。cull前に12-byte indirect argsを`{0,1,1}`へ初期化し、cullがargs.xをatomic incrementする。list capacityはdispatch group数以上とし、cull後にUAV→indirect/read barrierを入れる。特にR8G8B8A8_UNORM storage UAVの可否とstate transitionを実機で確認する。

### sRGB SRVとanalytic encodeの画像差

compute tile compositeではsRGB SRVがsample時にlinearizeし、UNORM UAVへ出す前にshader内でanalytic sRGB encodeを行う。Canvas参照はlinear RGB値を4097段階のencode LUTへ通すため、この二つの出力を6種mask×強度8/18pxで比較した。全12条件で最大差1/255、変化画素率0.145〜0.886%、RGB MAEは0.000548〜0.003525/255。最大ケースはroad/18pxで0.886%画素、MAE=0.003525/255。背景copyのUNORM load/storeは256個の8-bit code value全てで往復差0。

このモデルではanalytic encodeがLUTの線形入力量子化を避けるため、1 code valueの差が散在する。GPUのsRGB SRV filtering精度、shader `pow`実装、UNORM UAV roundingは未実測。画素差0の厳密一致が必要ならGPUで同じ4097-entry LUT版も比較できるが、追加3 lookup/画素のコストとformat supportを測る。知覚画質としては本比較の誤差は極小だが、最終採用は実機差分画像で判断する。全条件JSON/図/再生成コードは [`assets/tile-color-encode-parity-study.json`](../assets/tile-color-encode-parity-study.json)、[`assets/tile-color-encode-parity-study.png`](../assets/tile-color-encode-parity-study.png)、[`assets/tile-color-encode-image-comparison.png`](../assets/tile-color-encode-image-comparison.png)、[`experiments/tile_color_encode_parity_study.py`](../experiments/tile_color_encode_parity_study.py)。

### fullscreen早期returnとtile pipelineの名目payload比較

マスク6形状のsupport/coverage値を使い、960×540で名目resource payload bytesを式計数した。基準pixel shaderは各screen pixelのheat R8 + gradient RG32F + source sample RGBA8 + target store RGBA8に、active support上のdepth R8を加える。tile方式は一回のcull buildで全画面heat+gradient（9 B/pixel）と各active tile list/counter（12 B/tile）を読み書きし、毎フレーム背景copy（8 B/pixel）とtile内判定/active composite（9 B/covered pixel + 9 B/support pixel）を行う。maskをKフレーム再利用する名目比は`[cullBuild/K + copyPlusTile] / fullscreenBaseline`。

16px tileの例では、mask再利用K=1時のtile/fullscreen payload比はroad 1.067、thin waves 1.136、dispersed dots 1.335。K=2ではそれぞれ0.803、0.872、1.071、K=4では0.671、0.740、0.939。つまりこの単純モデルでも分散dotsは4回の再利用が必要になり、mask morphologyと更新頻度が両方効く。

これはformat sizeに基づくnominal payloadで、実DRAM転送量やGPU時間ではない。texture bilinear cache、圧縮、copy engine overlap、barrier、shader命令数、occupancyを含まない。source sampleの4Bはfiltered resultをひとつの4B payloadとして数えており、実際のtap数を意味しない。dynamic backgroundならcopy費は毎フレーム残る。再生成コードは [`experiments/tiled_gpu_access_model.py`](../experiments/tiled_gpu_access_model.py)、全条件JSONは [`assets/tiled-gpu-access-model.json`](../assets/tiled-gpu-access-model.json)、mask形状/再利用回数のグラフは [`assets/tiled-gpu-access-model.png`](../assets/tiled-gpu-access-model.png)。CPU/GPUの時間計測は未実施。

### 境界矩形ROIとtile cullingの選択

同じ6種類の合成maskについて、熱源または勾配のsupport bounding boxを使う矩形ROIと8/16/32px tile cullingを、960×540の名目payload式で比較した。ROIはsupport boundsをキャッシュした前提で、毎フレームの全画面copyに加え矩形内9 B/pixel、support内9 B/pixelを計上する。tileは既存モデルの全画面mask/gradient cull build（9 B/pixel + 12 B/active tile）をmask再利用K回で償却し、frameごとのcopy・coverage・support処理を加える。

道路、単一円、密な複数島、密集島のsupportは画面の一部にまとまり、矩形ROIはfull-screen比53.8〜67.5%のpayloadとなる。roadではtile cullingがROIを下回るまで、8px tileでも約8,799回のmask再利用を要し、16/32pxでは今回の計算範囲で下回らない。反対にthin wavesはROI 90.1%、dispersed dotsは101.4%（bboxがほぼ画面全体）で、8px tileはそれぞれ約1.61/1.42回、16pxは約1.80/2.56回でROIを下回る。32pxはdotsのtile被覆が大きく、損益分岐は約19.49回まで遅れる。したがって、連結したsupportには矩形ROI、細長く散在するsupportで長く再利用できる場合は小tile listを先に試すのが合理的な候補となる。

これは静的maskのboundsを既知とするformat-payload算術である。動的maskでbbox更新を行うscan/readback費、dispatch数、境界tail thread、cache、barrier、atomic競合、occupancyとGPU時間は含めない。8/16/32はCPU側のmask支持域とモデル値から計算しており、HLSL実機の品質一致・timestampは未検証。ROI/tileを本番選択する前に同一の固定入力で出力差、GPU timestamp中央値/p95、およびmask更新頻度を測る。全形状・全再利用回数の数値は [`assets/tile-edge-payload-sweep.json`](../assets/tile-edge-payload-sweep.json)、図は [`assets/tile-edge-payload-sweep.png`](../assets/tile-edge-payload-sweep.png)、再生成コードは [`experiments/tile_edge_payload_sweep.py`](../experiments/tile_edge_payload_sweep.py)。

### tile listを複数フレーム使う条件

同じ960×540道路マスクを使い続けるケースについて、単純な画素チェック数をモデル化した。基準は毎フレーム全画面518,400画素をmask/gradient判定し、効果の重い計算は熱源の非ゼロ32,130画素だけで行う。tile list方式はmask変更時に一度全画面を走査し、毎フレームactive tile画素だけmask判定する。16px tile（画面の7.04%）では、2フレーム再利用時のmask/gradient判定画素数は基準1,036,800から591,360（57.0%）へ減るが、tile内画素は毎フレーム再判定し、効果計算は引き続き熱源mask画素に限定する。マスクを毎フレーム再構築するならscreen-wide scanが残り、tile内チェックが追加されるため、この代理指標は基準より6〜11%増える（16〜64px tile）。

これは画素訪問の下限モデルで、命令数や時間ではない。mask/gradient Load、atomic、barrier、counter clear、dispatch、cache locality、波面発散は重みづけしておらず、GPU損益分岐を示さない。効果maskが長く固定される場合にのみlist再利用を優先候補とし、更新頻度を含めたend-to-end GPU timestampで確認する。再生成コードは [`experiments/tile_cull_amortization_study.py`](../experiments/tile_cull_amortization_study.py)、全ケースは [`assets/tile-cull-amortization-study.json`](../assets/tile-cull-amortization-study.json)。

## 半解像度ノイズ場の空間・時間誤差

2×2低解像度レンダーターゲットの画素中心（元画像の画素インデックス座標で0.5, 2.5, …）にノイズ場を計算し、背景合成時に線形補間する案を調べた。960×540、procedural background、sample-road heat mask/depth、強度8px、スケール28px、深度影響65%、レンズ混合50%、60fps相当で効果時刻0〜2秒（121フレーム）。画像マスクを使うため、熱源幅スライダーは不適用。熱源のある画素・全時刻で、ノイズ由来の変位誤差は平均0.00226px、p95=0.00678px、p99=0.00955px、最大0.04473px。熱源かつ勾配非ゼロの境界ではp95=0.00700px、最大0.04473px。60fpsの隣接フレーム間に生じる追加変位誤差は熱源領域p95=0.000106px、最大0.000348px。

時刻1.2秒の最終画像では、全解像度場に対して144画素（0.0278%）が変わり、RGB MAE=0.000111/255、RMSE=0.01131/255、最大差3/255。Pythonの全解像度参照は同じ条件のChromiumレンダーと完全一致（差分0）した。視覚比較は [`assets/half-res-noise-render-comparison.png`](../assets/half-res-noise-render-comparison.png)、60fps時間誤差は [`assets/half-res-noise-temporal-study.png`](../assets/half-res-noise-temporal-study.png)、全数値は [`assets/half-res-noise-temporal-study.json`](../assets/half-res-noise-temporal-study.json)。再生成コードは [`experiments/noise_temporal_study.py`](../experiments/noise_temporal_study.py)（NumPy、Pillow、Matplotlibが必要）。入力画像は [`assets/sample-road-background.png`](../assets/sample-road-background.png)、深度とマスクは既存のsample-road画像。

この品質条件でも、全画面の半解像度パスは毎フレーム129,600点を計算し、参照Canvasがノイズを評価する非ゼロ熱源32,130画素の4.03倍となる。疎なマスクでは全画面半解像度化はむしろ計算点を増やす。熱源・勾配のROIとバイリニア補間の隣接点を含む最小半解像度格子は8,927点で、理想計数ならノイズ評価点を72.2%減らせる。ただしROI限定の追加パス、field書込/読込、GPU timestampは未実装・未計測。この手法は品質候補として残し、GPU実測までは本番採用を決めない。

### field解像度・ノイズ尺度・変位強度の固定時刻比較

最終画面を960×540に固定し、内部ノイズfieldを全解像度・1/2・1/3・1/4、ノイズ尺度12/28/50px、変位強度8/18pxに振った24条件を時刻1.2秒で比較した（背景・熱源マスク・深度は同じサンプル、深度影響65%、レンズ混合50%、linear-light）。場の解像度を下げるほど差は増え、尺度12px・強度18px・1/4解像度の厳しい条件でも、熱源画素内の変位誤差p95=0.0687px、最終画像MAE=0.000952/255、最大RGB差11/255だった。尺度28px・強度8pxでは、1/2場のp95=0.00710px・画像MAE=0.000111/255・最大3/255、1/4場は0.01234px・0.000210/255・最大4/255。

全画面field評価点は1/2解像度で129,600、1/3で57,600、1/4で32,400。比較元の解析ノイズは非ゼロ熱源32,130画素だけなので、全画面1/2と1/3では評価点が元より多く、1/4でようやく同程度になる。熱源ROIに限定した理想field点数は1/2=8,814、1/3=3,975、1/4=2,280だが、パス起動とfieldの書込・読込を含まない。

これは内部field解像度を変えたCPU画像シミュレーションで、最終canvas解像度を変えた試験ではない。24条件の全データは [`assets/noise-resolution-quality-sweep.json`](../assets/noise-resolution-quality-sweep.json)、誤差ヒートマップは [`assets/noise-resolution-quality-sweep.png`](../assets/noise-resolution-quality-sweep.png)、画像比較は [`assets/noise-resolution-render-comparison.png`](../assets/noise-resolution-render-comparison.png)、再生成コードは [`experiments/noise_resolution_quality_sweep.py`](../experiments/noise_resolution_quality_sweep.py)。GPU速度と時間ちらつきは未検証。

### 最終出力解像度とfield解像度の比較

最終出力を960×540、1280×720、1920×1080へ広げ、内部ノイズfieldを全解像度・1/2・1/4で比較した。時刻1.2秒、深度影響65%、レンズ混合50%、基準の強度8px・ノイズ尺度28px。入力の背景・熱源・深度画像はPillow bilinearで各解像度へ拡大した。画素固定条件はpx単位の強度とノイズ尺度を維持し、画面比率固定条件はそれらに加えて流れ座標とレンズゲインを高さ比で拡大する。各解像度のfield全解像度を基準にした固定時刻の画像誤差を測る。960×540ではPython参照がCanvasデモのPNGと完全一致した（差分0）。

| 出力 | 条件 | 1/2 field点数 / 変位p95 / 画像MAE | 1/4 field点数 / 変位p95 / 画像MAE |
| --- | --- | ---: | ---: |
| 960×540 | 画素固定 | 129,600 / 0.00710px / 0.000111 | 32,400 / 0.01234px / 0.000210 |
| 1280×720 | 画素固定 | 230,400 / 0.00608px / 0.000069 | 57,600 / 0.01059px / 0.000109 |
| 1920×1080 | 画素固定 | 518,400 / 0.00647px / 0.000040 | 129,600 / 0.00998px / 0.000065 |
| 960×540 | 画面比率固定 | 129,600 / 0.00710px / 0.000111 | 32,400 / 0.01234px / 0.000210 |
| 1280×720 | 画面比率固定 | 230,400 / 0.00959px / 0.000119 | 57,600 / 0.01485px / 0.000190 |
| 1920×1080 | 画面比率固定 | 518,400 / 0.01428px / 0.000109 | 129,600 / 0.01764px / 0.000134 |

画像MAEはRGB 0–255スケール。出力ごとの全解像度参照field評価数は熱源が有効な画素だけで960×540=32,130、1280×720=57,128、1920×1080=128,558。全画面の低解像度fieldは半解像度でも参照の約4倍の点を評価するため、この疎なマスクではfield低解像度化単独で計算点数が減るとは限らない。熱源範囲ROIに絞った理想field点数は半解像度で8,814 / 15,450 / 34,875、1/4で2,280 / 4,028 / 8,814だが、ROI境界処理、パス起動、書込/読込を含まず、GPU時間を示さない。高解像度側の画像誤差が小さくなる傾向は、拡大入力と8-bitマスクの補間を含むこの条件固有であり、一般化しない。ネイティブな高解像度入力、動きのある動画、GPU計測が次の検証課題。

全条件JSONは [`assets/output-resolution-study.json`](../assets/output-resolution-study.json)、グラフは [`assets/output-resolution-study.png`](../assets/output-resolution-study.png)、画像比較は [`assets/output-resolution-render-comparison.png`](../assets/output-resolution-render-comparison.png)、再生成コードは [`experiments/output_resolution_study.py`](../experiments/output_resolution_study.py)。このCPUシミュレーションの数値からGPU性能を推定せず、HLSLで同じ条件を実行できる環境で画像差とGPU timestampを比較する。

## 輪郭レンズ正規化の平方根を省ける条件

レンズ変位は $g/|g|\cdot\mathrm{saturate}(|g|k)$。$|g|k\le1$ ならこれは厳密に $gk$ なので、平方根と2成分の除算を避けられる。HLSLに `HEAT_HAZE_REFERENCE_LENS` で元式へ戻せる比較用コンパイル分岐を加えた。既定パスは二乗長を比較し、小勾配では `g * gain`、飽和する大勾配だけ `g * rsqrt(dot(g,g))` を使う。元の $|g|\le10^{-8}$ のゼロ扱いも二乗長で残している。

sample-road-heat-mask.png（960×540、中央差分、gain=36）では、熱源または勾配が有効な32,673画素中314画素（0.961%）だけが大勾配側のfallbackに入る。numpy float32比較の最大ベクトル成分差は `5.96e-8`（正規化変位単位）。最大強度18px・lens mix 100%へ換算しても最大変位差は約`1.1e-6px`。DXC `-O3` のDXILでは参照版が2つの勾配成分除算とsqrt、既定版がdotと条件分岐、fallback側のrsqrtへ変わった。DXILサイズは参照6128B、既定6216B（88B増）。条件分岐の波面発散とサイズ増加があるため、演算整理から実行時間の改善を断定できない。GPU timestampとD3D/Vulkan実画像の差は未計測。

再現コンパイル：

```sh
dxc -T ps_6_0 -E PSMain -O3 -Fo fast.dxil shaders/heat_haze.hlsl
dxc -T ps_6_0 -E PSMain -O3 -DHEAT_HAZE_REFERENCE_LENS=1 -Fo reference.dxil shaders/heat_haze.hlsl
```

DXILとVulkan 1.2 SPIR-Vの双方で頂点・既定ピクセル・参照ピクセルの生成に成功した。実機でfast/referenceを同一入力に当て、差分画像、branch efficiency、timestampを比べるまで既定式の本番採用は暫定とする。

## HLSL 第一候補

フルスクリーン三角形のピクセルシェーダーで背景を1回サンプルする構成から始める。参照実装を [`shaders/heat_haze.hlsl`](../shaders/heat_haze.hlsl) に追加し、同一ソースからDXILとVulkan SPIR-Vの頂点・ピクセルシェーダーをDXCでコンパイルした。コンパイラーは公式 `v1.10.2611` Linux x86_64 release。出力はworkspace内の無追跡 `.tools/` に置く。

| リソース | 用途 | 推奨形式の初期案 |
| --- | --- | --- |
| `t0` | 背景色 | `R8G8B8A8_UNORM_SRGB`（SRVでlinear-light読み込み） |
| `t1` | 熱源マスク | `R8_UNORM` または勾配を詰めた `R8G8B8A8_UNORM` |
| `t2` | 深度 | `R8_UNORM` |
| `s0` | 背景補間 | linear + clamp sampler |
| 定数 | 変位、時間、サイズ、強度 | `float4` / `uint4` 境界で16-byte整列 |

実装では`t3`に熱源マスクの中央差分勾配（RG、mask value/pixel）を受け、`b0`に3つの`float4`レーンを配置する。`HEAT_HAZE_VULKAN`定義でVulkanのbindingとフルスクリーン三角形のY向きを切り替える。ラスタライズ後のUVはテクセル中心で`(x+0.5)/W`なので、Canvasの整数画素indexでノイズと画面Y深度近似を評価するため`pixel=uv*OutputSize.xy-0.5`とする。色・マスクのTexture samplingには中心UVをそのまま使う。半解像度RTのサンプル中心を元画像座標で表すと0.5, 2.5, …となる。背景はsRGB SRVでサンプルし、出力をsRGB RTVにすることで補間時にlinearizeし、書き出し時にencodeする。熱源・深度は線形UNORM扱い。

再現コマンド（repo rootから）：

```sh
dxc -T vs_6_0 -E VSMain -Fo vs.dxil shaders/heat_haze.hlsl
dxc -T ps_6_0 -E PSMain -Fo ps.dxil shaders/heat_haze.hlsl
dxc -spirv -fspv-target-env=vulkan1.2 -DHEAT_HAZE_VULKAN=1 -T vs_6_0 -E VSMain -Fo vs.spv shaders/heat_haze.hlsl
dxc -spirv -fspv-target-env=vulkan1.2 -DHEAT_HAZE_VULKAN=1 -T ps_6_0 -E PSMain -Fo ps.spv shaders/heat_haze.hlsl
```

4コマンドはすべて成功した。これはDXIL/SPIR-V生成までの確認で、GPUでの描画、descriptor設定、sRGB RTVの見た目は未検証。Linux環境にはVulkan ICD/GPUがなく、D3D12も実行できない。CanvasとGPUの最終画像比較・timestamp計測はGPU実行環境を得てから行う。

変位はUVではなくpixel単位で評価し、最後に出力サイズで割ってUVへ移す。境界サンプルはclampし、強度ゼロ時には元画像をそのまま返す。DXCで同じHLSLからDXILとSPIR-Vを作り、Vulkanのdescriptor binding、UVのY向き、最終スワップチェーン画像まで比較する。D3D12とVulkanの差は画像のMAEと最大差で記録する。

ノイズやマスク勾配の事前計算は、最初のGPU版で全解像度の参照画像と比較してから追加する。低解像度化は出力半分サイズなど少数の段階に分け、輪郭誤差とGPU時間を併記する。

## CUDA を選ぶ条件

CUDA は、NVIDIA GPUのみでよいオフライン画像・動画生成、または既存CUDA処理との共有メモリ連携が要件になる場合に候補とする。リアルタイム表示で複数の描画APIを支える場合は、HLSL/DXCの方が最終合成まで同じGPU描画パスに載せやすい。CUDAを選ぶ場合も、色形式、深度・マスク値、ピクセル座標、境界サンプル規則をHLSL参照と共有する。

## 作業環境の制約

現在のLinux Cloud環境ではDXCをworkspace内に展開してコンパイルできるが、Vulkan ICD/GPUは見つからない。Vulkan loader共有ライブラリのみが存在し、ソフトウェアVulkan ICDも確認できなかった。HLSLの構文・DXIL/SPIR-V生成は確認済みで、実GPU描画は未実行。CPU Canvasの比較結果をGPU性能へ外挿せず、GPUが使える環境を用意してから実測する。

### Tile edge compile variants: 8 / 16 / 32 px

Cull/composite HLSL now uses the shared compile-time `HEAT_TILE_EDGE` define. DXC 1.10.2611 generated DXIL and Vulkan 1.2 SPIR-V for 8, 16, and 32 pixel square groups (12 binaries); all six DXIL binaries passed `dxv`. Full byte sizes and SHA-256 hashes are in [`assets/tile-edge-shader-variants.json`](../assets/tile-edge-shader-variants.json). Reproduce from the repository root:

```sh
for edge in 8 16 32; do
  dxc -DHEAT_TILE_EDGE=$edge -T cs_6_0 -E CSMain -O3 -Fo cull-e$edge.dxil shaders/heat_haze_tile_cull.hlsl
  dxc -spirv -fspv-target-env=vulkan1.2 -DHEAT_HAZE_VULKAN=1 -DHEAT_TILE_EDGE=$edge -T cs_6_0 -E CSMain -O3 -Fo cull-e$edge.spv shaders/heat_haze_tile_cull.hlsl
  dxc -DHEAT_TILE_EDGE=$edge -T cs_6_0 -E CSMain -O3 -Fo composite-e$edge.dxil shaders/heat_haze_tile_composite.hlsl
  dxc -spirv -fspv-target-env=vulkan1.2 -DHEAT_HAZE_VULKAN=1 -DHEAT_TILE_EDGE=$edge -T cs_6_0 -E CSMain -O3 -Fo composite-e$edge.spv shaders/heat_haze_tile_composite.hlsl
done
```

The 8/16/32 px DXIL sizes were 5,084/5,088/5,096 bytes for cull and 6,784/6,796/6,800 for composite. SPIR-V sizes were respectively 2,796 bytes for cull and 6,416 for composite at all three sizes. These small differences are compiler output size only and say nothing about GPU execution time. The 32×32 configuration uses 1,024 threads per group, the D3D compute limit; practical occupancy, Vulkan limits, register pressure, and device support need checking. Larger tiles can reduce group/list overhead while increasing extra covered pixels around thin or scattered masks. Smaller tiles do the reverse and may increase dispatch and atomic/list traffic. Since edge size also changes coverage, compare image parity and total pipeline timestamp, including cull/copy, on the target GPU before selecting a default. All tile cull and composite dispatch parameters must use the same define.

### 8/16/32 px tile-edge nominal payload model

既存の6形状×5寸法support/coverage集計から8/16/32pxを選び、fullscreen早期returnとcopy+cull+tile compositeの名目payload式を同じ960×540条件で再計算した。式はbaseline=`17*N+support`、cull build=`9*N+12*activeTiles`、毎フレーム=`8*N+9*tileCoverage+9*support`。mask listをKフレーム再利用する比は`(cullBuild/K+毎フレーム)/baseline`。全36形状/寸法組×6 reuse数のJSONは [`assets/tile-edge-payload-sweep.json`](../assets/tile-edge-payload-sweep.json)、図は [`assets/tile-edge-payload-sweep.png`](../assets/tile-edge-payload-sweep.png)、再生成コードは [`experiments/tile_edge_payload_sweep.py`](../experiments/tile_edge_payload_sweep.py)。

K=4の分散点比は8px 0.774、16px 0.939、32px 1.118。薄波はそれぞれ0.704/0.740/0.814。roadは0.670/0.671/0.681でほぼ同じ。小タイルはこの式では散在・細形状の過剰coverageを減らすが、active tile数・appendとdispatch件数を増やす。モデルにGPU cache、barrier/dispatch、occupancy、bandwidth、copy overlapを含めないので、速度の結論ではない。実機では同じmask・画質条件でcull/copy/composite全体のtimestampと画像差を測る。

### Active tile metadata encodings

The current cull shader atomically appends `uint2` coordinates. With a worst-case full-grid allocation at 960×540, resident list capacity is 65,284 B for 8px tiles, 16,324 B for 16px, and 4,084 B for 32px, independent of actual mask sparsity. Appending a row-major linear tile index halves this to 32,644/8,164/2,044 B; the consumer derives x/y by division and remainder. A dense bitset requires only 1,020/255/64 B, but it does not provide compact active dispatch arguments: the consumer must launch the full tile grid and test each bit, or another scan/compaction stage must be added.

The byte comparison only reports allocation and nominal metadata size. It excludes shader atomic cost, bit updates, full-grid bit tests, extra pass/scan, barriers, and group scheduling. The bitset does not automatically mean fewer composite groups. Results cover six mask shapes but resident capacity is determined by grid dimensions, so shape affects active count rather than worst-case reservation. A compile-only `HEAT_TILE_LIST_LINEAR_INDEX` variant is now implemented in both HLSL passes. For 960×540, the list allocation halves by 32,640/8,160/2,040 B at 8/16/32px tiles. DXIL binary delta (linear minus `uint2`) was cull -8/-20/-12 B and composite -40/-52/-56 B; SPIR-V delta was +80 B for cull and +112 B for composite at all three edges. SPIR-V grows because the consumer derives coordinates with quotient/remainder; output size is not runtime cost. DXIL validation and Vulkan 1.2 SPIR-V compilation succeeded, but no device execution or GPU timing was available. The host must set the same mode macro on both shaders and bind a 4-byte `uint` structured-buffer stride. Full artifact/compiler report: [`assets/tile-linear-index-shader-study.json`](../assets/tile-linear-index-shader-study.json), [`assets/tile-linear-index-shader-study.png`](../assets/tile-linear-index-shader-study.png), [`experiments/tile_linear_index_shader_study.py`](../experiments/tile_linear_index_shader_study.py); variants are under [`assets/tile-linear-index-variants`](../assets/tile-linear-index-variants). Earlier metadata model artifacts are [`assets/tile-metadata-encoding-study.json`](../assets/tile-metadata-encoding-study.json), [`assets/tile-metadata-encoding-study.png`](../assets/tile-metadata-encoding-study.png), [`experiments/tile_metadata_encoding_study.py`](../experiments/tile_metadata_encoding_study.py).

### Tile dispatch, tail pixels, and list capacity contract

A CPU geometry check covered every width and height from 1 through 129 for 8/16/32px edges, with support points at all corners and center: 49,923 edge/dimension cases passed when cull dispatch used `ceil(width/edge) × ceil(height/edge)`, the list capacity was at least that group count, and composite used the same edge. A deliberately mismatched cull/composite edge failed support coverage in all 18 tested edge-pair cases; for example, a 17×17 output with an 8px cull grid and 16px composite interpretation loses the bottom-right point. Results are in [`assets/tile-dispatch-contract-study.json`](../assets/tile-dispatch-contract-study.json) and regenerated by [`experiments/tile_dispatch_contract_study.py`](../experiments/tile_dispatch_contract_study.py).

The required list upper bound is `ceil(width / edge) * ceil(height / edge)` `uint2` coordinates. Round dispatch dimensions up; shader bounds checks reject threads outside the output image. Initialize the 12-byte indirect args to `{0,1,1}` before cull. Compile cull and composite with the same `HEAT_TILE_EDGE`, use the same output dimensions, and rebuild the list if either changes. The CPU study verifies indexing geometry only; it does not execute HLSL atomics or validate API barriers, UAV ordering, resource layouts, or indirect dispatch on hardware.

### 深度weightと2.5Dレンダーの見た目

960×540、同じroad背景/heat mask、strength 18px、noise scale 28px、time 1.2s、lens mix 50%で、深度weight 0/35/65/100%を比較した。入力はsample-road-depth画像とscreen-Y fallbackの2通り。weight 65%時、mask support上の変位平均はweight 0の3.624pxから3.167pxへ、p95は10.414pxから9.822pxへ低下。depth imageのweight 65%レンダーはweight 0に対して11,668画素（2.251%）が変わり、RGB MAE=0.0468 code/255、最大差130 codeだった。最大変位は15.012pxから14.987pxとほぼ同じで、100%でも14.973px。輪郭勾配を正規化するlens項がdepth scaleの影響を相殺する場所があるため、最大値だけで減衰を評価できない。全8レンダーは [`assets/depth-weight-render-study.png`](../assets/depth-weight-render-study.png)、数値JSONは [`assets/depth-weight-render-study.json`](../assets/depth-weight-render-study.json)、再生成コードは [`experiments/depth_weight_render_study.py`](../experiments/depth_weight_render_study.py)。

深度weightはmask値と勾配を減衰させて見た目を制御するが、support検査を早期return/タイルcull前に行う現在の構成では、正の値が残る画素集合を減らさず、shader pixel数削減にはならない。深度画像は実測geometryでなく手続きscene用のgrayscale map。画像difference maxはedge/道路標示など高コントラスト箇所のsRGB code差で、GPU実測や知覚品質スコアではない。実時間、depth format精度、実写向け調整は未評価。


### 熱揺らぎの成分別レンダーシート

同じ道路scene・960×540・t=1.2s・strength 18px・scale 28px・depth 65%・lens gain 36で、元画像、noise-only、contour-lens-only、50:50合成を並べた。さらに同じ入力でdepth weight 0%と65%を横並びにした6枚シートを出力した。注釈付き [`assets/heat-haze-component-render-sheet.png`](../assets/heat-haze-component-render-sheet.png)、変位/画素変化JSON [`assets/heat-haze-component-render-sheet.json`](../assets/heat-haze-component-render-sheet.json)、再生成 [`experiments/heat_haze_component_render_sheet.py`](../experiments/heat_haze_component_render_sheet.py)。

support上の平均変位はnoise-only 2.070px、lens-only 5.484px、50:50合成3.167px。これは同一フレームの見た目と値を整理するもので、知覚評価やGPU速度の根拠ではない。

### 熱源gradientの格納精度と読み出し案

R8 heat maskから中央差分したRG32Fを参照とし、RG16F、RG8_SNORM、composite内で隣接R8 maskから直接再計算する4案を、roadなど6 mask×強度8/18pxで比較した。全36条件の差分JSONは [`assets/gradient-storage-quality-study.json`](../assets/gradient-storage-quality-study.json)、誤差グラフは [`assets/gradient-storage-quality-study.png`](../assets/gradient-storage-quality-study.png)、road/thin-wavesの画像は [`assets/gradient-storage-render-comparison.png`](../assets/gradient-storage-render-comparison.png)、再生成scriptは [`experiments/gradient_storage_quality_study.py`](../experiments/gradient_storage_quality_study.py)。

RG16Fは2 channelで8→4 B/pixelとなり、全条件で変位誤差最大0.0024px、最終画像最大差1/255、最大RGB MAE 0.0000135 code。RG8_SNORMは2 B/pixelだが、road/18pxで変位誤差平均0.643px・p95=1.232px・最大1.591px、画像MAE 0.0405 code、最大差158/255となり、8-bit mask由来の小さなgradientが量子化でゼロ化され得る。直接計算はCPUでRG32Fと36条件すべて画素一致し、gradient textureをなくせる一方、各pixelで隣接R8を最大4回loadする。HLSL cull/compositeに`HEAT_HAZE_DERIVE_GRADIENT=1` variantを実装し、DXIL/SPIR-Vを生成、DXIL validatorも通した。byte/hashは [`assets/gradient-storage-shader-validation.json`](../assets/gradient-storage-shader-validation.json)。

名目loadだけなら直接計算は4 B/pixelのneighbor R8 load（cacheなし仮定）対RG32F gradient 8 B/pixelを置換し得るが、load instruction数、cache reuse、cull+composite両段での再参照、gradient precompute costは除外している。RG16Fが安全な圧縮候補、直接計算はGPU A/B候補、RG8_SNORMは現mask/gradient scaleでは画質リスクが高い。実GPUではimage parityとcull/composite全体 timestampを比較するまで速度を選べない。

### 低解像度maskで勾配を計算する順序

960×540の同じ背景・深度・6種類maskで、入力maskをbilinearで1/2・1/4・1/8に縮小し、heatとgradientを再構成した時刻1.2sの画像をfull-resolution参照と比べた。比較は (A) heat maskを縮小してから低解像度格子で中央差分し、勾配を出力pixel単位へ換算して拡大する方法と、(B) 元解像度で勾配を求めてheatとgradientを別々に縮小・拡大する方法。座標はpixel center整列、境界はclamp、CPU float32。

道路maskでは1/8でも熱源の0.5 threshold境界IoU=0.994、最大境界距離2px、出力RGB MAE=0.0212/255 (A) / 0.0188/255 (B)だった。これに対し、幅7pxの細波は1/4でIoU=0.849、最大境界ずれ2px、RGB MAE=0.683/0.466/255、1/8でIoU=0.550、最大境界ずれ7.21px、MAE=0.967/0.561/255へ悪化した。supportの細さと形で縮小可能な率が変わり、roadの結果を細線maskへ一般化できない。

Bはこの固定画像条件の多くで最終RGB MAEが小さかったが、変位p95はA/Bの勝敗が形状・縮尺によって入れ替わった。低解像度での微分は格子間隔で割って出力pixel単位に戻す必要があり、勾配をheatと同じ「値」として単純に縮小すると単位を取り違える。また熱源境界は縮小マスクだけで変わるため、勾配の順序だけでは失われた細部を復元できない。実装時はheat supportの保持率、輪郭距離、変位誤差、最終画像差を一緒に比較する。

名目ではR8 heat+RG32F gradientのfield storageは縮小率rで画面当たり9/(r²) bytes/pixel相当になり、1/4幅・高さなら全画面field容量が1/16となる。ただしreconstruction filter・追加pass・境界品質・GPU時間を含まない。低解像度maskはこの試験ではfloat32で補間しており、実際のR8への量子化差も未評価。全条件JSON/図/render sheetと再現scriptは [`assets/gradient-resampling-order-study.json`](../assets/gradient-resampling-order-study.json)、[`assets/gradient-resampling-order-study.png`](../assets/gradient-resampling-order-study.png)、[`assets/gradient-resampling-render-comparison.png`](../assets/gradient-resampling-render-comparison.png)、[`experiments/gradient_resampling_order_study.py`](../experiments/gradient_resampling_order_study.py)。GPUのformat/filter精度とtimestampは未計測。

### 動くmaskの低解像度fieldで時間誤差を測る

前節の固定mask比較を時間方向へ広げた。road、thin waves、dispersed dotsを960×540で、x=18px/s・y=5px/s（60fpsで0.30/0.083px per frame）の一定速度でサブピクセル移動し、0.5秒・31 frameを追った。各frameで動くfull-resolution heat/gradientを参照とし、1/2・1/4・1/8 texture pathを二方式で評価した。Aは縮小heatを縮小座標で移動してから勾配を再計算、Bは元解像度の勾配をheatとは別に縮小して同じ移動を与える。両方とも出力寸法へ再構成し、noise time・strength 8px・scale 28pxは参照と同じにした。

roadのB/1⁄8は、frame-wise displacement errorの各frame内のpixel誤差p95をframe間でもp95集計した値が0.269px、frame-increment residualのframe別p95が0.091px、中央frameのRGB MAE=0.0054/255。thin wavesではB/1⁄2でも同じ指標が4.03px/3.99px、1⁄8では7.93px/4.00pxとなった。dispersed dotsのB/1⁄8は6.90px/4.03px。従って前節のroad固定画面精度だけから、動く細線/点群の低解像度化を決められない。derive-before-reduceは中央画像MAEを下げるケースが多い一方、変位誤差を一律に改善しなかった。

Temporal increment residualは、隣り合うframe間のcandidate変位増分からreference変位増分を引いた誤差であり、知覚ちらつき評価ではない。条件は単一背景/深度と診断用合成mask、CPU float32、mask縮小後にR8へ量子化なし。Mid-frame render sheet、全frame指標JSON、再生成scriptは [`assets/moving-mask-temporal-render-comparison.png`](../assets/moving-mask-temporal-render-comparison.png)、[`assets/moving-mask-temporal-resolution-study.png`](../assets/moving-mask-temporal-resolution-study.png)、[`assets/moving-mask-temporal-resolution-study.json`](../assets/moving-mask-temporal-resolution-study.json)、[`experiments/moving_mask_temporal_resolution_study.py`](../experiments/moving_mask_temporal_resolution_study.py)。GPU timestamp、実機filtering、主観的ちらつき判定は未検証。

### 縮小heat textureのR8 UNORM量子化影響

前項の動くmask時間系列を、縮小heat textureをfloat32保持する条件と、縮小時にnearest 8-bit codeへ一度丸めてR8 UNORMへ保存する条件で対にした。各frameのsubpixel移動後はfloat bilinear filter値として扱い、gradientはfloat32のままにした。3 mask×3縮小率×2勾配計算順、同じ31 frameを比較した。

今回の全条件でR8量子化による追加差は小さかった。最大の変位error frame-wise p95差はroad/1⁄2の+0.0133px、temporal increment p95差は+0.000644px、中央frame画像MAE差は+0.000222 code/255。thin wavesとdispersed dotsはfloat32条件との差がほぼ0だった。この二つのmaskは主に0/1値で構成され、R8への保存で値が変わりにくい。一方、これはheat textureの量子化だけの結果で、gradientをRG8へ詰める精度とは別問題である。縮小率とmask supportがもたらす画質差は依然として大きい。

R8は縮小heatのbase textureを一度だけquantizeし、移動時のbilinear sample後はfloatとして扱う。毎frame R8へ書き戻す方式、mipmap生成、実GPU sampler精度は試していない。全paired deltaと再生成できる図・JSON・scriptは [`assets/moving-mask-r8-quantization-study.png`](../assets/moving-mask-r8-quantization-study.png)、[`assets/moving-mask-temporal-resolution-study.json`](../assets/moving-mask-temporal-resolution-study.json)、[`experiments/moving_mask_temporal_resolution_study.py`](../experiments/moving_mask_temporal_resolution_study.py)。実機性能は未計測。

### Gradient storageの再利用損益モデル

gradient fieldを毎mask更新時に作る費用、cull full-screen scan、composite active-tile coverage上のmask/gradient判定を足し、6 mask×8/16/32px tile×1/2/4/8/16/60 frame reuseを比較した。中央差分buildはR8 maskを5 logical byte load/pixel、field writeを形式サイズ（RG32F=8、RG16F=4、RG8_SNORM=2 B/pixel）と仮定。cullはstored形式でheat 1B+gradient形式、directはcenter heat 1B+4隣接R8 load。compositeにも同じpixel当たり読込みをactive tile coverage分だけ計上する。全variant JSONは [`assets/gradient-storage-amortization-study.json`](../assets/gradient-storage-amortization-study.json)、図は [`assets/gradient-storage-amortization-study.png`](../assets/gradient-storage-amortization-study.png)、再生成は [`experiments/gradient_storage_amortization_study.py`](../experiments/gradient_storage_amortization_study.py)。

例として16px tile road・K=4のnominal payloadはRG32F/RG16F/RG8_SNORM/direct R8で3.18/2.00/1.41/0.83 MB/frame。薄波・16px・K=16では1.64/0.97/0.63/0.68 MB/frame。散在点・16px・K=16では3.32/1.90/1.19/1.61 MB/frame。直接算出はfield buildを省き、stored gradient fetchより4近傍byte loadが少ないという式の結果で、多くの条件で最小となる。一方、mask reuse 60回のroad/8pxではRG8_SNORM 0.19 vs direct 0.22 MB/frameで逆転し、sparse coverageと高再利用なら圧縮field fetchがnominal payloadを下げ得る。しかしRG8_SNORMは前項の画像差が大きく、採用の根拠にはできない。RG16F/directはpixel load payloadだけで比べず、実行ALU、texture issue、cache、register occupancyをGPUで測る。

これはlogical format/load byte modelで、DRAM transferやGPU速度を示さない。maskが固定ならgradient fieldを他passと共有するなどbuild費の割当が変わる。CPU studyの画像一致とshader compile validationはあるが、各formatのdevice support、actual HLSL output parity、end-to-end timestampは未検証。

### Direct-gradient DXIL static callsites

DXC 1.10.2611 `-O3` assembly callsite count for precomputed→direct gradient was cull `TextureLoad` 2→5 and composite 3→6. Composite includes the depth-map `TextureLoad`, so the relative increase is the four-neighbor mask method replacing one gradient read. `SampleLevel` and `TextureStore` remained 1 each; cull `AtomicBinOp` remained 1, with two group barriers in both paths. DXIL sizes were cull 5,088→5,040 B and composite 6,796→6,736 B; smaller binary size does not mean fewer runtime texture operations. Exact operation counts, hashes, and commands are in [`assets/dxil-gradient-opcode-study.json`](../assets/dxil-gradient-opcode-study.json); reproduce with [`experiments/dxil_gradient_opcode_study.py`](../experiments/dxil_gradient_opcode_study.py).

These are static compiler callsites: they do not represent executed operations per pixel, because the branch structure, thread bounds, and masks gate execution. The count suggests direct mode trades an 8-byte gradient fetch for four neighboring 1-byte mask fetches, but may raise texture issue count and address arithmetic. Cache, dynamic branch behavior, GPU lowering, timing, and occupancy remain unknown; compare timestamps and counters on target hardware.

### RG8_UNORM gradientをゼロ中心で量子化する

前項のRG8_SNORMはgradient [-1,1]全域へ8bitを割り当てるため、実値域[-0.5,0.5]には粗い。UNORMに単純に0.5を足して保存しdecodeで0.5を引く案は、code 128が0.00196へ戻ってゼロバイアスを生じ、画像MAEを最大0.631 codeまで悪化させた。これを負の結果として含め、`q=clamp(round(g*255)+128,0,255)`、`gDecoded=(q-128)/255`とし、code 128を厳密なゼロにする方式を比較した。

6 mask×2強度の36条件で、ゼロ中心RG8_UNORMはSNORMより改善したが、全条件で変位誤差最大0.797px、画像最大MAE 0.02744 code、画素変化率最大1.832%、最大差94/255。road/18pxでは平均変位誤差0.337px、p95=0.737px。RG16Fは最大変位誤差0.0024px、画像最大差1 codeなので、4 B/pixelのRG16Fが現在の精度候補として安全。結果JSON/比較PNGは既存 [`gradient-storage-quality-study.json`](../assets/gradient-storage-quality-study.json) と [`gradient-storage-quality-study.png`](../assets/gradient-storage-quality-study.png)。

HLSLには`HEAT_HAZE_GRADIENT_UNORM_BIASED=1`でdecodeするcull/composite variantを追加し、DXIL/SPIR-V生成・DXIL validationを確認した。記録は [`assets/gradient-storage-shader-validation.json`](../assets/gradient-storage-shader-validation.json)。入力SRVはR8G8_UNORMで、decodeは`sample - 128/255`。端点表現はわずかに非対称。GPU format support、実画像出力、runtimeは未測定で、RG8_UNORMの実機採用は保留する。

### shared-memory haloからgradientを計算する

direct R8 pathの隣接texture loadをgroup内で再利用する案をcull/composite HLSLに`HEAT_HAZE_SHARED_GRADIENT=1`として実装した。各groupが1px halo付き`(edge+2)²`個のheat値をR8 textureからgroupshared floatへロードし、barrier後に各threadが4近傍から中央差分を計算する。CPU geometry checkはedge 8/16/32px、幅と高さ1〜129から端点・tile境界を含む17値ずつを選んだ867条件すべてでreferenceとbit-exact一致。960×540の6 maskも3 edge全てで一致した。結果は [`assets/shared-gradient-tile-study.json`](../assets/shared-gradient-tile-study.json)、計算図 [`assets/shared-gradient-tile-model.png`](../assets/shared-gradient-tile-model.png)、再生成・DXC build script [`experiments/shared_gradient_tile_study.py`](../experiments/shared_gradient_tile_study.py)。

shared pathの論理R8 global loadsはcull全画面でdirect 5-load pathの31.5%/25.5%/22.7%（edge 8/16/32）。compositeはactive tileのhalo重複と端数pad込みで形状依存し、この6 maskではおよそ22.5〜31.8%。その代わりgroupshared floatはgroupあたり400/1,296/4,624 bytes（8/16/32 edge）。cullのgroup barrierは2→3、compositeは0→1となる。DXC 1.10.2611で3 edge×2 shaderのDXIL/SPIR-V計12本を生成しDXIL validator通過。sizes/hashesはJSON内に記録。32pxは1,024 thread/group上限条件も同時に持つ。

load数削減だけで速いとは判断できない。共有memory read、barrier latency、loop predicates、address arithmetic、occupancy、cacheのdirect R8再利用を含めない論理モデルだからである。GPUで同じ入力/画像を比較し、cull+composite全体timestamp、必要ならtexture/global load counterとoccupancyを取る。

### cullでgradientを算出せずsupportだけ判定する

cull prepassはgradient値をcompositeへ渡さず、active tile判定に`gradient != 0`だけを使う。R8 UNORM maskの同じ正規化値同士を比較するため、中央差分のゼロ判定は`right == left && down == up`と等価であり、浮動小数差分値そのものを作らずにsupportを判定できる。shared tile pathをこのpredicateへ変え、幅/高さ1〜129から選んだ867寸法/edgeケース、実mask6種×edge3でgradientおよびsupportをCPU一致させた。

DXIL edge16の静的callsite比較では、旧shared cullの`fsub` 2・`fmul` 2が0・0となり、`fcmp`は3のまま。DXILは5,360→5,340 bytes。textureLoad callsiteは1で同数。これは静的命令列とバイナリサイズで、実GPU時間の測定ではない。再現できるよう旧ソースcommitとcountsを [`assets/shared-gradient-tile-study.json`](../assets/shared-gradient-tile-study.json) に記録し、[study script](../experiments/shared_gradient_tile_study.py)で現版をコンパイルして計測する。

### 周期sin近似の品質と静的shader出力

noise位相に使う4つの`sin`を、range reductionと縮約区間[-π/2,π/2]で最大誤差最小化した奇数7次/9次多項式へ置き換えた。float32で角度[-64,64]の1,000,001点を比較し、最大sin誤差は7次3.19e-6、9次2.66e-6。960×540のroad scene 6スケール/強度で、2秒・60fpsの121フレームを参照sinと比較。最大変位誤差は7次0.0000184px、9次0.0000105px、最大フレーム間誤差はそれぞれ0.0000115pxと0.00000954px。t=1.2sの最終8-bit画像では7次は最大3画素、9次は最大2画素だけ1 code変化した。前版のTaylor係数に対して7次版のworst image MAEは1.35e-5から1.93e-6へ下がった。図は [`assets/sine-approximation-render-comparison.png`](../assets/sine-approximation-render-comparison.png) と [`assets/sine-approximation-temporal-study.png`](../assets/sine-approximation-temporal-study.png)、全条件とfit係数のJSONは [`assets/sine-approximation-study.json`](../assets/sine-approximation-study.json)、再現scriptは [`experiments/sine_approximation_study.py`](../experiments/sine_approximation_study.py)。

HLSL macro `HEAT_HAZE_FAST_SIN_DEGREE=0/7/9` を追加し、各variantのDXIL/SPIR-Vを生成してDXIL validationした。静的IRでは4 sin callsiteをなくせたが、現係数のDXIL sizeはexact 6,796B、7次7,256B、9次7,288B、SPIR-Vもexact 6,416Bに対し7次8,400B、9次8,560Bへ増加。従ってsin命令削減はruntime高速化を示さず、range reductionのfloor/absと多項式ALUが増える。動的精度・全adapterのshader loweringとGPU時間は未測定。実機timestamp/counter比較まで採用判断を保留する。

位相引数だけの追加ストレス検査では[-10,000,10,000] radiansの100万点でも最大誤差0.000756だったが、[-1,000,000,1,000,000]では7次・9次とも最大0.0588まで増えた。浮動小数の`x - 2π floor(x/2π)`で先に大きな商を作るため、float32のrange reduction精度が失われる。現在のeffect設定位相の通常範囲を想定外に超える場合はこの近似を使わず、bounded phaseを行うか正確な`sin`へ戻す。再現scriptはnormal/wide/extreme各100万点をJSONへ出す。

### 熱重み付き上昇流と一様上昇流

現在のnoise座標は`flowY=time*34*heat`で、熱マスク強度に応じて位相速度も変わる。これをマスク内一様な`flowY=time*34`と比較した。roadの2秒/60fps、3 noise scale×2強度では両者の変位差p95は0.385〜1.174px、フレーム間差分のp95は0.0082〜0.0260px。6形状×3 scale×2強度のt=1.2s最終画像では、最大7,567画素が変わり、最大RGB MAEは0.0124 code/255。差は小さいが、数値だけで自然さを決めずレンダーシートを確認する。図は [`assets/updraft-velocity-render-comparison.png`](../assets/updraft-velocity-render-comparison.png)、全条件とshader build情報は [`assets/updraft-velocity-study.json`](../assets/updraft-velocity-study.json)、再現scriptは [`experiments/updraft_velocity_study.py`](../experiments/updraft_velocity_study.py)。

一様版はHLSLのflow座標式から熱mask乗算1つを外し、DXIL size 6,796→6,792B、SPIR-V 6,416→6,396Bとなった。ただしDXIL静的intrinsic callsite数は同じで、binary sizeもGPU速度の代理値ではない。uniform pathは熱量が弱い場所でもmask内の位相速度を保つため、熱勾配と流れの結び付きが弱くなる。性能採用はGPU timestamp/counter、見た目採用は連続動画と対象sceneで判断する。

### 短い熱揺らぎループの時間位相

ノイズ、上昇流、横揺れに同じ周期時間`τ = T/(2π) * sin(2πt/T)`を渡すloop variantを追加した。時間写像は周期端で0に戻り、端点速度も一致する。road、60fps、noise scale 12/28/50pxで2/4/8秒周期を評価。全9条件のperiodic displacement closureは0px（CPU式で端点を明示0化）、端部フレーム速度差p95は最大0.00136px。通常の線形時間をループカットしたときの端点変位差p95は3.89〜11.41px。周期映像1フレーム当たりの変位差p95はおよそ0.064〜0.100px。図は [`assets/periodic-time-loop-render-comparison.png`](../assets/periodic-time-loop-render-comparison.png)、period sweep図は [`assets/periodic-time-loop-seam-study.png`](../assets/periodic-time-loop-seam-study.png)、全条件JSONと再現scriptは [`assets/periodic-time-loop-study.json`](../assets/periodic-time-loop-study.json) と [`experiments/periodic_time_loop_study.py`](../experiments/periodic_time_loop_study.py)。

HLSL `HEAT_HAZE_PERIODIC_TIME=1` variantは`frac(time/T)`で端点位相を揃え、noise用時間とflowに同じ写像を使う。DXIL validationは通過したが、DXIL sizeは6,796→6,832B、SPIR-Vは6,416→6,520B、静的Sin callsiteは4→5へ増えた。GPU速度は未測定。写像は周期半ばに時間方向が反転するため、連続的な一方向対流用ではなく、短尺loop向けの見た目選択肢。2秒周期のt=2s出力はt=0sと8-bitで完全一致し、同時刻のlinear時間画像とは最大184 code差があった。実機、実写背景、知覚品質評価は未実施。

### 画面端でsource UVがclampされる頻度

現行shaderは変位後UVを`saturate`しLinearClamp sampleする。6 heat morphologyで強度18/32/64pxを比較したところ、source UVが画面外へ出るactive pixelは各maskごとで最大0.66%/1.12%/5.25%。road maskではそれぞれ140/168/257 pixelで、18px強度時のactive範囲の0.43%だけだった。従って通常条件では大半のsupportが画面端へ届かず、全画面fade overheadを足す利点は小さい。最終画像・境界16px band指標は [`assets/uv-boundary-study.json`](../assets/uv-boundary-study.json)、強度64pxの端部cropは [`assets/uv-boundary-render-comparison.png`](../assets/uv-boundary-render-comparison.png)、再生成とDXIL/SPIR-V compileは [`experiments/uv_boundary_study.py`](../experiments/uv_boundary_study.py)。

候補は画面端で変位を0へfadeするmodeと、範囲外sampleだけ変位を0へ戻すmode。edge bandのinputからの最大MAEはclamp 0.978、fade 0.913、fallback 0.816 RGB codeで、改善は小さい。fallbackはthresholdで効果が切れるため動きによるpopの可能性がある。DXIL/SPIR-Vサイズはclamp 6,796/6,416B、fade 6,960/6,772B、fallback 6,860/6,648B。全variantのDXIL validationは通過したが、GPU性能は未測定。境界保護が必要な実写素材に限ってfadeを画質比較し、通常screen-space用途は現行clampを基準とする。

### noise-field解像度とprocedural周波数上限

既存noise式の`max(0.45, Motion.z/28)` floorは、3px noise scaleでもcarrierの最短波長をおよそ64.5pxに制限する。960×540、road mask、60fps/0.5sで1/2〜1/16解像度の変位fieldをfull-resolution referenceと比較すると、scale3のactive mask内frame-wise displacement error p95は1/4で0.062px、1/8で0.254px、1/16で0.840px。core mask (heat>0.8) の誤差は1/16でもp95 1.81pxで、残差は主にheat mask境界の低解像度化・bilinear reconstruction由来。analytic carrier周波数はfactor16でもNyquist内（約4 samples/cycle）。

floorを0.1へ下げた場合、scale3で最短波長は約15.6pxまで縮み、factor8/16でcarrier Nyquistを超える。factor8/16のactive error p95は2.54/4.81px、core error p95は4.40/8.13px、frame-delta error p95は0.0242/0.0700pxへ増えた。scale12以上は入力scale自体が0.1より上なので両floorがほぼ同条件。出力は [`assets/noise-frequency-alias-render-comparison.png`](../assets/noise-frequency-alias-render-comparison.png)、時間誤差plot [`assets/noise-frequency-alias-temporal-study.png`](../assets/noise-frequency-alias-temporal-study.png)、Nyquist/全数値 [`assets/noise-frequency-alias-study.json`](../assets/noise-frequency-alias-study.json)、再現script [`experiments/noise_frequency_alias_study.py`](../experiments/noise_frequency_alias_study.py)。

この結果は周波数を守ればfield解像度を1/16まで下げてよいという意味ではない。mask境界・深度・upscale filterも誤差を出し、16px cellはroad edgeをかなりぼかす。低noise scale入力を許す場合は0.45 floorを保ち、周波数を落とすならmask boundaryを別に保持またはfull-resで合成する候補を検討する。DXIL validatorは両floor compileで通過したがbinary/callsiteは同値、GPU時間は未測定。

### noise成分別の画質とsin callsite

noiseの3横成分（重み1/0.55/0.27）と縦成分を個別に切り、full 3横+縦版と比較した。road/28px scale/18px strength/t=0.25sで縦成分だけ除くvariantは、出力RGB MAE 0.01297 code、3,407 pixelに差が出た。2横+縦ではMAE 0.01234 code、6,697 pixelが変化し、3横を保つ方がfull構造に近かった。0.5秒60fpsの変位誤差frame-p95は3横/縦なしで0.540px、frame-delta誤差p95 0.0264px。noise amplitudeは再正規化していないため、項を落とした分だけ総エネルギーも変わる。全マスクrenderと条件別JSONは [`assets/noise-component-ablation-render-comparison.png`](../assets/noise-component-ablation-render-comparison.png)、[`assets/noise-component-ablation-temporal-study.png`](../assets/noise-component-ablation-temporal-study.png)、[`assets/noise-component-ablation-study.json`](../assets/noise-component-ablation-study.json)、再現script [`experiments/noise_component_ablation_study.py`](../experiments/noise_component_ablation_study.py)。

HLSL macro `HEAT_HAZE_NOISE_OCTAVES`/`HEAT_HAZE_VERTICAL_WAVE`によりvariantを作り、全DXIL validationを通過。fullは4 Sin callsite、DXIL 6,796B / SPIR-V 6,416B。3横・縦なしは3 callsite、DXIL 6,704B / SPIR-V 6,212B（-92/-204B）。これは最適化候補であって実時間短縮の証拠ではない。0.5秒の動きをrenderして自然さを確認し、GPU timestampと実写背景評価をしてから採用する。

### tile cullで微小heat supportを省く場合

`HEAT_HAZE_CULL_MIN_CODE`を0〜8 codeへ振り、heat値と各gradient componentの両方に閾値を掛けた。zero thresholdは既存のexact predicateにcompileされ、6 mask×3 tile edgeすべてでfull renderとbit-exact parity。road maskではthreshold 1/255でactive tile数が8px edge 554→490（-11.6%）、16px 146→137（-6.2%）、32px 46→42（-8.7%）。他の5形状はどのedgeでもtile数変化なし。省けたroad pixelsの画像差は最大1 RGB code、changed pixelはそれぞれ462/82/62、MAEは0.000499/0.0000720/0.0000489 code。missed supportはedge8で2,154px（supportの6.59%）、edge16で597px（1.83%）、edge32で457px（1.40%）で、淡いmaskの裾を省いている。

Coverage/threshold sheetは [`assets/tile-cull-threshold-coverage.png`](../assets/tile-cull-threshold-coverage.png)、tile数plotは [`assets/tile-cull-threshold-sweep.png`](../assets/tile-cull-threshold-sweep.png)、全条件とparityは [`assets/tile-cull-threshold-study.json`](../assets/tile-cull-threshold-study.json)、再現/compile scriptは [`experiments/tile_cull_threshold_study.py`](../experiments/tile_cull_threshold_study.py)。threshold 1はcull DXIL 5,340→5,464B、SPIR-V 3,796→3,940Bとなり、6 variant全てDXIL validation通過。active tile append件数削減は上流cullの数で、全frame runtime節約量ではない。Atomic contentionとindirect dispatchが減る可能性と、threshold compare ALUが増える費用をtarget GPUで測る必要がある。

画像差を厳密に0にする運用ではthreshold 0を維持する。threshold1/255は道路maskの半透明tailを一部落としても許され、tile dispatchが支配的な場合だけ画質/速度tradeoffの候補とする。他maskでsavingsが確認できないため、global defaultにはしない。

### heatに応じた上昇流速度profile

`flowY=time*34*heat`、`time*34*smoothstep(heat)`、マスク内一様`time*34`を比較した。smoothstep版はroad/18px strength/t=1.2sでMAE 0.00192 code、1,774 pixelに差が出た。0.5s/60fpsの変位誤差p95 0.0428px、frame-delta p95 0.00278pxと小さく、二値thin-wave maskではrawと画像完全一致。だが局所flow weight勾配p95はroadで0.0275→0.0374に増え、変位空間勾配p95もedge 0.490→0.491pxと改善なし。滑らかなprofileに置き換えるだけでは測定上の境界smoothingにならない負の結果。uniform版はroad画像MAE 0.0124 code、frame-delta p95 0.0162pxでflowとの熱結び付きが大きく変わる。

3 profile×road/thin-waveのrender sheet [`assets/updraft-profile-render-comparison.png`](../assets/updraft-profile-render-comparison.png)、時間差plot [`assets/updraft-profile-temporal-study.png`](../assets/updraft-profile-temporal-study.png)、全数値・spatial gradient [`assets/updraft-profile-study.json`](../assets/updraft-profile-study.json)、再現/compile script [`experiments/updraft_profile_study.py`](../experiments/updraft_profile_study.py)。DXIL validationは全variant通過。smoothstep adds 32B DXIL / 112B SPIR-VでSin callsiteは同じ。runtime性能は未測定で、現段階ではraw heat profileを維持する。

### 実GPU計測の実行条件

次段階ではCPU wall timeやDXIL/SPIR-V binary sizeで順位を付けず、adapter上のGPU timestampでfull-screen compositeとcopy+cull+indirect compositeをpass別およびend-to-endで測る。固定入力、adapter/driver、warmup、ランダム化paired blocks、中央値/p95、bootstrap CI、画像parityの手順とCSV analyzerは[`docs/gpu-benchmark-protocol.md`](gpu-benchmark-protocol.md)と[`experiments/analyze_gpu_benchmark.py`](../experiments/analyze_gpu_benchmark.py)。現環境は`/dev/dri` device、Vulkan ICD、D3D12 runtimeを持たず、GPU実測は未実施。

### 温度textureの符号化と精度

300〜380Kのsmooth plumeを、絶対KelvinのFP32/FP16、温度上昇分を0〜1正規化したFP16/R8 UNORM/R16 UNORMへ符号化し、同じcentral-difference屈折fieldと画像を比較した。絶対温度FP16の300K近傍刻みは0.25Kで、active support変位誤差p95=0.0216px。上昇分正規化FP16は刻み約0.039Kとなり、p95=0.00966px、画像MAE=0.000033/255。R8 UNORMは1byte/pixelだが刻み約0.314K・p95=0.0216px、最大RGB差5。R16 UNORMは2bytes/pixel・刻み約0.00122Kでp95が0px（95 percentile未満にnonzero誤差）、最大変位差0.0137px。16-bit budgetなら絶対K保存よりdelta-temperatureを正規化する方がこの条件で精度が良く、8-bitは高コントラストedgeで稀な最大差が出る。

これは一枚の背景・滑らかな合成温度fieldをCPUで比較し、texture sampler精度・filter・GPU time・temporal ditheringを測っていない。正規化範囲を超える温度をclampするresource設計では、最大上昇温度の規約が要る。差分fieldはKelvinへ戻してから屈折率n(T)を計算する。結果JSON・図・誤差map・再生成scriptは [`assets/thermal-temperature-storage-study.json`](../assets/thermal-temperature-storage-study.json)、[`assets/thermal-temperature-storage-study.png`](../assets/thermal-temperature-storage-study.png)、[`assets/thermal-temperature-storage-error.png`](../assets/thermal-temperature-storage-error.png)、[`experiments/thermal_temperature_storage_precision_study.py`](../experiments/thermal_temperature_storage_precision_study.py)。

### 温度texture量子化が動きへ与える影響

前項の300〜380K plumeを18px/s・60fpsで0.3px/frame、31 frame（0.5秒）平行移動させ、同じ保存形式の変位場がFP32 referenceのフレーム間変位増分からどれだけ外れるかを集計した。temporal increment residual p95/p99は、絶対FP16が0.0305/0.0348px、normalized-rise FP16が0.00966/0.00966px、R8 UNORMが0.0348/0.0410px、R16 UNORMが0/0.00966px。R16のp95が0でもp99に誤差が現れるため、中央値やp95だけで量子化安定性を判断しない。

この条件でもdelta-temperature normalized FP16はabsolute FP16より隣接frame誤差が小さかった。R8は1-byte/pixelの利点があるが、quantization threshold crossingでFP16よりtemporal residualが大きい。R16 UNORMはほとんどの画素でreferenceと一致しつつ、上位誤差tailがある。これは合成Gaussianのrigid translationだけで、変化する乱流、知覚flicker、人間の動画評価は含まない。temporal residualはcandidate incrementとFP32 incrementの差である。画像・JSON・再現コードは [`assets/thermal-temperature-storage-temporal-study.png`](../assets/thermal-temperature-storage-temporal-study.png)、[`assets/thermal-temperature-storage-temporal-render.png`](../assets/thermal-temperature-storage-temporal-render.png)、[`assets/thermal-temperature-storage-temporal-study.json`](../assets/thermal-temperature-storage-temporal-study.json)、[`experiments/thermal_temperature_storage_temporal_study.py`](../experiments/thermal_temperature_storage_temporal_study.py)。

### FP16温度fieldとpairwise勾配の誤差相互作用

先行実験の31 frame/60fps/0.3px per frame条件で、温度上昇分を80Kで正規化してbinary16へ丸めた後にKelvinへ戻し、four-index式とpairwise reciprocal式を比較した。誤差の基準はFP32温度field＋pairwise式。delta FP16＋pairwiseの変位誤差p95/p99/maxは0.00491/0.00819/0.01459px、隣接frame増分残差は0.00696/0.01175/0.02232pxだった。対してdelta FP16＋four-indexの変位p95は0.04621px、時間増分残差p99は0.07106px。FP16の入力量子化を保ったままでもpairwiseはfloat32 index減算の相殺誤差を抑える。

Kelvin絶対値をFP16保存してpairwise計算した場合は、変位p95=0.09442px、時間残差p99=0.13958px、画像MAE p95=0.00481/255。delta FP16＋pairwiseは画像MAE p95=0.000218/255。よって本条件の16-bit温度field候補は正規化delta-temperature＋pairwise勾配。ただし温度fieldの丸めがpairwise算術より大きな残差源として残る。計測はCPU float32演算と理想化したbinary16 round-tripで、実GPUのR16F filtering/出力parity/timing、乱流の知覚flickerは未測定。5 variantのJSON・図・画像・再現コードは [`assets/thermal-fp16-pairwise-interaction-study.json`](../assets/thermal-fp16-pairwise-interaction-study.json)、[`assets/thermal-fp16-pairwise-interaction-study.png`](../assets/thermal-fp16-pairwise-interaction-study.png)、[`assets/thermal-fp16-pairwise-interaction-render.png`](../assets/thermal-fp16-pairwise-interaction-render.png)、[`experiments/thermal_fp16_pairwise_interaction_study.py`](../experiments/thermal_fp16_pairwise_interaction_study.py)。

### 動く低解像度温度fieldの再構成sampler

18px/s・60fpsで動くplumeを0.5/0.25 sample per output pixel per axisでfield化し、nearest/bilinear/bicubicで温度を出力解像度へ再構成してから屈折勾配を計算する方法と、低解像度で勾配を作ってbilinear再構成する方法を31 frame比較した。0.5×/axisではdisplacement error p99がnearest/bilinear/bicubic温度再構成で0.0492/0.0193/0.00966px、bilinear gradient reconstructionで0.0342px。時間増分残差p99は0.0273/0.0137/0.00966/0.0173px。0.25×/axisではbicubicがdisplacement p99=0.0290px・temporal p99=0.0137pxで最良、bilinear温度再構成は0.0869/0.0216px。

bicubicは品質値がよい一方、0.25×/axisで温度再構成範囲が298.58〜372.24Kとなり、ambient 300Kを下回るringingがあった。0.5×/axisでは299.90Kまでの僅かなundershoot。物理温度として扱う場ではsampler後clampが候補だが、clampは勾配を変えるので再計測を要する。bilinear温度再構成はこの条件でambientを保ち、追加の高次tapも不要なため初期HLSL比較の基準samplerに適する。bicubicは低解像度や高contrast fieldでovershoot制御を含め比較する。

nominal field計算比0.25/0.0625は低解像度場の画素数だけであり、sampler tap数、filter cost、GPU時間は入っていない。SciPy CPU cubicはhardware samplerの実装/精度を厳密再現しない。synthetic profile、単一背景、rigid translationで、知覚flicker評価もない。画像・JSON・再現コードは [`assets/thermal-sampler-temporal-study.png`](../assets/thermal-sampler-temporal-study.png)、[`assets/thermal-sampler-temporal-render.png`](../assets/thermal-sampler-temporal-render.png)、[`assets/thermal-sampler-temporal-study.json`](../assets/thermal-sampler-temporal-study.json)、[`experiments/thermal_sampler_temporal_study.py`](../experiments/thermal_sampler_temporal_study.py)。

### 温度上昇textureから屈折画像へのHLSL経路

低解像度field sampler比較に基づき、`deltaT/maxRise` の単一textureから屈折画像までを直接生成するcompute shader prototypeを追加した。各output pixelはbilinear `LinearClamp`で温度上昇を左右上下4 tapし、300Kへ戻して `n(T)-1 = refractivity*T_ambient/T` を評価、central gradientを光路長と薄層projectionでpixel displacementへ変換し、sRGB sourceをlinearでサンプルしてRGBA8 UNORM UAVへ明示encodeする。threadgroupは8×8。gradient textureの事前生成passを省く代わり、温度field textureを4回sampleするため、実効bandwidthとcacheはdevice timingで比較する必要がある。

DXCでDXIL cs_6_0（5,304 bytes）とVulkan 1.2向けSPIR-V（4,676 bytes）がcompileした。CPU formula referenceは960×540、300K/+80K、5m path、1200 focal-pixelで最大変位5.60px・support 11.52%を出力した。後続のconstant-buffer lane追加後のbinaryサイズ。図の3 panelはnormalized temperature、displacement magnitude、CPU参照render。

これはHLSL compile確認で、shader dispatch、descriptor/resource binding、CPU/GPU画像parity、GPU timestampは未実施。binary byte数は実行速度を予測しない。設定側は`TemperatureRise`をlinear textureとしてbindし、ambient/maxRise/air refractivity/world-per-pixel、projection factor/path/focal/max shiftを16-byte aligned float4 lanesで渡す。sourceはsRGB SRV、outputはlinear UNORM UAVへのshader側sRGB encodeを想定する。API側format/transition/UAV barrierは未実装。shader・compile report・CPU referenceは [`shaders/thermal_temperature_refraction.hlsl`](../shaders/thermal_temperature_refraction.hlsl)、[`assets/thermal-hlsl-compile-reference.json`](../assets/thermal-hlsl-compile-reference.json)、[`assets/thermal-hlsl-cpu-reference.png`](../assets/thermal-hlsl-cpu-reference.png)、[`experiments/thermal_hlsl_compile_reference_study.py`](../experiments/thermal_hlsl_compile_reference_study.py)。

### 直接温度sampleと勾配precomputeのpayload損益

新しいHLSL prototypeは各consumerで温度textureを4回 bilinear sampleし、変位と画像を1 passで作る。代わりにgradientを事前計算する案を、temperature format・gradient format・reuse consumer数ごとにpayload modelで比較した。960×540、R16F温度、RGBA8 source/outputで、bilinear sampleを各4 texel worst caseとしてcache効果なし計数すると、directはconsumerあたり52B/pixel。RG16F勾配precomputeはbuild 36B/pixel、各consumer 36B/pixelで、1 consumerはdirect比138.5%、2で103.8%、3で92.3%。つまり3 consumerを超えて同じ勾配を再利用する場合にのみ、名目payloadが逆転する。RG8勾配では2 consumerから逆転し、RG32Fは6 consumerでもdirectより大きい。

このmodelはtexture cache、圧縮、sampler内の4 texel reuse、dispatch/barrier/transition費、tile culling、実GPU時間を含まない。特にlinear samplerの実DRAM bytesはworst-case 4 texelと一致しない。1 effectのsingle-pass shaderではgradient texture生成を省く案がデータ量上も自然なbaseline。複数consumerが同一fieldを共有する構成ではgradient precomputeを測り、GPU timestampで固定pass費を含むend-to-end crossoverを探す。[条件別JSONと図/再生成code](../assets/thermal-hlsl-pass-cost-model.json)、[比較図](../assets/thermal-hlsl-pass-cost-model.png)、[script](../experiments/thermal_hlsl_pass_cost_model.py)。

### 深度境界をまたぐbilinear屈折sampling

道路背景に不透明な前景signを別depth layerとして重ね、背景/前景ピーク変位4/1、8/2、16/4pxで水平warpした。合成RGBを通常bilinear sampleすると、12pxのdepth-edge帯におけるcross-layer tap weight平均は4.69/9.39/16.62%。source tapを現在pixelと同じdepth classだけに制限し、残りのweightを再正規化、候補weightがゼロなら元pixelへfallbackするedge-aware案ではcross-layer contributionを除去した。既知の背景/前景を別々にwarpしてmask合成するlayer-separated referenceに対し、全画面RGB MAEは通常warpで0.093/0.177/0.333、edge-awareで0.055/0.110/0.217 codeへ低下した。

これはdepth discontinuityの色混合を減らすが、edge-aware filterだけではdisoccluded pixelに隠れていた背景色を生成できず、別plane warp referenceと一致しない。2.5Dで正しいocclusion/parallaxを狙う場合はlayer別source imageとmask/depthの再合成が必要。depth-aware tapsは同一color layer内での漏れ防止に使える補助策であり、欠けた背景復元の代替ではない。

試験はsynthetic opaque sign・stylized background、一定screen warpのCPU stress caseで、実写depth・GPU sampler/timestampは未検証。depth-aware tapsは最大4 tapを同じclassで選び再正規化する処理で、shaderのbranch/costを測っていない。[比較図](../assets/thermal-depth-edge-sampling-study.png)、[全shift render](../assets/thermal-depth-edge-sampling-render.png)、[JSON/script](../assets/thermal-depth-edge-sampling-study.json)、[再生成code](../experiments/thermal_depth_edge_sampling_study.py)。

### Bicubic温度再構成後のambient clamp

前項のbicubic ringingを抑えるため、再構成温度へ `max(T, T_ambient)` をかけ、0.5/0.25 sample per axis・0.3px/frame移動31 frameで誤差を再測定した。clampされた画素は全screenの0.256%/0.715%、温度minimumはそれぞれ300Kへ戻った。raw bicubicのminimum 299.90K/298.58Kと比べundershootを消した。active support内displacement p99はhalf 0.00966px、quarter 0.02897pxのまま、temporal increment p99もhalf 0.00966px、quarter 0.01366pxのままで、このsmooth plumeでは観測可能な誤差増加はなかった。

clampは温度下限を保証する簡潔なshader操作候補だが、clamp境界で勾配が変わる可能性がある。今回その差はthreshold内で見えなかったものの、細線mask、強いtemperature noise、実測場には一般化しない。GPU clamp命令やbicubic tap費、sampler artifactも未測定。[図・render比較・JSON・script](../assets/thermal-bicubic-clamp-study.png)、[frame/render sheet](../assets/thermal-bicubic-clamp-render.png)、[JSON](../assets/thermal-bicubic-clamp-study.json)、[再生成code](../experiments/thermal_bicubic_clamp_study.py)。

### 逆温度式のambient一次近似

HLSL exact式 `n-1=Nref*T0/(T0+deltaT)` のdivision/reciprocalを減らす案として、ambient一次展開 `n-1 ~= Nref-(Nref/T0)*deltaT` を比較した。300K、5m path、同じsmooth plumeで最大上昇20/80/150/240Kを試したとき、変位error p99は0.023/0.338/1.10/2.50px。20K上昇では小さいが、80Kでsubpixelを超え、以降さらに広がる。線形式は昇温の強い中心部で屈折率変化を過大評価し、shader defaultのexact式を維持する。

`HEAT_INDEX_LINEARIZED=1` shader variantもDXCでcompileし、DXIL binaryはexact 5,304 bytesから5,224 bytes（−80B）、Vulkan SPIR-Vは4,676から4,564 bytes（−112B）へ小さくなった。これはbinary payload差で、命令latencyやGPU速度の改善を示さない。一次式用の `Approximation.x=Nref/T_ambient` をconstant bufferへ追加した。compile sizeが少し下がっても80Kのimage RMSEは0.826/255、edge最大差は140 codeで、広い合成条件の本番defaultには不適。

実写のambient近傍の数K変動だけを扱うなら一次式を別候補として測れるが、熱プルーム80K等の条件ではexact reciprocalが必要。DXIL/SPIR-V compileのみでdispatch/timingは未実施。温度場・画像・compile結果・再生成scriptは [`assets/thermal-index-linearization-study.png`](../assets/thermal-index-linearization-study.png)、[`assets/thermal-index-linearization-render.png`](../assets/thermal-index-linearization-render.png)、[`assets/thermal-index-linearization-study.json`](../assets/thermal-index-linearization-study.json)、[`experiments/thermal_index_linearization_study.py`](../experiments/thermal_index_linearization_study.py)。

### 2-plane HLSL屈折と再合成

前景/背景で深度の異なる画像を別々に屈折samplingし、foreground maskを屈折したforeground UVで読み直してlinear RGB合成する `thermal_layered_refraction.hlsl` prototypeを追加した。normalized 温度上昇fieldから4近傍で屈折勾配を作り、heat layerから各planeまでの距離によるprojection factorを変える。8×8 compute group、t0 background/t1 foreground/t2 mask/t3 temperature、u0 RGBA8 UNORM。constant bufferはOutputSize/Thermal/Optical/LayerDepthsの64 bytes。

DXCで当時のfour-index版はDXIL 5,780B / Vulkan 1.2 SPIR-V 5,856Bへcompile。CPU参照のsynthetic road/signで背景最大変位5.60px、前景3.73pxを与え、単一composited warpとの差は平均0.0128/255、最大43 code。後続のpairwise reciprocal identityをdefaultにし、binaryは5,764/5,820Bへ変わった。foreground displacementを小さくした2-plane parallaxを出力できることを確認した。samplerは温度4、background/foreground/mask各1で計7 logical sampling operations/pixelとなるため、単一passより負荷が増える。深度別source imageがなくmask/depthだけの場合、隠れた背景を復元することはできない。

これはcompileと式上CPU renderで、GPU dispatch/parity/timestamp未測定。depth projection mappingは例示係数であり、3D camera calibrationや透過層は含まない。sRGB source SRV、linear mask/temperature texture、RGBA8_UNORM UAVへ明示sRGB encodeする想定で、hostのresource state・barrier・bindingは未実装。[shader](../shaders/thermal_layered_refraction.hlsl)、[compile JSON](../assets/thermal-layered-hlsl-reference.json)、[CPU image](../assets/thermal-layered-hlsl-reference.png)、[reproducer](../experiments/thermal_layered_hlsl_reference.py)。

### 2-plane経路が必要になるparallax gap

前景sign/道路背景の線形合成sceneで、背景ピークshift 4/8/12/16px、前景とのshift gap 0/1/2/4/8/12pxを掃引し、single composite warpと各plane独立warp+mask合成を比較した。gap=0では両方式は一致に近く、16px background shiftでもsilhouette edge-band MAE=0.0028 code（量子化誤差程度）。gap=1/2pxではedge p95差0 code、gap=4pxでedge p95約9.98 code、gap=8pxで約96 codeへ増える。大きな深度別shift差ではsilhouette境界が主な差分になる。

この合成例では数pixelを越すparallax gapからmulti-plane renderの画質差が明瞭になる可能性があり、差が必要な素材で2-plane HLSL pathを選ぶ価値が上がる。ただしp95 RGB codeは知覚閾値でなく、synthetic signのedge mask・色に依存する。実写・動くmaskの視覚評価が必要。depth gapが小さい場合は追加plane/mask samplingのpixel costを正当化しにくい候補としてsingle composite pathを維持する。

線形光量でwarp・alpha compositeした後sRGBへencodeして比較。背景とforeground planeのhidden pixelsが既知という前提で、単一合成画像ではdisocclusion色を復元できない。GPU時間や追加sampler/pass costは未計測。[gap sweep図](../assets/thermal-layer-parallax-sweep.png)、[render](../assets/thermal-layer-parallax-render.png)、[JSON/script](../assets/thermal-layer-parallax-sweep.json)、[再生成code](../experiments/thermal_layer_parallax_sweep.py)。

### Layer projection factorをconstant bufferへ事前計算

2-plane shaderのheat-layer/plane depth比はframe内固定のため、`max(0,1-z_heat/z_plane)`をCPU/API側で一度計算してLayerDepths.xyへ入れるvariantを追加した。960×540のDXC compileではruntime depth ratio modeのDXIL 5,780B / SPIR-V 5,856Bから、host precomputed factor modeで5,704B / 5,588Bへ縮小。DXIL IRの`fdiv`は10から8で、削れる二つは背景・前景のprojection ratio。nominalには960×540で約1.04M pixel-lane divisionを2回/pxから2 host計算/frameへ移す。

これはstatic shader compilation IRだけを比較し、最終machine ISAとGPU latencyは見ていない。exact屈折率逆温度式とmax-shiftのdivision等は残る。optimized variantでは`LayerDepths.xy` cbuffer semanticsが実depthから事前済みfactorへ変わるので、host側がfactorを同じ式・clamp条件で供給する必要がある。視覚出力は数式上同一だがGPU parityは未確認。[図・JSON・compile再生成script](../assets/thermal-layer-factor-precompute-study.png)、[JSON](../assets/thermal-layer-factor-precompute-study.json)、[script](../experiments/thermal_layer_factor_precompute_study.py)。

### Reciprocal差の恒等式で温度index評価をまとめる

左右上下4点の屈折率を別々に求めて差を取る代わりに、`1/T_R - 1/T_L = (T_L-T_R)/(T_LT_R)`を使って2軸のn差を直接計算するHLSL variantを追加した。DXC DXIL IRの`fdiv`は4-index formで10、pairwise exactで8、projection factor事前計算も合わせると6。binaryはDXIL 5,780→5,764→5,688B、SPIR-V 5,856→5,820→5,552B。差分数式は理想気体indexに対して厳密に等しいが、float32の演算順序が変わる。

float32 pairwiseと従来4-indexの差自体はp95約0.046pxだが、同じFP32温度sample上のfloat64 exact referenceと比べると、pairwiseの変位誤差p95は6.6e-8px、4-indexは0.046pxだった。時間移動31 frameでもpairwise temporal increment p95 residualはfloat64 referenceに対し6.5e-8px、4-indexは0.069px。従来の4-index式は屈折率値が約1の近接値を引くためcancellationし、差分を直接計算するpairwise式がこのconditionでは高精度となった。道路画像MAEのframe p95はpairwise対float64で2.6e-6/255、4-indexで0.00283/255。これを受けて`HEAT_PAIRWISE_INDEX_DIFFERENCE`を既定ONにし、4-index版は明示macro=0の比較variantへ変更した。

DXIL IR数とbinary bytesからruntime速度は予測できない。温度は常に300K以上の想定でpositive denominatorを持つ。温度レンジ外/NaN、R16F入力の誤差は含めない。[誤差・compile JSON](../assets/thermal-pairwise-index-gradient-study.json)、[chart](../assets/thermal-pairwise-index-gradient-study.png)、[render/error](../assets/thermal-pairwise-index-gradient-render.png)、[script](../experiments/thermal_pairwise_index_gradient_study.py)。時間精度の詳細は[temporal rounding study](../assets/thermal-pairwise-gradient-temporal-study.json)と[chart](../assets/thermal-pairwise-gradient-temporal-study.png)。
