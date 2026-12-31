# 同じ初期姿勢で残基対応の制約を変える

RNA3D-Decoy Level 1 の42テスト標的、各152予測の全481,992組。全長の残基番号を対応させて Kabsch で得た同じ初期姿勢から開始し、標的ごとに同じ RNA 用 d で重みを10回更新した。途中での打ち切りはない。初期化に残基番号を使うので、[対応を与えず主軸で初期化した RNA3DB 検索](../align-rna/README.md)とは区別する。

| τ | 番号固定 | 順序保存・ギャップ可 | 順序自由 | 順序自由で3方式の解を併用 |
|---|---:|---:|---:|---:|
| 0.6 | 96,147 | 98,107 | 98,666 | 98,788 |
| 0.7 | 53,318 | 54,482 | 54,971 | 54,976 |
| 0.8 | 27,052 | 27,440 | 27,774 | 27,774 |
| CPU秒 | 32.48 | 182.33 | 438.04 | |

順序保存はDP、順序自由は最大重み割当。どちらも初期姿勢で1回、各更新後に1回ずつ対応を計算した。共通の分母は全長であり、ギャップの寄与は0。可行集合は包含関係にあるが、個々の探索で得た閾値以上の集合には必ずしも包含関係がない。固定の全解は順序保存にも使え、両方の解が順序自由にも使える。

0.8 の固定対応のヒットは[全件判定](../full42/verification.md)とペアIDまで一致した。新たに順序保存で388組、順序自由で722組が到達した。後者は前者を含み、全722組が固定対応では到達不可能だった。自由度の異なる目的関数の違いを示している。対応を変えられる場合の網羅性や生物学的妥当性は未検証。0.6と0.7は浮動小数点探索の到達数。

- [summary.csv](summary.csv) と [by_target.csv](by_target.csv) の union はより制約の強い方式の解も残した数。below_union は残りの数で、陰性の証明を意味しない。
- [hits.csv.gz](hits.csv.gz) は各方式で超えた閾値の数（等号を含む）。モデル番号は [models.csv](../full42/models.csv) と同じ0始まり。
- [extra.csv.gz](extra.csv.gz) は0.8の追加分の対応と証拠。sites の i-j は0始まり。行ベクトルの右から掛ける回転を四元数 x,y,z,w から復元し、並進と得点下界 ticks は 10 の12乗で割る。元の10進座標と d の下側近似で各項を切り下げて検算した。
- [cpu.csv](cpu.csv) は初期化と10更新のCPU秒を全ワーカーで合計した値。入力、検証、コンパイルは除外。cpu_16 のジョブ9907701は16スロット、終了コード0、qacct の wallclock は72.685秒。検算と集計は別実行。以前の表1は初期成功で打ち切り、バッチサイズも異なる別計測。

## RNA3DBの全対計算にかかる時間の予備調査

15,388鎖のうち長さ比だけで除外できないペアを、長い方の鎖長で8層に分けた。各閾値・各層から5組を無作為非復元抽出した。[120件の測定](pilot.csv)では重心と主軸を合わせた後、得点行列の作成と対応決定を各方式で1回だけ計測した。

| τ | 候補 | 順序保存の1回（時間） | 順序自由の1回（時間） |
|---|---:|---:|---:|
| 0.6 | 35,449,286 | 3.21 | 37.43 |
| 0.7 | 24,687,568 | 2.54 | 28.53 |
| 0.8 | 18,466,290 | 2.13 | 22.65 |

[推定値](pilot_estimate.csv)は層ごとの平均CPU秒に候補数を掛けて合計し16で割った。16並列が理想的に効く想定で、全候補を実行した時間ではない。4開始・10更新なら44回の対応決定が必要で、途中の姿勢で費用も変わる。全対の最適値検証は含まない。閾値ごとの時間は足し合わせない。

## 再実行

[既存の入力作成手順](../full42/verification.md)で .full42-run/cache に座標を作る。ジョブを実行する場合は計算環境の資源指定に合わせる。

    mkdir -p .full42-run/three
    qsub -cwd -l cpu_16=1 -l h_rt=0:30:00 -j y -o .full42-run/three benchmarks/align_three.sh

ジョブ終了後、[RNA3DBの抽出手順](../align-rna/README.md)で用意した /tmp/traces.jsonl と /tmp/ordered.so を使う。

    mkdir -p /tmp/three
    export OPENBLAS_NUM_THREADS=1
    python3 -m benchmarks.align_cost /tmp/traces.jsonl /tmp/ordered.so /tmp/three/pilot.csv
    python3 -m benchmarks.align_three_results .full42-run/three /tmp/three
    python3 -m benchmarks.align_three_check .full42-run/cache /tmp/three /tmp/ordered.so
    diff -u results/align-three/summary.csv /tmp/three/summary.csv
    python3 -m unittest tests.test_align_three
