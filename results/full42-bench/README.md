# RNA3D-Decoy の 42 標的で重み更新と事前判定を分けて調べる

[入力モデル](../full42/models.csv)は Level 1 の各テスト標的に対する 152 個の異なる C3′ 座標列。各標的内の 11,476 ペア、計 481,992 ペアを同じ順序で評価した。残基対応は配列添字で固定した。分子種と鎖長に基づく US-align の RNA 用スケールを全方式で用いた。

|探索|0.8 に達したペア|CPU 秒|
|---|---:|---:|
|US-align 固定対応|25,993|1,752.95|
|全ペアで重み更新 Kabsch|27,052|37.23|
|MetricTM の事前判定後に重み更新 Kabsch|27,052|14.95|

全ペア版と事前判定版は同じ 27,052 ペアを検出し、US-align が検出した全ペアを含んだ。[独立した判定](../full42/verification.md)と全ペアの ID を[照合](audit.csv)した結果、両 Kabsch 探索が検出した集合は 0.8 に到達可能な集合と一致した。US-align が見逃したのは 1,059 ペア。事前判定で除外した 336,230 ペアおよび未判定だった 118,710 ペアはすべて 0.8 未満と確認された。表の探索時間に独立した判定の時間は含めない。

## 比較条件

メモリ上の倍精度座標とペアの添字を用意後、1 走行の CPU 秒を各標的・各プロセスで合計した。ファイル入出力、起動、ライブラリ読み込み、コンパイルは除外。US-align は [上流版](https://github.com/pylelab/USalign/tree/23f14ffcf8647f2dc1c0e01043db3a7f3a661c28) の TMalign_main にギャップのない対応を渡す。各ペアにつき 1 回、モデル ID の小さい側を最初の入力とした。判定には丸め前の返り値を使った。前回の [30 モデルでのファイル読み込み込みの計測](../test42/)とは条件が異なる。

どちらの Kabsch 探索も、全長の通常の Kabsch で開始し、その時点または各重み更新後に 0.8 に達したペアを外す。未達のペアでは 10 回更新。ペアを 512 組ずつまとめて処理した。事前判定版は各標的 1 個の無作為なモデルへの重ね合わせと、8 通りの無作為なマッチングの準備時間を含む。乱数種は 20261206 に 36 進数としての標的 ID を加算したもの。共通の配置で 25,139 ペアが 0.8 以上となり、残りのうち 336,230 ペアで最小の上界が 0.8 − 1e−10 未満になった。残る 120,623 ペアのうち通常の Kabsch が 118 ペア、重み更新がさらに 1,795 ペアを検出し、118,710 ペアが未判定となった。

[標的別](summary.csv)の k0–k10 は、時間測定と別に全ペアを途中終了なしで計算した各更新段階での検出数。各ペアの初回到達 ID も計時した探索と照合した。[ペア別](pairs.csv.gz)の direct と screen は 0 が未判定、−1 が上界による棄却、1 が共通の配置での受理、2 以上が各ペアに対する Kabsch での受理（値から 2 を引いた数が初回到達時の更新回数）。us_score は US-align の返り値。

## US-align の返した姿勢を初期値とする追加実験

回転と並進を取得するために同一版の US-align をもう一度走らせた。全ペアで返り値が元の値と一致し、変換した座標から再計算した得点とも絶対差 1e−11 以内で一致した。得点を表示桁数に丸めず、ここから重みを 10 回更新した。この追加実験は時間比較に含めない。

|初期姿勢|0 回|1 回|2 回|3 回|4 回|5 回|6〜10 回|
|---|---:|---:|---:|---:|---:|---:|---:|
|全長 Kabsch|25,218|26,653|26,962|27,034|27,046|27,051|27,052|
|US-align|25,993|26,892|27,017|27,045|27,051|27,051|27,052|

[段階別の検出数](polish.csv)と[初回到達時の更新回数](polish-pairs.csv.gz)を記録した。後者は到達したペアのみを含む。10 回後に検出したペアの集合は両初期姿勢で一致した。[具体例](examples.csv)は[モデル ID](example-models.csv) を 0 始まりで示した。2IXZ の 125 と 132（Protenix の seed 1 sample 3 と seed 3 sample 0）は 10 回更新で 0.8 に達したペアのうち US-align の得点が最も低かった例。2L3E の 130 と 132 はどちらの初期姿勢でも 6 回目に初めて 0.8 に達した唯一のペアであり、5 回目との差は 1e−7 未満だった。

## 再現

[座標の準備](../full42/verification.md)と同じキャッシュを使う。リポジトリ直下で実行する。2 ペアの例だけなら full42_bench_examples までで両初期姿勢の得点を検査できる。以下は直列での再現手順。計測時は US-align の 32 分割を 32 プロセス、Kabsch の標的別 2 分割を 2 プロセスで並列実行した。各プロセスは 1 スレッド。CPU 秒の比較は実装と実行環境に依存する。

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
data=$(realpath work/data)
reader=python3
"$reader" -m benchmarks.full42_certprep "$data" "$work/cache" "$work/models.csv"
cmp "$work/models.csv" results/full42/models.csv
git clone https://github.com/pylelab/USalign.git "$work/us"
git -C "$work/us" checkout 23f14ffcf8647f2dc1c0e01043db3a7f3a661c28
g++ -std=c++17 -O3 -shared -fPIC -I"$work/us" reports/kabsch-scaling/fixed.cpp -o "$work/fixed.so"
g++ -std=c++17 -O3 -shared -fPIC -I"$work/us" -DEXPORT_MOTION reports/kabsch-scaling/fixed.cpp -o "$work/motion.so"
python3 -m benchmarks.full42_bench_examples "$work/cache" "$work/motion.so"
for i in {0..31}; do
    python3 -m benchmarks.full42_bench_us "$work/cache" "$work" "$i" 32
    python3 -m benchmarks.full42_bench_polish "$work/cache" "$work" "$i" 32
done
for i in 0 1; do
    python3 -m benchmarks.full42_bench_rk "$work/cache" "$work" "$i" 2
done
python3 -m benchmarks.full42_bench_collect "$work" "$work/out" 32
python3 -c 'from benchmarks.full42_bench_polish import collect, Path, sys; p=Path(sys.argv[1]); collect(p,p/"out",32)' "$work"
python3 -m benchmarks.full42_bench_audit "$work/out/pairs.csv.gz" results/full42/certified.csv.gz
~~~
