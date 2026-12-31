# 再現手順

新規計測は AMD EPYC 9654、GCC 11.5.0、Python 3.9、NumPy 2.0.2、Matplotlib 3.9.4。各プロセスを物理コア 1 個に固定し、長さ実験は 3 コアに標的を分けた。42 標的は別の 1 コア。下では移植性のため直列で示す。CPU 時間は process_time_ns。データ取得、配列の準備、コンパイルは計時外。既存の mmCIF 実時間と判定台帳は [test42](../../results/test42/) と [resolve42](../../results/resolve42/) を参照。アーカイブの座標は配布しない。

リポジトリ直下で以下を実行する。既存の計測結果を保存したい場合は別の checkout を使う。データの読み取りには Gemmi が必要。

~~~bash
set -eu
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
work=$(mktemp -d)
export MPLCONFIGDIR="$work/mpl"
data=$(realpath work/data)
reader=$(command -v python3)
git clone https://github.com/pylelab/USalign.git "$work/us"
git -C "$work/us" checkout 23f14ffcf8647f2dc1c0e01043db3a7f3a661c28
"$reader" reports/kabsch-scaling/prepare.py "$data" "$work/test"
mkdir "$work/raw"
tar -xzf "$data/level1.tar.gz" -C "$work/raw" --wildcards '*7PTK*' '*7PTL*' '*7PTQ*' '*7PTS*' '*7QDU*'
"$reader" -m benchmarks.threshold_kabsch prepare "$data" "$work/raw" "$work/cache"
cd reports/kabsch-scaling
g++ -std=c++17 -O3 -shared -fPIC -I"$work/us" fixed.cpp -o "$work/fixed.so"
g++ -std=c++17 -O3 -shared -fPIC -I"$work/us" -DEXPORT_MOTION fixed.cpp -o "$work/motion.so"
python3 measure.py "$work/cache" "$work/fixed.so" 7PTK 7PTL 7PTQ 7PTS 7QDU
python3 test42.py "$work/test" "$work/fixed.so"
python3 polish.py "$work/test" "$work/motion.so"
python3 long.py "$work/cache"
python3 analyse.py
~~~

図と集計のみなら、上の環境変数を設定し、このディレクトリで `python3 analyse.py` を実行する。解析はペア ID、判定台帳、反復間の得点、初期姿勢の再採点、単調性を確認する。再計測時にはコンパイラと数値ライブラリを揃え、2 種のバイナリを同条件でビルドする。

- 7*.csv の batch_cpu_ms は 10 ペアを処理した合計時間。同じ測定が各ペアに記録されている。RK1 と RK10 の数字は同時に渡すペア数で、どちらも更新は 10 回。K は更新なし。US は TMalign_main を 1 ペアごとに呼ぶ。各標的内で長さ順と方式順を乱数で変えた。全長での得点を long.csv に抽出し、5 開始を追加した。
- cpu.csv は各標的 435 ペアの CPU 時間。scores.csv.gz の数字は全長から開始した場合の更新回数。five は全長と、開始位置を等間隔にとった半長断片 4 個から開始し、各 10 回更新して最大をとる。全方法で途中打ち切りなし。polish.csv.gz の US1 と US10 は US-align が返した姿勢からの更新回数。こちらは得点検証のみ。
- [モデル順](../../results/test42/manifest.csv) は status が ok の行に限り、標的内で 0 始まり。[長鎖の順序](../../results/long-rna-pools/models.csv) は trace_id。区間の開始は (全長 − L) / 2 の切り捨て。RNA のスケールは各区間の長さで決め直す。上流ソースは同梱していない。
