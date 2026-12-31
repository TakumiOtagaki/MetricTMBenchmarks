# 固定対応の TM-score 上界で除外できる構造ペア

[全件判定](../full42/verification.md)と同じ RNA3D-Decoy の42標的、各152構造を使用した。閾値は0.8。各標的の全11,476組に対して、重ね合わせを使わずに上界だけで除外できる数を比較した。分母は全481,992組のうち、全件判定で0.8未満と確認した454,940組。到達可能な27,052組を誤って除外した例は両方式とも0件。これは実測による照合であり、浮動小数点演算の誤差保証を新たに与えるものではない。

| 上界 | 除外した組 | 陰性中の割合 |
|---|---:|---:|
| MolFrame のグループ上界（RNA 尺度に調整） | 233,217 | 51.3% |
| MetricTM の8通りの残基対と w | 336,230 | 73.9% |
| 上記の小さい方 | 337,732 | 74.2% |

[標的別集計](counts.csv)の both は231,715、metric_only は104,515、grouping_only は1,502、neither_negative は117,208。除外数は39標的で MetricTM が多く、4P8Z では MolFrame が多く、2標的で同数。8VCI は同数だが互いに337組ずつ異なる。上界の大小に一般的な優劣はない。処理時間、ソフトウェア全体の性能や、対応が未知の問題は比較していない。

## 計算条件

[MolFrame v0.7.0 の tm_bound.rs](https://github.com/molstation/molframe/blob/v0.7.0/crates/molframe-compare/src/alignment/tm_bound.rs) を使用。上界の導入は [7d2ccc3](https://github.com/molstation/molframe/commit/7d2ccc3cb6750473284c6cc9d9f5978ea4ad9703) で、v0.6.0 に含まれる。公開コードの通常の距離尺度はタンパク質用なので、比較用に両者とも同一の RNA 用 d と倍精度 C3′ 座標で計算した。スクリプトはファイルの SHA-256 を確認して Rust の上界関数を切り出し、外部関数を倍精度のユークリッド距離と型変換で置き換える。グループの貪欲な構築順序、閾値、余裕幅は維持した。ヒューリスティックな coarse stage は無効。既製品そのままの実行ではない。

内部距離差を d で割った量を s とする。MolFrame は c = 1, 2, 3, 4, 6 の各値で、群内の全残基対が s ≥ c を満たすように分ける。各群で残差が cd/2 未満の残基は高々1個なので、群数 G に対して上界は

    [G + (L − G)/(1 + c²/4)] / L

となる。今回は全鎖が512点以下。最小の上界に 0.0001 を足して1で切り、0.8 未満なら除外した。余裕幅を 1e−10 に変更しても集計は同じだった（grouping_no_slack）。

MetricTM は既報の [42標的の探索](../full42-bench/README.md) と同じ8通りの残基対集合で、最小不足分 w(s) を合計して上界が 0.8 − 1e−10 未満なら除外した。各標的の件数が既報と一致することも確認した。比較用に全く同じ8集合で w(s) を「少なくとも片方の残差が sd/2 以上」から得られる s²/(4+s²) に置き換えると、除外数は205,485組に減った（simple8）。これは2残基の式の効果を分離するための対照で、MolFrame 本体の結果ではない。MetricTM の割当上界や後続の検証も使っていない。

## 再計算

[座標の準備](../full42/verification.md)で作ったキャッシュと、NumPy、Rust 1.79 以降を使用。比較用スクリプトはリポジトリ直下から実行する。

    git clone --branch v0.7.0 --depth 1 https://github.com/molstation/molframe.git /tmp/molframe-070
    OPENBLAS_NUM_THREADS=1 python3 -m benchmarks.molframe_bounds /tmp/molframe-070 work/rna/cache /tmp/molframe-results
    diff -u results/molframe-bounds/counts.csv /tmp/molframe-results/counts.csv
