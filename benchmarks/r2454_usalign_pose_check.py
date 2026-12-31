"""Replay US-align's reported positive poses with rational rotations on source decimals."""
import argparse
import csv
import subprocess
import tempfile
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def trace(cif):
    return [[F(v) for v in line.split()[10:13]]
            for line in cif.read_text().splitlines() if line.startswith("ATOM ")]


def replay(left, right, matrix):
    rows = [line.split() for line in matrix.read_text().splitlines()[2:5]]
    translation = [F(row[1]) for row in rows]
    rotation = np.array([row[2:] for row in rows], dtype=float)
    # Every nonzero integer quaternion defines an exact proper rotation.
    a, b, c, w = map(int, np.rint(10**9 * Rotation.from_matrix(rotation).as_quat()))
    n = a*a + b*b + c*c + w*w
    mat = [[n-2*(b*b+c*c), 2*(a*b-c*w), 2*(a*c+b*w)],
           [2*(a*b+c*w), n-2*(a*a+c*c), 2*(b*c-a*w)],
           [2*(a*c-b*w), 2*(b*c+a*w), n-2*(a*a+b*b)]]
    x, y = trace(left), trace(right)
    if len(x) != 22 or len(y) != 22 or n == 0:
        raise ValueError("invalid fixed-correspondence pose")
    score = F(0)
    for p, q in zip(x, y):
        residual = [translation[k]-q[k]+sum(m*v for m,v in zip(row,p))/n
                    for k,row in enumerate(mat)]
        score += 1/(1 + sum(v*v for v in residual)/F(3,5)**2)
    return score / len(x)


def main(work, binary, directory):
    with tempfile.TemporaryDirectory() as folder, (directory/"US-align-reference.csv").open() as source, (
            directory/"US-align-poses.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["model_i","model_j","displayed","achieved_score_floor_1e9","meets_threshold"])
        matrix = Path(folder)/"pose"
        for pair in csv.DictReader(source):
            a, b = pair["model_i"], pair["model_j"]
            x, y = (work/f"m{i}.cif" for i in (a,b))
            subprocess.run([binary,x,y,"-mol","RNA","-TMscore","1","-m",matrix],
                           stdout=subprocess.DEVNULL, check=True)
            score = replay(x,y,matrix)
            writer.writerow([a,b,pair["score"],score*10**9//1,int(score>=F(4,5))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work","binary","directory"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.work,args.binary,args.directory)
