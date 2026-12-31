"""Compare 47 PDB chains to 4TUA on exactly the RNA3DB sites in Figure 4."""
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import gemmi


def read_csv(suffix):
    with open(f"results/long-rna-trees/RNA3DB-2915-{suffix}.csv") as f:
        return list(csv.DictReader(f))


def main(source, binary):
    sites = [int(r["label_seq_id"]) for r in read_csv("sites")]
    models = read_csv("models")
    assert len(sites) == 2774 and models[0]["chain"] == "4tua_RA"
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["model", "pivot", "sites", "reported_score"])
    with tempfile.TemporaryDirectory() as folder:
        for index, row in enumerate(models):
            raw = (source / row["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == row["sha256"]
            block = gemmi.cif.read_string(raw.decode()).sole_block()
            seq = block.find_value("_entity_poly.pdbx_seq_one_letter_code_can")
            columns = "label_atom_id label_seq_id label_alt_id pdbx_PDB_model_num Cartn_x Cartn_y Cartn_z".split()
            atoms = {int(i): xyz for atom,i,alt,model,*xyz in block.find("_atom_site.", columns)
                     if gemmi.cif.as_string(atom) == "C3'" and model == "1" and alt in (".", "A")}
            path = Path(folder) / f"{index}.pdb"
            with path.open("w") as stream:
                for k,i in enumerate(sites,1):
                    coords = "".join(f"{float(x):8.3f}" for x in atoms[i])
                    assert len(coords) == 24 and [float(coords[j:j+8]) for j in (0,8,16)] == list(map(float,atoms[i]))
                    print(f"ATOM  {k:5d}  C3'   {seq[i-1]} A{k:4d}    {coords}  1.00  0.00           C", file=stream)
                print("END", file=stream)
            if not index:
                pivot = path
                continue
            result = subprocess.check_output([binary,path,pivot,"-TMscore","1","-mol","RNA","-atom"," C3'"],text=True)
            assert re.search(r"Aligned length=\s*2774\b",result), result[:1400]
            scores = re.findall(r"TM-score=\s*([0-9.]+)", result)
            assert len(scores) == 2 and scores[0] == scores[1], result[:1400]
            out.writerow([row["chain"],models[0]["chain"],len(sites),scores[0]])
            sys.stdout.flush()


if __name__ == "__main__":
    main(Path(sys.argv[1]),sys.argv[2])
