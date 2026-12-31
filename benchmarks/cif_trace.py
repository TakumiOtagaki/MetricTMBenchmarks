"""Read one complete, single-chain C3-prime trace in FASTA order."""
import gemmi
import numpy as np


def read_trace(raw, seq):
    block = gemmi.cif.read_string(raw.decode()).sole_block()
    table = block.find('_atom_site.', ['label_atom_id','label_asym_id','label_seq_id',
                       'label_comp_id','label_alt_id','pdbx_PDB_model_num','Cartn_x','Cartn_y','Cartn_z'])
    rows = [r for r in table if gemmi.cif.as_string(r[0]) == "C3'"]
    chains = {r[1] for r in rows}
    valid = len(chains) == 1 and len(rows) == len(seq) and all(
        r[2].isdigit() and r[4] in ('.','?') and r[5] == '1' for r in rows)
    rows = sorted(rows, key=lambda r:int(r[2])) if valid else []
    valid = valid and all(int(r[2]) == i and r[3] == base
                          for i,(r,base) in enumerate(zip(rows, seq),1))
    if not valid:
        return chains, [], None
    decimal_rows = [list(r)[6:] for r in rows]
    coords = np.asarray(decimal_rows,dtype=float)
    return chains, decimal_rows, coords if np.isfinite(coords).all() else None
