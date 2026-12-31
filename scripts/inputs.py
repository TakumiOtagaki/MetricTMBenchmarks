"""Prepare the metadata used by the decoy readers. Do not unpack entire archives."""
import argparse
import gzip
from pathlib import Path
import shutil
import tarfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("archive", type=Path, help="level1.tar.gz or level3.tar.gz")
p.add_argument("dest", type=Path)
p.add_argument("--long", action="store_true", help="also stage all models of the five long RNAs")
args = p.parse_args()
level = args.archive.name.split('.')[0]
if level not in ('level1', 'level3') or args.archive.name != level + '.tar.gz':
    p.error("expected level1.tar.gz or level3.tar.gz")
root = args.dest.resolve()
root.mkdir(exist_ok=True, parents=True)
link = root / args.archive.name
if not link.exists():
    link.symlink_to(args.archive.resolve(strict=True))
if not link.samefile(args.archive):
    p.error("archive differs from existing link")
idx = level + ".models.tsv"
with gzip.open(Path(__file__).resolve().parents[1]/"inputs"/(idx+".gz")) as src:
    (root/idx).write_bytes(src.read())
wanted = set()
if args.long:
    import csv
    with open('results/long-rna-pools/models.csv') as f:
        wanted = {r['member'] for r in csv.DictReader(f)}
prefix = 'RNA3D_decoys/' + level + '/fasta/'
with tarfile.open(link, 'r|gz') as stream:
    for item in stream:
        if not item.isfile() or not (item.name in wanted or
                (item.name.startswith(prefix) and item.name.endswith('.fasta'))):
            continue
        dest = (root/item.name).resolve()
        if not dest.is_relative_to(root) or item.size > 64*1024**2:
            raise ValueError(item.name)
        dest.parent.mkdir(exist_ok=True,parents=True)
        with stream.extractfile(item) as src, dest.open('wb') as out:
            shutil.copyfileobj(src,out)
        wanted.discard(item.name)
if wanted:
    raise ValueError(f"{len(wanted)} missing structures")
print("Prepared",level,"in",root)
