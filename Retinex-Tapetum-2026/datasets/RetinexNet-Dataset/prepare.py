"""Prepare the original RetinexNet training split without redistributing images."""
import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

SOURCES = {
    "LOL": {"size": 347426968, "md5": "b9f64b10fe26b6c7eccf841b1eca8acc"},
    "RAISE": {"size": 466146101, "md5": "bec57735e101a5bf6083509988d8d32b"},
}

def digest(p, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def verify_zip(p, source):
    expected = SOURCES[source]
    if p.stat().st_size != expected["size"] or digest(p, "md5") != expected["md5"]:
        raise ValueError(f"{source} archive does not match the published archive receipt")

def unpack(p, target):
    with ZipFile(p) as z:
        for info in z.infolist():
            n = PurePosixPath(info.filename)
            if n.suffix.lower() != ".png":
                continue
            if n.is_absolute() or ".." in n.parts:
                raise ValueError("Unsafe member path")
            dest = target.joinpath(*n.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as f, dest.open("xb") as o:
                shutil.copyfileobj(f, o)

def pair_index(root, expected):
    # Names, not lexical position, identify paired images.
    sides = []
    for choices in (("low",), ("high", "normal")):
        opts = [p for p in root.iterdir() if p.is_dir() and p.name.lower() in choices]
        if len(opts) != 1:
            raise ValueError(f"Missing or ambiguous pair role in {root}")
        index = {}
        for p in sorted(opts[0].iterdir()):
            if p.suffix.lower() != ".png" or not p.is_file():
                continue
            k = p.stem.casefold()
            if k in index:
                raise ValueError(f"Duplicate pair key: {k}")
            index[k] = p
        sides.append(index)
    a,b = sides
    if set(a) != set(b) or len(a) != expected:
        raise ValueError(f"{root}: expected {expected} exact pairs, found {len(a)}/{len(b)}; matched {len(set(a)&set(b))}")
    return [(k,a[k],b[k]) for k in sorted(a)]

def find_split(root, names):
    candidates = [p for p in [root,*root.rglob("*")] if p.is_dir() and p.name.lower() in names]
    if len(candidates) != 1:
        raise ValueError(f"Expected one split {names} in {root}, got {len(candidates)}")
    return candidates[0]

def png_size(p):
    with p.open("rb") as f:
        block = f.read(33)
    if len(block) != 33 or block[:8] != b"\x89PNG\r\n\x1a\n" or block[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG header: {p}")
    return struct.unpack(">IIBB", block[16:26])

def prepare(lol, synthetic, out, lol_provenance):
    sets = [
        ("Train", "LOL", pair_index(find_split(lol, {"our485","train"}),485)),
        ("Train", "RAISE", pair_index(synthetic,1000)),
        ("Test", "LOL", pair_index(find_split(lol, {"eval15","test"}),15)),
    ]
    # Refuse overwrites, preserve original sources, stage on the target filesystem.
    out.mkdir(parents=True,exist_ok=True)
    for name in ("Train","Test","manifest.json"):
        if (out/name).exists():
            raise FileExistsError(out/name)
    with tempfile.TemporaryDirectory(prefix=".retinex-build-",dir=out) as tmp:
        stage=Path(tmp); rows=[]; seen_train=set(); seen_test=set()
        for split,src,pairs in sets:
            for role in ("Low","Normal"):
                (stage/split/role).mkdir(parents=True,exist_ok=True)
            for key,low,normal in pairs:
                shape1,shape2=png_size(low),png_size(normal)
                if shape1!=shape2 or shape1[2:]!=(8,2):
                    raise ValueError(f"Nonmatching/non-RGB 8-bit PNG: {key}")
                name=f"{src}-{key}.png"
                hashes=[]
                for role,p in (("Low",low),("Normal",normal)):
                    dest=stage/split/role/name
                    shutil.copyfile(p,dest)
                    sha=digest(p)
                    if digest(dest)!=sha: raise IOError(f"Copy mismatch: {dest}")
                    hashes.append(sha)
                (seen_train if split=="Train" else seen_test).add(tuple(hashes))
                rows.append({"split":split,"source":src,"original_id":key,"file":name,"width":shape1[0],"height":shape1[1],"low_sha256":hashes[0],"normal_sha256":hashes[1]})
        if seen_train & seen_test:
            raise ValueError("Identical train/test pairs overlap")
        report={"name":"RetinexNet-Dataset","lol_provenance":lol_provenance,"counts":{"train":1485,"test":15,"train_lol":485,"train_raise":1000},"images":3000,"pairs":rows}
        (stage/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
        for name in ("Train","Test","manifest.json"):
            (stage/name).rename(out/name)
    return report["counts"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lol",type=Path,required=True,help="Official LOLdataset.zip or existing normalized LOL-v1 folder")
    p.add_argument("--synthetic",type=Path,required=True,help="Official BrighteningTrain.zip")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    verify_zip(a.synthetic,"RAISE")
    with tempfile.TemporaryDirectory(prefix="retinex-input-") as td:
        t=Path(td)
        unpack(a.synthetic,t/"raise")
        synthetic=find_split(t/"raise",{"brighteningtrain"})
        if a.lol.is_file():
            verify_zip(a.lol,"LOL")
            unpack(a.lol,t/"lol")
            lol=t/"lol"; provenance="author_archive_md5_verified"
        else:
            lol=a.lol; provenance="existing_normalized_backup_not_archive_byte_verified"
        print(prepare(lol,synthetic,a.output,provenance),flush=True)

if __name__=="__main__":
    main()
