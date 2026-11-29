"""Random train/val/test split over ASE scene ids.

  python distill/make_split.py --root ~/orcd/scratch/ase_0-399 --n 400 --val 40 --test 40 --seed 0

Writes distill/splits/ase_<n>_<train>-<val>-<test>_seed<seed>.json (small, commit it) with scene ids as strings.
Stdlib only. Refuses to run if scenes are missing under --root (use --allow-missing to split what exists).
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--n", type=int, default=400, help="scene ids 0..n-1")
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--test", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "splits")
    a = ap.parse_args()

    ids = [str(i) for i in range(a.n)]
    missing = [i for i in ids if not (a.root / i / "rgb").is_dir()]
    if missing and not a.allow_missing:
        raise SystemExit(f"{len(missing)} scenes missing under {a.root} (e.g. {missing[:5]}); finish the download or pass --allow-missing")
    ids = [i for i in ids if i not in set(missing)]

    rng = random.Random(a.seed)
    rng.shuffle(ids)
    val, test, train = ids[: a.val], ids[a.val: a.val + a.test], ids[a.val + a.test:]
    key = lambda l: sorted(l, key=int)
    split = dict(seed=a.seed, n_scenes=len(ids), root_hint=str(a.root),
                 train=key(train), val=key(val), test=key(test))

    a.out_dir.mkdir(parents=True, exist_ok=True)
    path = a.out_dir / f"ase_{a.n}_{len(train)}-{len(val)}-{len(test)}_seed{a.seed}.json"
    path.write_text(json.dumps(split, indent=1))
    print(f"wrote {path}: train {len(train)}, val {len(val)}, test {len(test)}")


if __name__ == "__main__":
    main()
