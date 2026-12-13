"""Convert a results/latency_full_profile.csv written by the first version of profile_full.py (which also timed an
optimized encoder) to the new column names, in place; a backup is kept as <file>.bak. The columns that belong to the
optimized encoder (encoder_bf16_cl_ms, total_encoder_only_ms, total_both_ms and their speedups) are dropped; the
original and optimized-head numbers are kept.

    python evaluation/rename_profile_columns.py results/latency_full_profile.csv
"""
import csv
import shutil
import sys

HEAD = {"baseline": "fp32", "bf16_cl": "bf16_channels_last"}
rename = {"encoder_orig_ms": "encoder_ms"}
rename |= {f"head_{o}_ms": f"head_{n}_ms" for o, n in HEAD.items()}
rename |= {f"depth_rel_diff_max_head_{o}": f"depth_rel_diff_max_head_{n}" for o, n in HEAD.items()}
for old, head in (("original", "fp32"), ("decoder_only", "bf16_channels_last")):
    rename[f"total_{old}_ms"] = f"total_head_{head}_ms"
    rename[f"speedup_{old}_vs_own_original"] = f"speedup_vs_own_fp32_head__head_{head}"
    rename[f"speedup_{old}_vs_teacher"] = f"speedup_vs_teacher__head_{head}"
drop = {"encoder_bf16_cl_ms", "total_encoder_only_ms", "total_both_ms", "speedup_encoder_only_vs_own_original",
        "speedup_encoder_only_vs_teacher", "speedup_both_vs_own_original", "speedup_both_vs_teacher"}

path = sys.argv[1]
rows = list(csv.reader(open(path, newline="")))
keep = [k for k, c in enumerate(rows[0]) if c not in drop]
new = [[row[k] if k < len(row) else "" for k in keep] for row in rows]
new[0] = [rename.get(c, c) for c in new[0]]
shutil.copy(path, path + ".bak")
csv.writer(open(path, "w", newline="")).writerows(new)
print(f"{path}: dropped {len(rows[0]) - len(keep)} encoder-optimization columns, renamed "
      f"{sum(a != b for a, b in zip([rows[0][k] for k in keep], new[0]))} (backup: {path}.bak)")
