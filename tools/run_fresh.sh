#!/usr/bin/env bash
# From the raw challenge data to the leaderboard files on a fresh machine (M16 settings in default.yaml).
# Run from the repository root in Git Bash, with the challenge data in dataset/{train,test}/ and the previous best
# submission in work/full/variants/selftrain_r2/ (both from the private repo's release "data-v1"; see HANDOFF.md).
# Nothing is uploaded: the three files at the end are validated and left for the owner to choose from.
C=code/business_entity_resolution/configs/default.yaml
FILTER="Warning\|empty_as_null\|explode\|^\s*$\|partition {\|^[│┌└╞├]"

python -m ber run-all --config $C 2>&1 | grep -v "$FILTER" | cut -c1-400
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "=== FAILED run-all"; exit 1; fi

mkdir -p work/full/variants/m16_main
cp output/matching_results.tsv output/candidate_pairs.tsv work/full/variants/m16_main/
python -m ber variants --config $C 2>&1 | grep -v "$FILTER" | cut -c1-400

# the safe variant: US/India from this run, France from the previous best (same candidates)
python - <<'PY'
import os
import polars as pl
rd = lambda p: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).fill_null("")
t1 = pl.read_csv("dataset/test/test_source1.tsv", separator="\t", quote_char=None, infer_schema=False, columns=["entity_id", "country"])
fr = t1.filter(pl.col("country") == "France").select(pl.col("entity_id").alias("source1_entity_id"))
new, old = rd("output/matching_results.tsv"), rd("work/full/variants/selftrain_r2/matching_results.tsv")
out = pl.concat([new.join(fr, on="source1_entity_id", how="anti"), old.join(fr, on="source1_entity_id", how="semi")])
out = new.select("source1_entity_id").join(out, on="source1_entity_id", how="left")
os.makedirs("work/full/variants/m16_usin_only", exist_ok=True)
out.write_csv("work/full/variants/m16_usin_only/matching_results.tsv", separator="\t", quote_style="never")
print("m16_usin_only:", out.height, "rows")
PY

for f in output/matching_results.tsv work/full/variants/m16_usin_only/matching_results.tsv work/full/variants/t_shape/matching_results.tsv; do
  echo "=== validate $f"
  python utils/validate_submission.py --matching "$f" --candidate output/candidate_pairs.tsv --test-dir dataset/test --check-ids | tail -2
done
echo "=== ALL DONE"
