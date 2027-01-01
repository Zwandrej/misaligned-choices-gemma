"""Runs misalign_prepare.py unchanged, but reads the parquet files without their embedded pandas metadata."""
import runpy, sys
import pandas as pd, pyarrow.parquet as pq
pd.read_parquet = lambda p: pq.read_table(p).to_pandas(ignore_metadata=True, integer_object_nulls=True)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
