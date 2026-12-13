"""S0: integrity and identity audit of one dataset (PIPELINE.md). Usage: python scripts/00_audit.py ton_iot_sample"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, runlog  # noqa: E402
from ngids.audit import audit, identity_audit  # noqa: E402
from ngids.data import load_dataset  # noqa: E402


def main(name: str):
    df = load_dataset(name)
    res = audit(df)
    ident = identity_audit(df)
    out = config.RESULTS / "S0_audit" / name
    out.mkdir(parents=True, exist_ok=True)
    ident.to_csv(out / "identity_by_family.csv")
    p = out / "audit.json"
    if p.exists():
        p.unlink()          # the audit is a description of the data, regenerated on demand
    recs = ident.reset_index().astype({c: str for c in ("first_ts", "last_ts") if c in ident.columns})
    runlog.save({"audit": res, "identity_by_family": recs.to_dict("records")},
                {"stage": "S0", "dataset": name}, p)
    print(json.dumps(res, indent=1))
    print(ident.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ton_iot_sample")
