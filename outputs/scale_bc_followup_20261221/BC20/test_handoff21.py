"""Exercise the real stage commit hook across two clean temporary machines.
Only the inference worker is simulated. No model, CUDA context or study data is used.
"""
from pathlib import Path
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
import colab_l4 as runner
from drive_checkpoint21 import Store, checked, encode
from test_checkpoint21 import fixture


def main():
    uids = [f"{i:012x}" for i in range(121)]
    _, row, scores = fixture()
    prototype = json.loads(row)

    def sample(uid):
        record = json.loads(row)
        record["audit"]["uid"] = uid
        for arm in record["rows"]:
            arm["uid"] = uid
        return record

    windows = {uid: sample(uid) for uid in uids[:72]}
    # Set a different historical D1 so we can detect inadvertent substitution.
    for case in windows.values():
        case["rows"][0]["D1"] = 0.0
    events = []
    config = {"fixture": "handoff"}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cloud = root / "shared"
        for step in range(3):
            here = root / str(step)
            meta = here / "continuation"
            evidence = meta / "evidence"
            evidence.mkdir(parents=True)
            folder = meta / "checkpoints" / "grid20" / "I27"
            roster = [{"uid": uid} for uid in uids]

            def save(path, data):
                path.write_bytes(encode(data))

            bench = SimpleNamespace(ARCH=meta / "checkpoints", RAW=evidence, META=meta,
                                    ROSTER=roster, cache_rows=save)
            space = SimpleNamespace(cache_rows=save)

            def work(tag):
                assert tag == "I27"
                for case in bench.ROSTER:
                    uid = case["uid"]
                    path = folder / (uid + ".json")
                    if path.is_file():
                        assert path.with_suffix(".npz").read_bytes() == scores
                        continue
                    # An interruption between the scores and the JSON must not count.
                    path.with_suffix(".npz").write_bytes(scores)
                    if step == 0 and len(events) == 3:
                        raise InterruptedError("simulated runtime loss")
                    bench.cache_rows(path, sample(uid))
                    events.append(uid)
                for name in ("grid20_I27.csv", "grid20_quality_I27.csv"):
                    (evidence / name).write_text("synthetic")
                (here / "BC20_grid20_I27.zip").write_bytes(b"test marker")

            workers = {"bench": bench, "space20": space, "grid20": SimpleNamespace(run=work),
                       "route21": SimpleNamespace(),
                       "torch": SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))}
            storage = Store(cloud, config)
            with patch.dict(sys.modules, workers), patch.object(runner, "HERE", here), redirect_stdout(io.StringIO()):
                try:
                    runner.run_stage(storage, "grid20", "I27", windows)
                except InterruptedError:
                    if step != 0:
                        raise
                else:
                    assert step != 0
            assert bench.ROSTER is roster and bench.cache_rows is save and space.cache_rows is save
            status = json.loads((cloud / "latest.json").read_bytes())
            if step == 0:
                assert status["completed"] == 3 and events == uids[72:75]
                continue
            assert status["state"] == "stage complete" and status["completed"] == 121
            assert events == uids[72:] + uids[:72]
            archive = checked((storage.root / "results" / status["archive"]).read_bytes())
            overlap = json.loads(archive["windows_l4_overlap.json"])
            assert overlap == dict(photos=72, conditions=72 * len(prototype["rows"]),
                                   different=72, max_d1_pp=50.0)
    print("PASS interrupted stage, clean machine resume, priority 49, separate 72, full replay skips all")


if __name__ == "__main__":
    main()
