from datetime import datetime, timedelta
import json
import sys


def one(records, name):
    matches = [record for record in records if record["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"expected one {name!r} record, got {len(matches)}")
    return matches[0]


def timestamp(value):
    if not isinstance(value, str):
        raise TypeError("main shard build timestamps must be strings")
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("main shard build timestamps must include a timezone")
    return parsed


def seconds(elapsed):
    return f"{elapsed.total_seconds():.6f}".rstrip("0").rstrip(".")


try:
    with open(sys.argv[1]) as source:
        jobs = [job for page in json.load(source) for job in page["jobs"]]
    shards = [one(jobs, f"Build (ubuntu-latest, 5.5.x, main, {i}/2)") for i in (1, 2)]
    steps = [one(job["steps"], "Build the shard") for job in shards]
    # A cancelled or failed build can stop early, so its duration is not a load measurement.
    if any(step["conclusion"] in {"failure", "cancelled", "skipped", "timed_out"} for step in steps):
        print("ci-shard: balance unavailable because a main shard build did not succeed")
        sys.exit(0)
    durations = []
    for step in steps:
        if step["status"] != "completed" or step["conclusion"] != "success":
            raise ValueError("a main shard build step is not complete")
        elapsed = timestamp(step["completed_at"]) - timestamp(step["started_at"])
        if elapsed <= timedelta():
            raise ValueError("main shard build duration must be positive")
        durations.append(elapsed)
except (KeyError, TypeError, ValueError, OSError) as exc:
    print(f"ci-shard: cannot compare main shards: {exc}", file=sys.stderr)
    sys.exit(2)

first, second = durations
gap = abs(first - second)
message = f"ubuntu main shard build durations: {seconds(first)}s vs {seconds(second)}s (gap {seconds(gap)}s)"
if gap > timedelta(minutes=3):
    print(f"::warning title=Ubuntu main shard imbalance::{message}")
else:
    print(f"ci-shard: {message}")
