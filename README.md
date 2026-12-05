# Undervisited Radar — percentile-fusion breakout radar

Offline program that reads one JSON snapshot of Roblox game records from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to
`/output/<id>.out`: the games under 25,000 total visits most likely to
pass 100,000 visits within the following 30 days, likeliest first.

How it works: each eligible game is scored by the average of its
percentile ranks within the snapshot on six signals — log-trend
consistency, recent-week share, breadth of elevation, favorite rate,
session length, and a damped growth projection. Only games above a
fusion bar that moves with the week's kind (read off the platform-wide
drift) are emitted, so quiet weeks stay short and dead weeks usually
emit nothing. Standard library only, no network, deterministic.

Run: `python3 main.py` (reads `/input`, writes `/output`), or pipe a
snapshot on stdin for a single JSON answer on stdout.
