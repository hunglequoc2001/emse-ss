"""Re-judge a finished smoke log with the corrected resume criterion (crashed vs resumed run)."""
import re
import sys


def steps(lines, mode):
    out = {}
    for line in lines:
        m = re.match(rf"\[{mode}\] step (\d+) loss ([\d.]+)", line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    return out


for path in sys.argv[1:]:
    lines = open(path).read().splitlines()
    full, crash, res = steps(lines, "full"), steps(lines, "crash"), steps(lines, "resume")
    ok_info = '"hidden_states_ok": true' in "\n".join(lines) and '"hidden_states_finite": true' in "\n".join(lines)
    dec = len(full) == 20 and sum(full[s] for s in range(16, 21)) < sum(full[s] for s in range(1, 6))
    overlap = [s for s in (11, 12, 13) if s in crash and s in res]
    diff = max(abs(crash[s] - res[s]) for s in overlap) if overlap else float("inf")
    killed = "hard kill" in "\n".join(lines) and "resumed at step 10" in "\n".join(lines)
    ok = ok_info and dec and diff < 1e-3 and killed and len(res) == 10
    print(f"{path}: info={ok_info} loss_decreases={dec} resume_vs_crash_diff={diff:.4g} "
          f"killed+resumed={killed} -> {'PASS' if ok else 'FAIL'}")
