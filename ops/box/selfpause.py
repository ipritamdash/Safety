"""Pause THIS box. Resolves its own machine_id instead of hardcoding one:
a Jarvis resume issues a NEW machine_id, so a hardcoded id silently pauses the
wrong (already-paused) instance and leaves this GPU billing forever.

Primary: match this host's private IP against the account's instance list.
Fallback: FALLBACK_ID. Always verifies the instance actually reached Paused.
"""
import json, socket, subprocess, sys, time, urllib.request

FALLBACK_ID = 480109
BASE = "https://backendprod.jarvislabs.net"
TOK = open("/home/.jarvis_key").read().strip()
H = {"Authorization": "Bearer " + TOK, "Content-Type": "application/json"}


def api(path, method="GET", data=None):
    r = urllib.request.Request(BASE + path, data=data, headers=H, method=method)
    return json.loads(urllib.request.urlopen(r, timeout=90).read())


def local_ips():
    ips = set()
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True,
                             timeout=20).stdout
        ips.update(out.split())
    except Exception:
        pass
    try:
        ips.add(socket.gethostbyname(socket.gethostname()))
    except Exception:
        pass
    return {i for i in ips if i}


def resolve():
    mine = local_ips()
    print("local ips:", sorted(mine))
    try:
        insts = api("/users/fetch")["instances"]
    except Exception as e:
        print("fetch failed:", repr(e)[:120]); return FALLBACK_ID
    # Jarvis REUSES public IPs across resumes: a retired paused instance can carry
    # this box's current IP (observed 2026-08-28: 482852 and 482873 both matched).
    # Matching without a status filter can "pause" the already-paused ghost, see
    # Paused, print PAUSE CONFIRMED and exit 0 -- while THIS box bills on. Only a
    # Running/Resumed match is this box.
    for i in insts:
        if (i.get("private_ip") in mine or i.get("public_ip") in mine)                 and i.get("status") in ("Running", "Resumed"):
            print("matched RUNNING machine_id", i["machine_id"], "via ip", i.get("private_ip"))
            return i["machine_id"]
    running = [i["machine_id"] for i in insts if i["status"] in ("Running", "Resumed")]
    print("NO ip match; running instances:", running)
    if len(running) == 1:
        print("exactly one running -> using it"); return running[0]
    return FALLBACK_ID


mid = resolve()
print("pausing machine_id", mid)
try:
    print("PAUSE_RESPONSE:", api(f"/misc/pause?machine_id={mid}", "POST", b"{}"))
except Exception as e:
    print("pause call error:", repr(e)[:200])

for _ in range(10):
    time.sleep(15)
    try:
        st = api(f"/misc/status?machine_id={mid}")["status"]
        print("status:", st)
        if st == "Paused":
            print("PAUSE CONFIRMED"); sys.exit(0)
    except Exception as e:
        print("status error:", repr(e)[:120])
print("WARNING: pause NOT confirmed for", mid)
sys.exit(1)
