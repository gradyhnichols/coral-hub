"""coral: command line for the hub over its unix socket (set CORAL_SOCK if it is not at the default path).

  coral health | models | stats
  coral infer MODEL[,MODEL] PATH [--priority interactive] [--top-k 5] [--threshold 0.3]
  coral bench [MODEL ...] [--seconds 2]
  coral job submit MODEL[,MODEL] (--glob 'PATTERN' | --list FILE) [--priority batch] [--threshold 0.3]
  coral job status [ID] | coral job cancel ID
"""
import argparse
import http.client
import json
import socket
import sys

from . import config


class UnixConn(http.client.HTTPConnection):
    def __init__(self, path, timeout=600):
        super().__init__("localhost", timeout=timeout)
        self.unix_path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.unix_path)


def call(method, url, body=None):
    c = UnixConn(config.SOCK)
    c.request(method, url, body=json.dumps(body) if body is not None else None, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    try:
        return json.loads(data)
    except ValueError:
        return data.decode()


def main(argv=None):
    p = argparse.ArgumentParser(prog="coral")
    p.add_argument("cmd")
    p.add_argument("args", nargs="*")
    p.add_argument("--priority")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--glob")
    p.add_argument("--list")
    a = p.parse_args(argv)
    if a.cmd in ("health", "models", "stats"):
        out = call("GET", f"/v1/{a.cmd}")
    elif a.cmd == "infer":
        out = call("POST", "/v1/infer", {"models": a.args[0].split(","), "path": a.args[1], "priority": a.priority or "interactive",
                                         "top_k": a.top_k, "threshold": a.threshold})
    elif a.cmd == "bench":
        out = call("POST", "/v1/bench", {"models": a.args or None, "seconds": a.seconds})
    elif a.cmd == "job" and a.args and a.args[0] == "submit":
        out = call("POST", "/v1/jobs", {"models": a.args[1].split(","), "glob": a.glob, "list_file": a.list,
                                        "priority": a.priority or "batch", "top_k": a.top_k, "threshold": a.threshold})
    elif a.cmd == "job" and a.args and a.args[0] == "status":
        out = call("GET", f"/v1/jobs/{a.args[1]}" if len(a.args) > 1 else "/v1/jobs")
    elif a.cmd == "job" and a.args and a.args[0] == "cancel":
        out = call("DELETE", f"/v1/jobs/{a.args[1]}")
    else:
        p.print_help()
        return 2
    print(json.dumps(out, indent=1) if not isinstance(out, str) else out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
