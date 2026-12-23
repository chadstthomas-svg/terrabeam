"""Smoke test a built Terrabeam binary using isolated, temporary MCP processes."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

def rpc(i, method, params=None):
    return dict(jsonrpc="2.0",id=i,method=method,params=params or {})

def tool(i, name, **arguments):
    return rpc(i,"tools/call",dict(name=name,arguments=arguments))

def invoke(agent, *requests, run="flight7"):
    args = [sys.argv[1],"mcp","--no-engram","--memory","long-term"]
    if agent:
        args.extend(["--swarm-id",run,"--agent-id",agent])
    data = "".join(json.dumps(r)+"\n" for r in requests)
    p = subprocess.run(args,input=data,capture_output=True,text=True,timeout=30,
                       env=dict(os.environ,TERRABEAM_HOME=home))
    assert p.returncode == 0, p.stderr
    replies = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(replies)==len(requests)
    return {r["id"]:r for r in replies}

def one(agent, name, run="flight7", **args):
    return invoke(agent,tool(1,name,**args),run=run)[1]["result"]

with tempfile.TemporaryDirectory() as home:
    r=invoke("reader",rpc(1,"initialize"),rpc(2,"tools/list"),rpc(3,"ping"))
    assert {t["name"] for t in r[2]["result"]["tools"]}=={"swarm_publish","swarm_read","recall","remember"}
    assert r[3]["result"]=={}
    assert "error" in invoke(None,tool(1,"swarm_read",agent="reader",revision="r1"))[1]
    assert not one("reader","remember",text="Quasar shipment ledger contains violet ribbons.")["isError"]
    for agent,run,expected in [("reader","flight7",True),("review","flight7",False),("reader","flight8",False)]:
        assert ("violet" in str(one(agent,"recall",run=run,query="Quasar shipment ledger")))==expected
    def publish(i):
        return one("reader","swarm_publish",revision="r1",evidence=f"row {i} password=secret123")
    with ThreadPoolExecutor(4) as pool:
        outcomes=list(pool.map(publish,range(4)))
    winners=[i for i,x in enumerate(outcomes) if not x["isError"]]
    assert len(winners)==1, outcomes
    if os.name=="posix":
        from pathlib import Path
        files=[p for p in (Path(home)/"swarm").rglob("*") if p.is_file()]
        assert len(files)==1 and files[0].stat().st_mode & 0o077 == 0
    assert not publish(winners[0])["isError"]
    def read(run,rev):
        return invoke("review",tool(1,"swarm_read",agent="reader",revision=rev),run=run)[1]["result"]
    note=read("flight7","r1")
    assert not note["isError"] and "secret123" not in str(note)
    assert read("flight8","r1")["isError"] and read("flight7","r2")["isError"]
    assert one("reader","swarm_publish",revision="../bad",evidence="a")["isError"]
    assert one("reader","swarm_publish",revision="r3",evidence="a"*8193)["isError"]
    batch=invoke("review",*[tool(i,"swarm_read",agent="reader",revision="r1") for i in range(12)],rpc(99,"ping"))
    assert all(batch[i]["result"]==note for i in range(12)) and batch[99]["result"]=={}
    print("PASS: handshake, memory isolation, concurrent writes, replay, redaction, scope, revision and pipelining")
