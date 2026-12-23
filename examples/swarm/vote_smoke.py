"""Smoke test blind ballots with a built Terrabeam binary and separate MCP processes."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

VOTERS = ["reader-1", "reader-2", "reader-3"]

def rpc(agent, method, params, run="flight7", voters=VOTERS):
    args = [sys.argv[1],"mcp","--no-engram","--swarm-id",run,"--agent-id",agent,"--voters",",".join(voters)]
    p = subprocess.run(args,input=json.dumps(dict(jsonrpc="2.0",id=1,method=method,params=params))+"\n",
                       capture_output=True,text=True,timeout=30,env=dict(os.environ,TERRABEAM_HOME=home))
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)

def call(agent, name, **kw):
    where = {k:kw.pop(k) for k in ("run","voters") if k in kw}
    r = rpc(agent,"tools/call",dict(name=name,arguments=kw),**where)
    if "error" in r:
        return None
    r = r["result"]
    return None if r["isError"] else json.loads(r["content"][0]["text"])

def ballot(**answers):
    return [dict(item=k.replace("_"," "),answer=v,evidence=f"saw {v}") for k,v in answers.items()]

with tempfile.TemporaryDirectory() as home:
    names = lambda agent: {t["name"] for t in rpc(agent,"tools/list",{})["result"]["tools"]}
    assert {"swarm_vote","swarm_tally"} <= names("reader-1")
    assert "swarm_tally" in names("lead") and "swarm_vote" not in names("lead")
    assert call("lead","swarm_vote",ballot="b1",votes=[]) is None

    a = dict(ballot="b1",votes=ballot(line_1="P7",line_2="P9",line_3="none"))
    assert call("reader-1","swarm_vote",**a)["recorded"] and call("reader-1","swarm_vote",**a)["recorded"]
    assert call("reader-1","swarm_vote",ballot="b1",votes=ballot(line_1="P8")) is None   # a ballot is final
    waiting = call("reader-2","swarm_tally",ballot="b1")
    assert waiting["waiting_for"] == VOTERS[1:] and "P7" not in str(waiting)              # and blind until all are in
    assert call("reader-2","swarm_tally",ballot="b1",close=True) is None                 # voters cannot cut it short
    call("reader-2","swarm_vote",ballot="b1",votes=ballot(line_1="P7",line_2="P9",line_3="P4"))
    call("reader-3","swarm_vote",ballot="b1",votes=ballot(line_1="P7",line_2="P2",line_3="P5"))
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: call("lead","swarm_tally",ballot="b1"),range(4)))
    assert all(r == results[0] for r in results)
    assert [(i["item"],i["status"],i["answer"],i["votes"]) for i in results[0]["items"]] == [
        ("line 1","agreed","P7",3),("line 2","check","P9",2),("line 3","split","none",1)]

    # a crashed voter: the lead closes the ballot, the absence counts against agreement and late votes are refused
    for v in VOTERS[:2]:
        call(v,"swarm_vote",ballot="b2",votes=ballot(line_1="P7"))
    r = call("lead","swarm_tally",ballot="b2",close=True)
    assert r["missing"] == ["reader-3"] and r["items"][0]["status"] == "check"
    assert call("reader-3","swarm_vote",ballot="b2",votes=ballot(line_1="P1")) is None
    assert call("lead","swarm_tally",ballot="b2") == r

    assert call("lead","swarm_tally",ballot="b1",run="flight8")["waiting_for"] == VOTERS # runs are separate
    assert call("lead","swarm_tally",ballot="b1",voters=VOTERS[:2]) is None              # mixed rosters are refused
    assert call("lead","swarm_tally",ballot="b3",close=True) is None                     # nothing to count
    assert call("reader-1","swarm_vote",ballot="b3",votes=ballot(x="a")+ballot(x="b")) is None
    assert call("reader-1","swarm_vote",ballot="b3",votes=ballot(x="password=secret123")) is None
    assert call("reader-1","swarm_vote",ballot="../b",votes=[]) is None
    print("PASS: blind final ballots, agreement levels, missing voters, stable results and scope")
