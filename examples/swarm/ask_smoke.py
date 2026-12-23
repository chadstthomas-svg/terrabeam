"""Smoke test swarm_ask with a built Terrabeam binary and a scripted local model."""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

seen, script = [], {}

class Model(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.append(dict(body,agent=self.headers["x-terrabeam-agent"],auth=self.headers.get("Authorization")))
        r = script["f"](body["seed"])
        if isinstance(r,int):
            self.send_response(r); self.end_headers(); return
        text, finish = r if isinstance(r,tuple) else (r,"stop")
        out = json.dumps(dict(choices=[dict(finish_reason=finish,message=dict(content=text))],usage=dict(completion_tokens=10))).encode()
        self.send_response(200); self.send_header("Content-Length",str(len(out))); self.end_headers(); self.wfile.write(out)
    def log_message(self,*a): pass

def votes(n, **kw):
    return f"Attempt {n}.\n"+json.dumps(dict(votes=[dict(item=k.replace("_"," "),answer=v,evidence=f"saw {v}") for k,v in kw.items()]))

with tempfile.TemporaryDirectory() as home, ThreadingHTTPServer(("127.0.0.1",0),Model) as srv:
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    docs = Path(home)/"docs"; docs.mkdir()
    (docs/"orders.txt").write_text("P7 blue 18 units"); (Path(home)/"secret.txt").write_text("outside")
    if os.name == "posix":
        os.symlink(Path(home)/"secret.txt",docs/"link.txt")
    def rpc(method, params, *extra):
        a = [sys.argv[1],"mcp","--no-engram",*extra]
        p = subprocess.run(a,input=json.dumps(dict(jsonrpc="2.0",id=1,method=method,params=params))+"\n",capture_output=True,text=True,
                           timeout=60,env=dict(os.environ,TERRABEAM_HOME=home,TERRABEAM_VOTE_KEY="k1"))
        return p, json.loads(p.stdout) if p.stdout else None
    ON = ["--vote-url",f"http://127.0.0.1:{srv.server_port}/v1"]
    def ask(f, *extra, n=3, **kw):
        script["f"] = f; seen.clear()
        r = rpc("tools/call",dict(name="swarm_ask",arguments=dict(dict(task="Pick parts.",items=["line 1","line 2"]),**kw)),*ON,"--votes",str(n),*extra)[1]["result"]
        return None if r["isError"] else json.loads(r["content"][0]["text"])
    show = lambda r: [(i["status"],i["answer"],i["votes"]) for i in r["items"]]

    assert "swarm_ask" not in str(rpc("tools/list",{})[1]) and "swarm_ask" in str(rpc("tools/list",{},*ON)[1])
    r = ask(lambda n: votes(n,line_1="P7",line_2="P9" if n<3 else "P2"))
    assert show(r) == [("agreed","P7",3),("check","P9",2)] and r["completion_tokens"] == 30
    assert {s["agent"] for s in seen} == {"vote-1","vote-2","vote-3"} and {s["seed"] for s in seen} == {1,2,3}
    assert all("temperature" not in s and s["auth"] == "Bearer k1" for s in seen)
    # a failed, a cut-off and an unreadable answer are missing votes, never agreement
    for bad in (500,(votes(3,line_1="P7"),"length"),"P7, I think"):
        r = ask(lambda n: votes(n,line_1="P7",line_2="P9") if n<3 else bad)
        assert show(r)[0] == ("check","P7",2) and r["missing"][0]["voter"] == "vote-3", r
    assert ask(lambda n: 500) is None
    assert show(ask(lambda n: votes(n,line_1="P7")))[1] == ("split",None,0)               # an item nobody answered is still listed
    r = ask(lambda n: votes(0,line_1="P7",line_2="P9"))                                    # a server that repeats itself proves nothing
    assert "warning" in r and {i["status"] for i in r["items"]} == {"check"}
    good = lambda n: votes(n,line_1="P7",line_2="P9")
    assert ask(good,files=["orders.txt"]) is None                                          # files are off by default
    D = ("--source-dir",str(docs))
    assert ask(good,*D,files=["orders.txt"]) and all("P7 blue 18 units" in s["messages"][0]["content"] for s in seen)
    for f in ("../secret.txt",str(Path(home)/"secret.txt"),"link.txt","nope.txt"):
        assert ask(good,*D,files=[f]) is None and not seen, f
    assert ask(good,*D,"--source-dir-bytes","5",files=["orders.txt"]) is None
    # records: answers that misquote the record they chose are thrown out, and sampling stops once two checked answers agree
    (docs/"parts.jsonl").write_text('{"id":"P7","maker":"Orrin","stock":18}\n{"id":"P9","maker":"Vantiq","stock":20}\n')
    def pick(n, **kw):
        return json.dumps(dict(votes=[dict(item=k.replace("_"," "),answer=a,evidence="e",quotes=q) for k,(a,q) in kw.items()]))
    right, wrong, none = ("P9",dict(maker="Vantiq",stock="20")), ("P7",dict(maker="Vantiq",stock=18)), ("none",{})
    F = dict(files=["parts.jsonl"])
    V = D
    r = ask(lambda n: f"{n}"+pick(n,line_1=right,line_2=none),*V,n=5,**F)
    assert show(r) == [("agreed","P9",2),("agreed","none",2)] and len(seen) == 2 and "rejected" not in r, r
    r = ask(lambda n: f"{n}"+pick(n,line_1=wrong if n<3 else right,line_2=none),*V,n=5,**F)       # two agreeing misreads do not settle it
    assert show(r)[0] == ("agreed","P9",2) and len(seen) == 4 and len(r["rejected"]) == 2, r
    assert r["rejected"][0]["problems"] == [dict(field="maker",quoted="Vantiq",record="Orrin")], r
    r = ask(lambda n: f"{n}"+pick(n,line_1=wrong,line_2=none),*V,n=5,**F)
    assert show(r)[0] == ("split",None,0) and len(seen) == 5 and len(r["rejected"]) == 5, r
    r = ask(lambda n: f"{n}"+pick(n,line_1=("P9",{}),line_2=none),*V,n=5,**F)                     # an answer without quotes cannot be checked
    assert show(r)[0][0] == "split" and r["rejected"][0]["problems"] == [dict(problem="no values quoted")], r
    r = ask(lambda n: f"{n}"+pick(n,line_1=right if n==5 else wrong,line_2=none),*V,n=5,**F)
    assert show(r)[0] == ("check","P9",1), r
    r = ask(lambda n: pick(n,line_1=right,line_2=none),*V,n=5,**F)
    assert "warning" in r and show(r)[0][0] == "check", r
    # check_quotes works without a model
    def check(claims, *extra):
        r = rpc("tools/call",dict(name="check_quotes",arguments=dict(files=["parts.jsonl"],claims=claims)),*(extra or ("--source-dir",str(docs))))[1]
        return None if "error" in r or r["result"]["isError"] else json.loads(r["result"]["content"][0]["text"])
    assert check([dict(id="P7",values=dict(maker="Orrin"))])["ok"] is True
    r = check([dict(id="P7",values=dict(maker="Vantiq")),dict(id="P8",values=dict(maker="x"))])
    assert r["ok"] is False and r["claims"][0]["problems"][0]["record"] == "Orrin" and "no record" in str(r["claims"][1]), r
    assert check([]) is None and check([dict(id="P7",values={})],"--k","1") is None
    listed = str(rpc("tools/list",{},"--source-dir",str(docs))[1])
    assert "check_quotes" in listed and "swarm_ask" not in listed and "check_quotes" not in str(rpc("tools/list",{})[1])
    assert ask(good,items=["a","a"]) is None and ask(good,items=[]) is None and ask(good,task=" ") is None
    assert rpc("ping",{},*ON,"--vote-temperature","0")[0].returncode != 0
    srv.shutdown()
print("PASS: counting, missing votes, repeated answers, quote checks, file limits and off by default")
