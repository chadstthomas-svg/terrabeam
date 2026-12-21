"""Run the real stdio review tool against two isolated local model stubs."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        assert "M170" not in str(req["messages"])
        assert self.headers["x-memory"] == "off"
        role = self.headers["x-terrabeam-agent"]
        self.server.calls.append(role)
        fields = req["structured_outputs"]["json"]["required"]
        answer = {k: self.server.draft[k] for k in fields}
        result = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())

def rpc(i, method, **params):
    return dict(jsonrpc="2.0", id=i, method=method, params=params)

def invoke(threshold):
    requests = [rpc(1, "initialize", protocolVersion="2025-06-18"), rpc(2, "tools/list"),
                rpc(3, "tools/call", name="review_order", arguments={"price": 0}),
                rpc(4, "tools/call", name="review_order", arguments={})]
    args = [sys.argv[1], "mcp", "--no-engram", "--order-source", str(Path(__file__).with_name("order.json")),
            "--order-split-bytes", str(threshold), "--cowork-port", str(cow.server_port), "--swarm-port", str(team.server_port)]
    replies = subprocess.check_output(args, input="".join(json.dumps(x)+"\n" for x in requests), text=True, timeout=15)
    by_id = {r["id"]:r for r in map(json.loads, replies.splitlines())}
    assert [x["name"] for x in by_id[2]["result"]["tools"]] == ["review_order"]
    assert by_id[3]["error"]["code"] == -32602
    return by_id[4]["result"]

with ThreadingHTTPServer(("127.0.0.1",0),Stub) as cow, ThreadingHTTPServer(("127.0.0.1",0),Stub) as team:
    for s in (cow,team):
        s.calls = []
        s.draft = dict(order_ref="O1", current=28, price=19, price_ref="P1", amendment_ref="A1",
                       approval_ref="R1", status="approved", requested=17, decision="update", units=17, delta=200)
        threading.Thread(target=s.serve_forever,daemon=True).start()
    for limit,route in [(49152,"cowork"),(1,"swarm")]:
        r=invoke(limit)
        receipt=r["structuredContent"]
        assert receipt==json.loads(r["content"][0]["text"])
        assert receipt["route"]==route and receipt["staged_only"]
        assert receipt["checked"]["delta"]==-209 and receipt["proposed_delta"]==200
        assert receipt["tdp"]["rows"][1]["amount"]=="-209"
    assert cow.calls==["cowork"] and sorted(team.calls)==["amendments","coordinator","ledger"]
    team.draft["approval_ref"]="R2"
    assert invoke(1)["isError"] and team.calls.count("coordinator")==1
    cow.draft["units"]=99
    assert invoke(49152)["isError"]
    print("PASS: routing, isolation, constrained input, evidence rejection, TDP reconciliation")
