"""Serve concurrent agents through the real proxy with a local test upstream."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request as http
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Upstream(BaseHTTPRequestHandler):
    def do_POST(self):
        assert not self.headers.get("X-Terrabeam-Swarm")
        assert not self.headers.get("X-Terrabeam-Agent")
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(b'{"choices":[{"message":{"role":"assistant","content":"Acknowledged the shipment."},"finish_reason":"stop"}]}')

with tempfile.TemporaryDirectory() as home, ThreadingHTTPServer(("127.0.0.1",0),Upstream) as server:
    threading.Thread(target=server.serve_forever,daemon=True).start()
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    p=subprocess.Popen([sys.argv[1],"proxy","--port",str(port),"--no-engram","--no-mem-rerank","--memory","long-term",
                        "--upstream",f"http://127.0.0.1:{server.server_port}"],env=dict(os.environ,TERRABEAM_HOME=home))
    def call(agent, method="GET", run="job1"):
        headers={"X-Session-Id":"same","X-Terrabeam-Swarm":run,"X-Terrabeam-Agent":agent,"Content-Type":"application/json"}
        data=None
        route="/memory"
        if method=="POST":
            route="/v1/chat/completions"
            data=json.dumps(dict(model="local",messages=[dict(role="user",content=f"Remember shipment code {agent} for the warehouse.")])).encode()
        req=http.Request(f"http://127.0.0.1:{port}"+route,data=data,headers=headers,method=method)
        with http.urlopen(req,timeout=5) as r:
            return json.load(r)
    try:
        for _ in range(80):
            try:
                call("reader")
                break
            except OSError:
                assert p.poll() is None
                time.sleep(.1)
        agents=["quartz","saffron","opal","willow"]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda a:call(a,"POST"),agents))
        for agent in agents:
            notes=str(call(agent)["notes"])
            assert agent in notes and all(other not in notes for other in agents if other!=agent), notes
            assert not call(agent,run="job2")["notes"]
        call("opal","DELETE")
        assert not call("opal")["notes"] and call("quartz")["notes"]
        print("PASS: concurrent proxy requests, isolated memory and scoped deletion")
    finally:
        p.terminate()
        p.wait(timeout=5)
        server.shutdown()
