"""wgsl_chrome.py <chrome> <module.mjs> <seconds>: run the module's default export in
headless Chrome, on its software WebGPU device, and print what it returns."""
import http.server, os, shutil, subprocess, sys, tempfile, threading

browser, path, seconds = sys.argv[1], os.path.abspath(sys.argv[2]), float(sys.argv[3])
done, answer = threading.Event(), []
PAGE = """<script type="module">
let text;
try { text = String(await (await import("/%s")).default()); } catch (e) { text = "ERROR " + (e.stack ?? e); }
await fetch("/answer", { method: "POST", body: text });
</script>""" % os.path.basename(path)


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

    def __init__(self, *args):
        super().__init__(*args, directory=os.path.dirname(path))

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/":
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(PAGE.encode())

    def do_POST(self):
        answer.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
        self.send_response(204)
        self.end_headers()
        done.set()


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
home = tempfile.mkdtemp()
log = os.path.join(home, "log")
with open(log, "w") as out:
    # Chrome's own virtual clock does not wait for WebGPU, so the page answers.
    chrome = subprocess.Popen([browser, "--headless=new", "--no-sandbox", "--user-data-dir=" + home,
        "--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan",
        "--remote-debugging-port=0", "http://127.0.0.1:%d/" % server.server_address[1]], stdout=out, stderr=out)
    answered = done.wait(seconds)
    chrome.terminate()
    try:
        chrome.wait(10)
    except subprocess.TimeoutExpired:
        chrome.kill()
        chrome.wait()
print(answer[0] if answered else "ERROR no answer in %g s\n%s" % (seconds, open(log).read()[-1500:]))
shutil.rmtree(home, ignore_errors=True)
