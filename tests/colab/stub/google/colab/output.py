import re
import urllib.request

from . import _log


def serve_kernel_port_as_iframe(port, path="/", height="420", cache_in_notebook=False):
    # Colab proxies the VM's localhost port into an iframe; here, fetch the page to prove it is served.
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as response:
        page = response.read().decode("utf-8", "replace")
    _log("output.serve_kernel_port_as_iframe", port=port, status=response.status, has_title="<title" in page)


def eval_js(script, ignore_result=False, timeout_sec=None):
    # Colab asks the browser; google.colab.kernel.proxyPort(port) returns the proxied URL of the VM's port.
    _log("output.eval_js", script=script)
    match = re.fullmatch(r"google\.colab\.kernel\.proxyPort\((\d+)\)", script)
    return f"https://{match.group(1)}-colab-sim.example/" if match else None


def serve_kernel_port_as_window(port, path="/", anchor_text=None):
    _log("output.serve_kernel_port_as_window", port=port, anchor_text=anchor_text)
