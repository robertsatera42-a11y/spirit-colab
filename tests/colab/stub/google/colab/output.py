import urllib.request

from . import _log


def serve_kernel_port_as_iframe(port, path="/", height="420", cache_in_notebook=False):
    # Colab proxies the VM's localhost port into an iframe; here, fetch the page to prove it is served.
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as response:
        page = response.read().decode("utf-8", "replace")
    _log("output.serve_kernel_port_as_iframe", port=port, status=response.status, has_title="<title" in page)
