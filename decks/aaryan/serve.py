# Serves the deck at http://localhost:8765 and lets its edit mode (E, then Esc)
# write index.html. Only index.html can be written; it listens on this machine only.
import http.server, pathlib

HERE = pathlib.Path(__file__).parent

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=HERE, **k)

    def do_PUT(self):
        if self.path.split('?')[0] not in ('/', '/index.html'):
            return self.send_error(403)
        (HERE / 'index.html').write_bytes(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(204)
        self.end_headers()

http.server.ThreadingHTTPServer(('127.0.0.1', 8765), Handler).serve_forever()
