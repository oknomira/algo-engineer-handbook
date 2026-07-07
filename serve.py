#!/usr/bin/env python3
"""Minimal HTTP server — only serves handbook.html on port 38080."""

from http.server import HTTPServer, BaseHTTPRequestHandler
import os

HANDBOOK = os.path.join(os.path.dirname(__file__), 'handbook.html')

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/', '/handbook.html'):
            if not os.path.exists(HANDBOOK):
                self.send_error(500, 'handbook.html missing')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(os.path.getsize(HANDBOOK)))
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            with open(HANDBOOK, 'rb') as f:
                self.wfile.write(f.read())
        else:
            self.send_error(404, 'Not Found')

    def log_message(self, format, *args):
        pass  # silent

if __name__ == '__main__':
    server = HTTPServer(('0.0.0.0', 38080), Handler)
    print(f'Serving handbook.html on http://0.0.0.0:38080')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
