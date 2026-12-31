from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import re
class Local(SimpleHTTPRequestHandler):
    def send_head(self):
        if self.headers.get('Host') not in ('localhost:8056','127.0.0.1:8056') or not re.fullmatch(r'/(index.html|app.js|local.json|weights/(manifest.json|model/stages/s[0-9]{2}.bin))?',self.path):
            self.send_error(404)
            return
        if self.path=='/':self.path='/index.html'
        if self.path=='/app.js':self.path='/viewer.bundle.js'
        return super().send_head()
ThreadingHTTPServer(('127.0.0.1',8056),Local).serve_forever()
