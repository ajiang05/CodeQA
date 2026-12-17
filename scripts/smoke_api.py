"""Start the real HTTP server and check retrieval against a configured index."""

import json
import os
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def main():
    port = int(os.environ.get('CODEQA_SMOKE_PORT', '18765'))
    base = f'http://127.0.0.1:{port}'
    server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'codeqa.api:app',
                               '--host', '127.0.0.1', '--port', str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError(server.stderr.read().decode())
            try:
                with urlopen(base + '/health', timeout=1) as response:
                    health = json.load(response)
                break
            except URLError:
                time.sleep(0.1)
        else:
            raise RuntimeError('API did not become ready')
        assert health['index_loaded'], health
        for mode in ('bm25', 'dense', 'hybrid', 'hybrid-rerank'):
            request = Request(base + '/query', data=json.dumps({
                'question': 'How are Authorization headers removed on redirects?',
                'mode': mode, 'top_k': 3, 'candidates': 10,
            }).encode(), headers={'Content-Type': 'application/json'})
            with urlopen(request, timeout=120) as response:
                payload = json.load(response)
            assert len(payload['results']) == 3, payload
            first = payload['results'][0]['chunk']
            print(f"{mode}: HTTP 200, {first['file_path']}:{first['start_line']}-{first['end_line']}", flush=True)
    finally:
        server.terminate()
        try:
            server.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.communicate()


if __name__ == '__main__':
    main()
