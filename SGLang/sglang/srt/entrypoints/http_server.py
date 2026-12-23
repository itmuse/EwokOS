"""HTTP entrypoint for the EwokOS SGLang subset.

    python3 -m sglang.launch_server --model-path PATH [--port 30000]

(EwokOS execs only ELF images -- no /bin/sh, no shebang -- so the module
form above is the entrypoint, exactly as upstream SGLang is launched.)

Native routes: GET /health, GET /get_model_info, GET /get_server_info,
POST /generate (honours "stream": true as cumulative SSE), POST
/flush_cache.  OpenAI routes: GET /v1/models, POST /v1/completions, POST
/v1/chat/completions (SSE when "stream": true) -- wire shaping reuses the
vLLM subset's protocol helpers.  stdlib http.server.ThreadingHTTPServer:
HTTP threads only parse/serialize; a single global lock serializes every
engine step because the torch subset and KUDA contexts are single-
threaded.  The lock is held per step (not per request), so concurrent
requests share one cache-aware continuous-batching scheduler.
"""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from vllm.entrypoints.openai import protocol

_engine = None
_args = None
_mu = threading.Lock()
_created = 0


class _HTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer whose server_bind skips getsockname()/getfqdn().

    The EwokOS socket layer implements neither getsockname nor ephemeral
    bind(port 0), yet the stdlib TCPServer.server_bind calls getsockname
    and HTTPServer.server_bind calls getfqdn.  The entrypoint always binds
    a concrete host:port, so keep the configured address instead of
    querying it back (same override as the vLLM subset's api_server).
    """

    def server_bind(self):
        if self.allow_reuse_address:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(self.server_address)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


def _drive(rid, on_step=None):
    """Step the shared engine until rid finishes.

    Returns (native_output, [CompletionOutput]) or None when the request
    was aborted elsewhere.  on_step(out, comps) (SSE only) runs outside
    the lock after each step; raising from it aborts the request.
    """
    while True:
        with _mu:
            if _engine.has_unfinished_requests():
                _engine.step()
            req = _engine.requests.get(rid)
            if req is None:
                return None
            out = _engine._output(req)
            comps = [_engine._completion(req.seq)]
            done = out["meta_info"]["finish_reason"] is not None
        if on_step is not None:
            on_step(out, comps)
        if done:
            with _mu:
                _engine.requests.pop(rid, None)
            return out, comps


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # buffered writer: EwokOS send() can short-write, BufferedWriter loops
    wbufsize = -1
    server_version = "ewokos-sglang/0.1"

    def log_message(self, fmt, *args):
        pass

    # -- wire helpers -------------------------------------------------------
    def _json(self, obj, status=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _error(self, err):
        self._json(err.body(), err.status)

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise protocol.ApiError("invalid JSON body")
        if not isinstance(body, dict):
            raise protocol.ApiError("body must be a JSON object")
        return body

    def _sse_open(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, obj):
        self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def _sse_done(self):
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    # -- routes -------------------------------------------------------------
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/get_model_info":
            self._json({"model_path": _args.model_path,
                        "is_generation": True})
        elif self.path == "/get_server_info":
            with _mu:
                self._json(_engine.get_server_info())
        elif self.path == "/v1/models":
            self._json(protocol.model_list(_args.served_model_name, _created))
        else:
            self._error(protocol.ApiError("unknown route %s" % self.path,
                                          404, "invalid_request_error"))

    def do_POST(self):
        if self.path == "/generate":
            self._generate()
        elif self.path == "/flush_cache":
            with _mu:
                flushed = _engine.flush_cache()
            self._json({"success": True, "flushed_pages": flushed})
        elif self.path == "/v1/completions":
            self._openai(chat=False)
        elif self.path == "/v1/chat/completions":
            self._openai(chat=True)
        else:
            self._error(protocol.ApiError("unknown route %s" % self.path,
                                          404, "invalid_request_error"))

    # -- native /generate -----------------------------------------------------
    def _generate(self):
        try:
            body = self._read_body()
            input_ids = body.get("input_ids")
            text = body.get("text")
            if input_ids is not None:
                if not isinstance(input_ids, list) or \
                        not all(isinstance(t, int) for t in input_ids):
                    raise protocol.ApiError("input_ids must be a list of ints")
                ids = list(input_ids)
                prompt = None
            elif isinstance(text, str):
                prompt = text
                ids = _engine.tokenizer.encode(
                    text, add_bos=_engine.tokenizer.bos_id is not None)
            else:
                raise protocol.ApiError("text (string) or input_ids required")
            params = body.get("sampling_params") or {}
            stream = bool(body.get("stream", False))
            rid = "gen-%d" % int(time.time() * 1000)
            with _mu:
                _engine.add_request(rid, ids, params, prompt_text=prompt)
        except protocol.ApiError as e:
            self._error(e)
            return
        except (TypeError, ValueError) as e:
            self._error(protocol.ApiError(str(e)))
            return

        if stream:
            self._sse_open()
            try:
                _drive(rid, lambda out, comps: self._sse(out))
            except (BrokenPipeError, ConnectionResetError, OSError):
                with _mu:
                    _engine.abort_request(rid)
                return
            self._sse_done()
        else:
            driven = _drive(rid)
            if driven is None:
                self._error(protocol.ApiError("request aborted", 500))
                return
            self._json(driven[0])

    # -- OpenAI routes ----------------------------------------------------------
    def _openai(self, chat):
        try:
            body = self._read_body()
            params = protocol.sampling_params(body)
            if chat:
                msgs = protocol.chat_messages(body)
                prompt = _engine.tokenizer.chat(msgs,
                                                add_generation_prompt=True)
            else:
                prompt = protocol.completion_prompt(body)
            ids = _engine.tokenizer.encode(
                prompt, add_bos=_engine.tokenizer.bos_id is not None)
            stream = bool(body.get("stream", False))
            rid = ("chatcmpl-%d" if chat else "cmpl-%d") \
                % int(time.time() * 1000)
            with _mu:
                _engine.add_request(rid, ids, params, prompt_text=prompt)
        except protocol.ApiError as e:
            self._error(e)
            return
        except (TypeError, ValueError) as e:
            self._error(protocol.ApiError(str(e)))
            return

        model_id = _args.served_model_name
        if stream:
            self._openai_stream(chat, rid, ids, model_id)
        else:
            driven = _drive(rid)
            if driven is None:
                self._error(protocol.ApiError("request aborted", 500))
                return
            comps = driven[1]
            if chat:
                resp = protocol.chat_response(rid, model_id, _created,
                                              ids, comps)
            else:
                resp = protocol.completion_response(rid, model_id, _created,
                                                    ids, comps)
            self._json(resp)

    def _openai_stream(self, chat, rid, ids, model_id):
        self._sse_open()
        sent = 0
        if chat:
            self._sse(protocol.chat_chunk(rid, model_id, _created, 0,
                                          {"role": "assistant", "content": ""},
                                          None))

        def on_step(out, comps):
            nonlocal sent
            c = comps[0]
            delta = c.text[sent:]
            sent = len(c.text)
            if not delta and c.finish_reason is None:
                return
            if chat:
                d = {"content": delta} if delta else {}
                self._sse(protocol.chat_chunk(rid, model_id, _created,
                                              0, d, c.finish_reason))
            else:
                self._sse(protocol.completion_chunk(rid, model_id, _created,
                                                    0, delta,
                                                    c.finish_reason))

        try:
            _drive(rid, on_step)
        except (BrokenPipeError, ConnectionResetError, OSError):
            with _mu:
                _engine.abort_request(rid)
            return
        self._sse_done()


def launch(engine, args):
    global _engine, _args, _created
    _engine = engine
    _args = args
    _created = int(time.time())
    srv = _HTTPServer((args.host, args.port), Handler)
    print("sglang server: model=%s device=%s listening on %s:%d"
          % (args.served_model_name, args.device, args.host, args.port),
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0