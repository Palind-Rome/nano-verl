"""Serve an isolated acceptance root on an inherited loopback socket."""

import socket
import sys
from pathlib import Path

import uvicorn

from nano_verl.web import create_app

if __name__ == "__main__":
    listener = socket.socket(fileno=int(sys.argv[2]))
    if listener.getsockname()[0] != "127.0.0.1":
        raise ValueError("acceptance server requires a loopback socket")
    app = create_app(Path(sys.argv[1]))
    uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False)).run(
        sockets=[listener]
    )
