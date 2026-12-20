"""Set up and run FreshScope locally."""

import hashlib
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener, urlopen
import webbrowser
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
VENV = ROOT / ".venv"
NODE_DIR = ROOT / ".node"
NODE_DOWNLOADS = "https://nodejs.org/dist/latest-v22.x"
HOST, PORT = "127.0.0.1", 8000
URL = f"http://{HOST}:{PORT}"


def setup_python():
    python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file() or not (VENV / "pyvenv.cfg").is_file():
        print("Creating the Python virtual environment...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    if not (python.parent / ("pip.exe" if os.name == "nt" else "pip")).is_file():
        subprocess.run([python, "-m", "ensurepip", "--upgrade", "--default-pip"], check=True)
    print("Checking Python dependencies...", flush=True)
    subprocess.run(
        [python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
         "-r", ROOT / "backend" / "requirements.txt"],
        check=True,
    )
    return python


def install_windows_node():
    architecture = {"amd64": "x64", "arm64": "arm64", "x86": "x86"}.get(
        platform.machine().lower()
    )
    if architecture is None:
        raise RuntimeError("Install Node.js 22 or later with npm for this Windows architecture.")

    print("Installing portable Node.js 22...", flush=True)
    with urlopen(f"{NODE_DOWNLOADS}/SHASUMS256.txt", timeout=30) as response:
        checksums = dict(line.split()[::-1] for line in response.read().decode().splitlines())
    suffix = f"-win-{architecture}.zip"
    filename = next((name for name in checksums if name.endswith(suffix)), None)
    if filename is None:
        raise RuntimeError(f"The Node.js download for Windows {architecture} is unavailable.")

    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / filename
        with urlopen(f"{NODE_DOWNLOADS}/{filename}", timeout=30) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != checksums[filename]:
            raise RuntimeError("The Node.js download failed checksum verification.")
        with ZipFile(archive) as package:
            package.extractall(temporary)
        shutil.copytree(Path(temporary) / archive.stem, NODE_DIR, dirs_exist_ok=True)


def find_node(directory=None):
    node = shutil.which("node", path=directory)
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm", path=directory)
    if node and npm:
        try:
            version = subprocess.check_output(
                [node, "--version"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            major = int(version.lstrip("v").split(".")[0])
        except (OSError, ValueError, subprocess.CalledProcessError):
            return None
        if major >= 22:
            return Path(node), npm, version
    return None


def setup_frontend():
    tools = find_node() or find_node(str(NODE_DIR))
    if tools is None:
        if os.name != "nt":
            raise RuntimeError("Install Node.js 22 or later with npm and run the launcher again.")
        install_windows_node()
        tools = find_node(str(NODE_DIR))
        if tools is None:
            raise RuntimeError("The portable Node.js installation is incomplete.")

    node, npm, version = tools
    env = os.environ.copy()
    env["PATH"] = str(node.parent) + os.pathsep + env.get("PATH", "")
    lock_hash = hashlib.sha256((FRONTEND / "package-lock.json").read_bytes()).hexdigest()
    stamp = FRONTEND / "node_modules" / ".freshscope-dependencies"
    dependency_version = f"{version} {lock_hash}"
    if not stamp.is_file() or stamp.read_text() != dependency_version or subprocess.run(
        [npm, "ls", "--depth=0", "--include=dev"], cwd=FRONTEND, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode:
        print("Installing frontend dependencies...", flush=True)
        subprocess.run([npm, "ci", "--include=dev"], cwd=FRONTEND, env=env, check=True)
        stamp.write_text(dependency_version)
    print("Building the frontend...", flush=True)
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, env=env, check=True)


def run_app(python):
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            raise RuntimeError(f"Port {PORT} is already in use. Stop the server using it and try again.")
    except (ConnectionRefusedError, TimeoutError):
        pass

    server = subprocess.Popen(
        [python, "-m", "uvicorn", "backend.main:app", "--host", HOST, "--port", str(PORT)],
        cwd=ROOT,
    )
    try:
        opener = build_opener(ProxyHandler({}))
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"The backend exited during startup with code {server.returncode}.")
            try:
                with opener.open(URL, timeout=1):
                    break
            except (URLError, TimeoutError):
                time.sleep(0.25)
        else:
            raise RuntimeError(f"FreshScope did not become ready at {URL}.")

        print(f"FreshScope is running at {URL}. Press Ctrl+C to stop.", flush=True)
        if not webbrowser.open(URL):
            print(f"Open {URL} in your browser.", flush=True)
        exit_code = server.wait()
        if exit_code:
            raise RuntimeError(f"The backend exited with code {exit_code}.")
    except KeyboardInterrupt:
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait()


def main():
    try:
        if sys.version_info < (3, 10):
            raise RuntimeError("FreshScope requires Python 3.10 or later.")
        python = setup_python()
        setup_frontend()
        run_app(python)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, BadZipFile, subprocess.CalledProcessError) as error:
        print(f"Launcher error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
