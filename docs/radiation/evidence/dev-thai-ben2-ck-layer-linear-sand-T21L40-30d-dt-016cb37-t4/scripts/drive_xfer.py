"""Bulk transfer from a Colab runtime through Google Drive's REST API.

The runtime uploads with a short-lived access token restricted to the
``drive.file`` scope (files this OAuth client created, nothing else in the
Drive), minted here from the Colab CLI's credential; this machine downloads
the same files over www.googleapis.com and checks each one's SHA-256
against the runtime's.

    drive_xfer.py token                    put a fresh drive.file token on the runtime
                                           (/root/.drive_token, mode 600; the call is not logged)
    drive_xfer.py upload REMOTE_PATH ...   upload files from the runtime, print a manifest
    drive_xfer.py download MANIFEST DIR    download and verify here
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, "/home/user/Palintropos/tools/colab")

SCOPE = "https://www.googleapis.com/auth/drive.file"
FOLDER = "palintropos-colab-transfer"
STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colab")


def drive_token():
    import google.auth.transport.requests as tr
    import google.oauth2.credentials as oc
    info = json.load(open(os.path.expanduser("~/.config/colab-cli/adc.json")))
    cred = oc.Credentials.from_authorized_user_info(info, scopes=[SCOPE])
    cred.refresh(tr.Request())
    return cred.token


UPLOAD = r'''
import hashlib, json, os, time, requests
tok = open("/root/.drive_token").read().strip()
H = {"Authorization": "Bearer " + tok}
q = "name = '%s' and mimeType = 'application/vnd.google-apps.folder' and trashed = false" % FOLDER
r = requests.get("https://www.googleapis.com/drive/v3/files", headers=H,
                 params={"q": q, "fields": "files(id)"}); r.raise_for_status()
found = r.json()["files"]
if found:
    folder = found[0]["id"]
else:
    r = requests.post("https://www.googleapis.com/drive/v3/files", headers=H,
                      json={"name": FOLDER, "mimeType": "application/vnd.google-apps.folder"})
    r.raise_for_status(); folder = r.json()["id"]
out = []
for path in PATHS:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    size = os.path.getsize(path)
    t0 = time.time()
    r = requests.post("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
                      headers=dict(H, **{"X-Upload-Content-Length": str(size)}),
                      json={"name": os.path.basename(path), "parents": [folder],
                            "appProperties": {"sha256": h.hexdigest()}})
    r.raise_for_status()
    with open(path, "rb") as f:
        u = requests.put(r.headers["Location"], data=f, headers={"Content-Length": str(size)})
    u.raise_for_status()
    meta = u.json()
    out.append({"path": path, "size": size, "sha256": h.hexdigest(), "drive_id": meta["id"],
                "upload_seconds": round(time.time() - t0, 2)})
print("DRIVE_MANIFEST " + json.dumps({"folder": folder, "files": out}))
'''


def main():
    cmd = sys.argv[1]
    if cmd == "token":
        from colab_http import ColabHttp
        st = json.load(open(os.path.join(STATE, "runtime.json")))
        client = ColabHttp(log_path=None)        # this one call is not logged
        code = ("import os\nfd = os.open('/root/.drive_token', os.O_WRONLY | os.O_CREAT | "
                "os.O_TRUNC, 0o600)\nos.write(fd, %r.encode())\nos.close(fd)\nprint('token written')"
                % drive_token())
        res = client.call("execute_code", {"session": f"{st['runtime']}/sessions/drive",
                                           "executionId": os.urandom(8).hex(), "code": code},
                          timeout=120)
        print(res.structured.get("stdout", "") if not res.failed else "FAILED")
    elif cmd == "upload":
        from colab_run import Driver
        d = Driver(STATE)
        code = UPLOAD.replace("FOLDER", repr(FOLDER)).replace("PATHS", repr(sys.argv[2:]))
        t0 = time.time()
        res = d.execute(code, session="drive")
        line = next((x for x in (res.structured.get("stdout") or "").splitlines()
                     if x.startswith("DRIVE_MANIFEST ")), None)
        if not line:
            print(json.dumps(res.summary())[:2000], file=sys.stderr)
            sys.exit(3)
        man = json.loads(line[len("DRIVE_MANIFEST "):])
        man["call_seconds"] = round(time.time() - t0, 2)
        print(json.dumps(man, indent=1))
    elif cmd == "download":
        import requests
        man = json.load(open(sys.argv[2]))
        dest = sys.argv[3]
        os.makedirs(dest, exist_ok=True)
        H = {"Authorization": "Bearer " + drive_token()}
        for f in man["files"]:
            t0 = time.time()
            r = requests.get(f"https://www.googleapis.com/drive/v3/files/{f['drive_id']}",
                             params={"alt": "media"}, headers=H, stream=True)
            r.raise_for_status()
            h = hashlib.sha256()
            target = os.path.join(dest, os.path.basename(f["path"]))
            with open(target + ".part", "wb") as w:
                for b in r.iter_content(1 << 20):
                    w.write(b)
                    h.update(b)
            if h.hexdigest() != f["sha256"]:
                raise SystemExit(f"{target}: SHA-256 differs")
            os.replace(target + ".part", target)
            f["download_seconds"] = round(time.time() - t0, 2)
            print(json.dumps({"file": target, "size": f["size"],
                              "download_seconds": f["download_seconds"], "sha256_ok": True}))


if __name__ == "__main__":
    main()
