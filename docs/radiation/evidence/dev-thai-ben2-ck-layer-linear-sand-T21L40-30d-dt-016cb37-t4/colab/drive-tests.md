# Bringing bulk results back from Colab through Google Drive (13 December 2026)

Tested from a Claude Code cloud container on the T4 runtime of this study,
with the Colab CLI's credential (scopes: `colaboratory`, `drive.file`,
`cloud-platform`, profile) and the quota project used for Colab's API.

| Path | Result (measured) |
| --- | --- |
| `google.colab.drive.mount("/content/drive")` in a kernel reached through `execute_code` | **Does not work.** It blocks in `_message.blocking_request('request_auth', {'authType': 'dfs_ephemeral'})`, waiting for a notebook frontend to propagate Drive credentials; no frontend is attached, and it timed out at the test's 45 s limit (`scripts/drive_mount_test.py`). The Colab CLI's `drivemount` answers that request itself over the kernel websocket and may need a browser consent; the websocket fails from this container (`tools/colab/evidence/colab-http-gpu-2026-12-13`). |
| Drive REST API v3 with a token minted here, narrowed to `drive.file` (only files this OAuth client creates), valid 1 h (`scripts/drive_xfer.py`) | **Blocked by a project setting.** The token was issued with exactly that scope. Drive refused every call with HTTP 403: without a quota project, "The drive.googleapis.com API requires a quota project"; with the Colab quota project, "Google Drive API has not been used in project … or it is disabled". Enabling the Drive API in that project is the owner's decision; it was not changed. No file was created in Drive. |
| `execute_code` base64 chunks (`tools/colab/colab_run.py fetch`) | Works: this study's 16.2 MB in 9.2 min (about 1.8 MB/min), SHA-256 checked, one kernel session. |

Not tested: the Drive path end to end (it needs the API enabled), Cloud
Storage (needs a bucket in a billed project), and whether the runtime's
own credentials could reach Drive.
