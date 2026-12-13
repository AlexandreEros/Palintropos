import signal, time, traceback
def _alarm(*a):
    raise TimeoutError("no reply within 45 s")
signal.signal(signal.SIGALRM, _alarm)
signal.alarm(45)
t0 = time.time()
try:
    from google.colab import drive
    drive.mount("/content/drive")
    print("MOUNTED", time.time() - t0)
except BaseException as exc:
    print("DRIVE_MOUNT_FAILED after %.1f s: %r" % (time.time() - t0, exc))
    traceback.print_exc(limit=3)
finally:
    signal.alarm(0)
