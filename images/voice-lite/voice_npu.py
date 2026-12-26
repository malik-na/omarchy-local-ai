"""Speech recognition on the Snapdragon X2's NPU, by a HexEngine server of its own on loopback."""

import atexit
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import wave

import numpy as np

PORT = 8087
SAMPLE_RATE = 16000
# HexEngine lets go of the NPU after 6 seconds without a request, and takes most of a second to take it back.
IDLE_SECONDS = 5
# It takes up to 81.92 seconds of audio at once, but the model leaves out whole passages well before that.
MAX_SAMPLES = 30 * SAMPLE_RATE


class HexEngine:
  def __init__(self, directory: Path, language: str) -> None:
    self.files = sorted(str(path) for path in directory.iterdir() if path.is_file())
    self.language = language
    self._last_used = time.monotonic()
    self._closing = False
    self._lock = threading.Lock()
    # It looks its models up by name in this folder.
    home = Path("/tmp/hexengine")
    models = home / ".local/share/hex/models"
    models.parent.mkdir(parents=True, exist_ok=True)
    models.unlink(missing_ok=True)
    models.symlink_to(directory.resolve())
    self._process = subprocess.Popen(
      ["hexnpu", "serve", "cohere-nano", "--host", "127.0.0.1", "--port", str(PORT)],
      env={**os.environ, "HOME": str(home)},
    )
    atexit.register(self.close)
    self._wait_until_ready()
    threading.Thread(target=self._exit_with_it, daemon=True).start()

  def _wait_until_ready(self) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
      if self._process.poll() is not None:
        raise RuntimeError(f"HexEngine exited with {self._process.returncode}")
      try:
        if self._request("GET", "/health")[0] == 200:
          return
      except OSError:
        pass
      time.sleep(0.1)
    raise RuntimeError("HexEngine didn't start within a minute")

  def _exit_with_it(self) -> None:
    code = self._process.wait()
    if not self._closing:
      print(f"voice-server: HexEngine exited with {code}", flush=True)
      os._exit(1)

  def _request(self, method: str, path: str, body: bytes = b"", content_type: str = "") -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
    try:
      connection.request(method, path, body, {"Content-Type": content_type} if content_type else {})
      response = connection.getresponse()
      return response.status, response.read()
    finally:
      connection.close()

  def wake(self) -> None:
    """Take the NPU back while the person is still talking."""
    if time.monotonic() - self._last_used > IDLE_SECONDS:
      self._last_used = time.monotonic()
      threading.Thread(target=self._transcribe, args=(np.zeros(SAMPLE_RATE // 2, np.float32),), daemon=True).start()

  def transcribe(self, samples: np.ndarray, sample_rate: int) -> tuple[str, str]:
    if samples.size and sample_rate != SAMPLE_RATE:
      count = round(samples.size * SAMPLE_RATE / sample_rate)
      samples = np.interp(np.arange(count) * sample_rate / SAMPLE_RATE, np.arange(samples.size), samples)
    texts = []
    while samples.size:
      end = samples.size
      if end > MAX_SAMPLES:
        # Split at the quietest tenth of a second in the last ten.
        tail = samples[MAX_SAMPLES - 10 * SAMPLE_RATE:MAX_SAMPLES].reshape(100, -1)
        end = MAX_SAMPLES - (99 - int(np.abs(tail).mean(axis=1).argmin())) * tail.shape[1] - tail.shape[1] // 2
      texts.append(self._transcribe(samples[:end]))
      samples = samples[end:]
    text = " ".join(filter(None, texts))
    return text, self.language if text else ""

  def _transcribe(self, samples: np.ndarray) -> str:
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
      wav.setnchannels(1)
      wav.setsampwidth(2)
      wav.setframerate(SAMPLE_RATE)
      wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    boundary = "voice-server"
    body = b"".join(
      f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
      for name, value in (("language", self.language), ("response_format", "json"))
    ) + (
      f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
      "Content-Type: audio/wav\r\n\r\n"
    ).encode() + audio.getvalue() + f"\r\n--{boundary}--\r\n".encode()
    # One at a time, so that a request's timeout doesn't run while it waits for others.
    with self._lock:
      self._last_used = time.monotonic()
      status, reply = self._request("POST", "/v1/audio/transcriptions", body, f"multipart/form-data; boundary={boundary}")
      self._last_used = time.monotonic()
    if status != 200:
      raise RuntimeError(f"HexEngine returned {status}: {reply[:200].decode(errors='replace')}")
    return str(json.loads(reply)["text"]).strip()

  def close(self) -> None:
    # Never killed: a process that dies holding the NPU can leave it unusable until a reboot.
    self._closing = True
    self._process.terminate()
    try:
      self._process.wait(timeout=5)
    except subprocess.TimeoutExpired:
      print("voice-server: still waiting for HexEngine to let go of the NPU", flush=True)
      self._process.wait()
