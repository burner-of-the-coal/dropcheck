"""Audio I/O, PCM24 WAV writing, EBU R128, and in-memory BS.1770 loudness metering.

Pure stdlib + numpy + scipy + ffmpeg subprocess (zero soundfile/pydub dependencies).
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from dropcheck.core.cancel import CancelToken, get_active_cancel_token

DEFAULT_SR = 48000
_PCM24_MAX = 8388607.0
_RE_I = re.compile(r"^\s*I:\s*(-?\d+(?:\.\d+)?|-[iI]nf)\s*LUFS", re.M)
_RE_LRA = re.compile(r"^\s*LRA:\s*(-?\d+(?:\.\d+)?)\s+LU", re.M)
_RE_TP = re.compile(r"^\s*Peak:\s*(-?\d+(?:\.\d+)?|-[iI]nf)\s*dB(?:FS|TP)", re.M)
_RE_FFMPEG_AUDIO_SR = re.compile(r"^\s*Stream\s+#\d+:\d+[^:\n]*:\s*Audio:[^\n]*?,\s*(\d+)\s*Hz", re.M)


@dataclass(frozen=True)
class LoudnessSummary:
    lufs: float
    lra: float
    true_peak_db: float

    @property
    def plr_db(self) -> float:
        if not (math.isfinite(self.lufs) and math.isfinite(self.true_peak_db)):
            return 0.0
        return round(self.true_peak_db - self.lufs, 3)

    def to_dict(self) -> dict[str, float]:
        d = asdict(self)
        d["plr_db"] = self.plr_db
        return d


def require_ffmpeg(exe: str = "ffmpeg") -> str:
    found = shutil.which(exe)
    if found:
        return found
    if exe == "ffmpeg":
        try:
            import imageio_ffmpeg  # type: ignore

            bundled = imageio_ffmpeg.get_ffmpeg_exe()
            if bundled and Path(bundled).exists():
                return bundled
        except Exception:
            pass
    raise RuntimeError(
        f"'{exe}' was not found on PATH. Install ffmpeg (e.g. `brew install ffmpeg` on macOS, "
        "`apt install ffmpeg` on Linux, or `pip install imageio-ffmpeg`) to decode audio and measure EBU R128 loudness."
    )


def ensure_stereo(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.ndim == 2 and arr.shape[1] == 1:
        return np.column_stack([arr[:, 0], arr[:, 0]])
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, :2].copy()
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def to_mono(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr.copy()
    if arr.ndim == 2:
        return np.mean(arr[:, :2], axis=1) if arr.shape[1] >= 2 else arr[:, 0].copy()
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def run_subprocess(
    cmd: list[str],
    *,
    text: bool = False,
    check: bool = True,
    cancel_token: CancelToken | None = None,
) -> subprocess.CompletedProcess:
    """Run an external command via `Popen`, registering it with any active `CancelToken`."""
    tok = cancel_token or get_active_cancel_token()
    if tok is not None:
        tok.check()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=text)
    if tok is not None:
        tok.track(proc)
    try:
        stdout, stderr = proc.communicate()
    finally:
        if tok is not None:
            tok.untrack(proc)
    if tok is not None:
        tok.check()
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def load_audio(
    path: str | Path,
    sr: int = DEFAULT_SR,
    start_s: float | None = None,
    dur_s: float | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> np.ndarray:
    """Decode WAV/FLAC/MP3/AIFF/M4A/Opus to float64 stereo `(N, 2)` at `sr` via ffmpeg."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    exe = require_ffmpeg(ffmpeg_bin)
    cmd = [exe, "-v", "error"]
    if start_s is not None and start_s > 0.0:
        cmd += ["-ss", f"{float(start_s):.6f}"]
    if dur_s is not None and dur_s > 0.0:
        cmd += ["-t", f"{float(dur_s):.6f}"]
    cmd += [
        "-i", str(p),
        "-vn", "-sn", "-dn",
        "-f", "f64le", "-acodec", "pcm_f64le", "-ac", "2", "-ar", str(int(sr)), "pipe:1",
    ]
    proc = run_subprocess(cmd, text=False, check=True)
    if not proc.stdout:
        return np.zeros((0, 2), dtype=np.float64)
    return np.frombuffer(proc.stdout, dtype="<f8").reshape(-1, 2).copy()


def probe_duration_s(path: str | Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return duration in seconds using ffprobe."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    exe = require_ffmpeg(ffprobe_bin)
    cmd = [
        exe, "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(p),
    ]
    proc = run_subprocess(cmd, text=True, check=True)
    return float(proc.stdout.strip())


def probe_sample_rate(
    path: str | Path,
    ffprobe_bin: str = "ffprobe",
    ffmpeg_bin: str = "ffmpeg",
) -> int | None:
    """Return native sample rate in Hz (PCM WAV header -> ffprobe if present -> ffmpeg stderr fallback)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                sr = int(wf.getframerate())
                if sr > 0:
                    return sr
        except (wave.Error, EOFError, OSError):
            pass
    ffprobe_exe = shutil.which(ffprobe_bin)
    if ffprobe_exe:
        cmd = [
            ffprobe_exe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate",
            "-of", "default=noprint_wrappers=1:nokey=1", str(p),
        ]
        proc = run_subprocess(cmd, text=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line.isdigit() and int(line) > 0:
                    return int(line)
    # Fallback via ffmpeg (works in imageio-ffmpeg-only installs where ffprobe is absent)
    ffmpeg_exe = require_ffmpeg(ffmpeg_bin)
    proc_ff = run_subprocess([ffmpeg_exe, "-hide_banner", "-i", str(p)], text=True, check=False)
    if proc_ff.stderr:
        m = _RE_FFMPEG_AUDIO_SR.search(proc_ff.stderr)
        if m:
            sr = int(m.group(1))
            if sr > 0:
                return sr
    return None


def count_native_clipped_samples(
    path: str | Path,
    threshold: float = 0.9999,
    ffmpeg_bin: str = "ffmpeg",
    cancel_token: CancelToken | None = None,
) -> int:
    """Count full-scale clipped samples (`|x| >= threshold`) at the file's native sample rate without resampling."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    exe = require_ffmpeg(ffmpeg_bin)
    tok = cancel_token or get_active_cancel_token()
    if tok is not None:
        tok.check()
    cmd = [
        exe, "-v", "error", "-i", str(p),
        "-vn", "-sn", "-dn",
        "-f", "f64le", "-acodec", "pcm_f64le", "pipe:1",
    ]
    clipped = 0
    rem = b""
    stderr_bytes = b""
    with tempfile.TemporaryFile() as stderr_fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_fh)
        try:
            if tok is not None:
                tok.track(proc)
            assert proc.stdout is not None
            while True:
                if tok is not None:
                    tok.check()
                chunk = proc.stdout.read(262144)
                if not chunk:
                    break
                buf = rem + chunk
                usable = (len(buf) // 8) * 8
                if usable:
                    arr = np.frombuffer(buf[:usable], dtype="<f8")
                    clipped += int(np.sum(np.abs(arr) >= float(threshold)))
                rem = buf[usable:]
            proc.wait()
            stderr_fh.seek(0)
            stderr_bytes = stderr_fh.read()
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            if tok is not None:
                tok.untrack(proc)
    if tok is not None:
        tok.check()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=b"", stderr=stderr_bytes)
    return clipped


def write_pcm24_wav(path: str | Path, x: np.ndarray, sr: int = DEFAULT_SR) -> None:
    """Write 24-bit PCM stereo/mono WAV directly via stdlib wave (zero external encoder deps)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"Expected 1D or (N, C) array, got shape {arr.shape}")
    pcm = np.round(np.clip(arr, -1.0, 1.0) * _PCM24_MAX).astype("<i4")
    raw = pcm.tobytes()
    n_samp = pcm.size
    packed = bytearray(n_samp * 3)
    packed[0::3] = raw[0::4]
    packed[1::3] = raw[1::4]
    packed[2::3] = raw[2::4]
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(int(arr.shape[1]))
        wf.setsampwidth(3)
        wf.setframerate(int(sr))
        wf.writeframes(bytes(packed))


def _parse_ebur128(stderr_text: str) -> LoudnessSummary:
    idx = stderr_text.rfind("Summary:")
    tail = stderr_text[idx:] if idx >= 0 else stderr_text
    mi = _RE_I.search(tail)
    mlra = _RE_LRA.search(tail)
    mtp = _RE_TP.search(tail)
    if not (mi and mlra and mtp):
        raise ValueError(f"Could not parse ffmpeg ebur128 summary:\n{tail}")

    def _num(s: str) -> float:
        return float("-inf") if s.lower() == "-inf" else float(s)

    return LoudnessSummary(
        lufs=_num(mi.group(1)),
        lra=float(mlra.group(1)),
        true_peak_db=_num(mtp.group(1)),
    )


def ebur128(
    source: str | Path | np.ndarray,
    sr: int | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> LoudnessSummary:
    """Measure integrated LUFS, LRA (LU), and 4x oversampled True Peak (dBTP) via ffmpeg ebur128."""
    exe = require_ffmpeg(ffmpeg_bin)
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")
        cmd = [exe, "-nostats", "-i", str(p), "-vn", "-filter_complex", "ebur128=peak=true", "-f", "null", "-"]
        proc = run_subprocess(cmd, text=True, check=True)
        return _parse_ebur128(proc.stderr)
    if sr is None:
        raise ValueError("sr is required when source is an ndarray")
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td) / "ebur128_in.wav"
        write_pcm24_wav(tmp_path, source, sr=int(sr))
        cmd = [exe, "-nostats", "-i", str(tmp_path), "-vn", "-filter_complex", "ebur128=peak=true", "-f", "null", "-"]
        proc = run_subprocess(cmd, text=True, check=True)
        return _parse_ebur128(proc.stderr)


def _kweight_coeffs(sr: float) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    f0 = 1681.974450955533
    g_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    k2 = math.tan(math.pi * f0_2 / sr)
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2.0 * (k2 * k2 - 1.0) / a0_2, (1.0 - k2 / q_2 + k2 * k2) / a0_2])
    return (b1, a1), (b2, a2)


def bs1770_lufs(x_lr: np.ndarray, sr: int = DEFAULT_SR) -> float:
    """Fast in-memory ITU-R BS.1770-4 gated integrated loudness (LUFS) for arbitrary slices."""
    x = ensure_stereo(x_lr)
    (b1, a1), (b2, a2) = _kweight_coeffs(float(sr))
    y = lfilter(b2, a2, lfilter(b1, a1, x, axis=0), axis=0)
    win = int(round(0.400 * sr))
    hop = int(round(0.100 * sr))
    if len(y) < win:
        return float("-inf")
    z = np.array([
        float(np.mean(y[s:s + win, 0] ** 2) + np.mean(y[s:s + win, 1] ** 2))
        for s in range(0, len(y) - win + 1, hop)
    ])
    l_blk = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-24))
    k1 = l_blk > -70.0
    if not np.any(k1):
        return float("-inf")
    gamma = -0.691 + 10.0 * math.log10(float(np.mean(z[k1]))) - 10.0
    k2 = k1 & (l_blk > gamma)
    if not np.any(k2):
        k2 = k1
    return -0.691 + 10.0 * math.log10(float(np.mean(z[k2])))
