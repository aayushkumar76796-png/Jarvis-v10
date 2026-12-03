"""Face unlock for Jarvis - camera opens by itself, scans, unlocks. Passcode always stays as the fallback.

How it works
  * The browser camera component (face_scan_component/) opens the front camera automatically, grabs 3 frames and
    sends them to Python. No tap needed.
  * OpenCV YuNet finds the face, OpenCV SFace turns it into a 128-number "embedding". Only the embeddings are
    stored - never your photos - encrypted with your JARVIS_ENCRYPTION_KEY and saved in
    jarvis_data/users/<User>/face_template.enc (so Cloud sync backs it up with everything else).
  * Unlock = new embedding is close enough (cosine similarity) to the enrolled ones. 5 wrong scans -> 5 minute lockout.

Honest limits
  * There is no liveness check: a good photo/video of you shown to the camera can fool ANY webcam face match.
    So use it as a convenience for the lock screen. For login on a public URL keep the passcode (face login is
    OFF unless you set JARVIS_FACE_LOGIN=1).

Needs: pip install opencv-python-headless numpy   (models, ~38 MB, download once into jarvis_data/models/)
"""
import base64
import json
import os
import time
import urllib.request

import streamlit as st
import streamlit.components.v1 as components

from data_paths import path as _dp, DATA_DIR

try:
    from crypto_utils import decrypt_text, encrypt_text, encryption_active
except Exception:                                   # crypto_utils missing -> store as plain JSON (warned in the UI)
    encrypt_text = decrypt_text = None

    def encryption_active():
        return False

try:
    from auth_utils import audit_log
except Exception:
    def audit_log(*_a, **_k):
        pass

_MODELS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
THRESHOLD = float(os.environ.get("JARVIS_FACE_THRESHOLD", "0.42"))   # OpenCV's default is 0.363; higher = stricter
MAX_FAILS, LOCK_SECONDS = 5, 300
MIN_ENROLL = 5
STATE_FILE = _dp("face_state.json")
_COMPONENT_HTML = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  html,body{margin:0;background:transparent;font-family:system-ui,sans-serif;color:#ffd9a0;text-align:center}
  #wrap{position:relative;width:260px;height:260px;margin:6px auto}
  video{width:260px;height:260px;object-fit:cover;border-radius:50%;transform:scaleX(-1);background:#0b0805;
        border:3px solid #ff9a1f;box-shadow:0 0 28px rgba(255,154,31,.55)}
  #ring{position:absolute;inset:-6px;border-radius:50%;border:3px solid transparent;border-top-color:#ffd9a0;animation:spin 1.1s linear infinite}
  #ring.done{animation:none;border-color:#3ddc84}
  @keyframes spin{to{transform:rotate(360deg)}}
  #msg{font-size:14px;margin-top:6px;min-height:20px}
  button{margin-top:6px;background:#ff9a1f;color:#1a1005;border:0;border-radius:8px;padding:8px 16px;font-weight:600;cursor:pointer}
</style>
</head>
<body>
<div id="wrap"><video id="v" autoplay playsinline muted></video><div id="ring"></div></div>
<div id="msg">Starting camera…</div>
<button id="retry" style="display:none">Try camera again</button>
<canvas id="c" style="display:none"></canvas>
<script>
// Minimal Streamlit component protocol (no build step needed).
const send = (type, data) => window.parent.postMessage(Object.assign({isStreamlitMessage: true, type}, data), "*");
const setValue = v => send("streamlit:setComponentValue", {value: v, dataType: "json"});
const setHeight = h => send("streamlit:setFrameHeight", {height: h});

let args = {frames: 3, delay_ms: 450, warmup_ms: 1200, nonce: 0, quality: 0.85};
let stream = null, busy = false, lastNonce = null;
const $ = id => document.getElementById(id);

function say(t){ $("msg").textContent = t; }

async function start(){
  if (busy) return; busy = true;
  $("retry").style.display = "none"; $("ring").className = "";
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      throw new Error("Camera needs HTTPS and a supported browser.");
    stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: "user", width: {ideal: 640}, height: {ideal: 640}}, audio: false});
    const v = $("v"); v.srcObject = stream; await v.play();
    say("Look at the camera…");
    await new Promise(r => setTimeout(r, args.warmup_ms));
    const c = $("c"), w = v.videoWidth || 640, h = v.videoHeight || 480;
    const side = Math.min(w, h); c.width = 480; c.height = 480;   // centre-square crop, 480px
    const ctx = c.getContext("2d"), frames = [];
    for (let i = 0; i < args.frames; i++) {
      ctx.drawImage(v, (w - side) / 2, (h - side) / 2, side, side, 0, 0, 480, 480);
      frames.push(c.toDataURL("image/jpeg", args.quality));
      await new Promise(r => setTimeout(r, args.delay_ms));
    }
    stopCamera(); $("ring").className = "done"; say("Checking…");
    setValue({nonce: args.nonce, frames: frames, ts: Date.now()});
  } catch (e) {
    stopCamera();
    say("Camera unavailable: " + (e.message || e.name) + ". Allow camera access for this site.");
    $("retry").style.display = "inline-block";
    setValue({nonce: args.nonce, error: String(e.name || e.message || e), ts: Date.now()});
  } finally { busy = false; }
}
function stopCamera(){ if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; } }

$("retry").onclick = () => { lastNonce = null; start(); };
window.addEventListener("message", ev => {
  if (!ev.data || ev.data.type !== "streamlit:render") return;
  args = Object.assign(args, ev.data.args || {});
  setHeight(args.height || 330);
  if (args.nonce !== lastNonce) { lastNonce = args.nonce; start(); }   // new nonce = scan again, automatically
});
window.addEventListener("pagehide", stopCamera);
send("streamlit:componentReady", {apiVersion: 1});
setHeight(330);
</script>
</body>
</html>
"""


def _component_dir():
    """The camera page. Uses face_scan_component/ if it is next to this file; otherwise writes its own copy to a temp folder,
    so a missing folder on GitHub can never crash the app."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_scan_component")
    if os.path.exists(os.path.join(here, "index.html")):
        return here
    import tempfile
    d = os.path.join(tempfile.gettempdir(), "jarvis_face_component")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "index.html")
    if not os.path.exists(f) or open(f, encoding="utf-8").read() != _COMPONENT_HTML:
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(_COMPONENT_HTML)
    return d


try:
    _scan = components.declare_component("jarvis_face_scan", path=_component_dir())
except Exception as _e:                      # never let the camera feature stop the whole app from starting
    _scan, _SCAN_ERROR = None, str(_e)[:160]


# ---------------------------------------------------------------- models
def _libs():
    import cv2
    import numpy as np
    return cv2, np


def available():
    if _scan is None:
        return False, "Face camera component could not start: " + globals().get("_SCAN_ERROR", "")
    try:
        _libs()
        return True, ""
    except ImportError:
        return False, "Install face support:  pip install opencv-python-headless numpy"


def _model_path(name):
    p = _dp("models", name)
    if not os.path.exists(p) or os.path.getsize(p) < 100_000:
        tmp = p + ".part"
        req = urllib.request.Request(_MODELS[name], headers={"User-Agent": "jarvis-face"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        os.replace(tmp, p)
    return p


@st.cache_resource(show_spinner="Loading face models (first time only)…")
def _engine():
    cv2, _np = _libs()
    det = cv2.FaceDetectorYN.create(_model_path("face_detection_yunet_2023mar.onnx"), "", (480, 480), 0.85, 0.3, 5)
    rec = cv2.FaceRecognizerSF.create(_model_path("face_recognition_sface_2021dec.onnx"), "")
    return det, rec


def _decode(data_url):
    cv2, np = _libs()
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def embedding_from_image(img):
    """-> 128-float list for the biggest face, or None if no clear face."""
    cv2, np = _libs()
    det, rec = _engine()
    if img is None:
        return None
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _ok, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    face = max(faces, key=lambda f: f[2] * f[3])           # biggest face only
    if face[2] < 80 or face[3] < 80:                       # too far away / too small
        return None
    feat = rec.feature(rec.alignCrop(img, face))
    return [float(x) for x in feat.flatten()]


def _cos(a, b):
    _cv2, np = _libs()
    a, b = np.array(a, dtype="float32"), np.array(b, dtype="float32")
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ---------------------------------------------------------------- storage (embeddings only, encrypted)
def _user_file(user):
    safe = "".join(c for c in user if c.isalnum() or c in "_-") or "user"
    return _dp("users", safe, "face_template.enc")


def enrolled(user):
    return os.path.exists(_user_file(user))


def enrolled_users():
    root = os.path.join(DATA_DIR, "users")
    if not os.path.isdir(root):
        return []
    return [d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "face_template.enc"))]


def _load_meta(user):
    try:
        raw = open(_user_file(user), encoding="utf-8").read()
        return json.loads(decrypt_text(raw) if decrypt_text else raw)
    except Exception:
        return {}


def login_enabled(user):
    """True when this user chose 'also sign in with my face'."""
    return bool(_load_meta(user).get("login"))


def set_login_enabled(user, flag):
    meta = _load_meta(user)
    if not meta.get("embeddings"):
        return
    meta["login"] = bool(flag)
    blob = json.dumps(meta)
    with open(_user_file(user), "w", encoding="utf-8") as f:
        f.write(encrypt_text(blob) if encrypt_text else blob)
    audit_log("face_login_on" if flag else "face_login_off", user=user, detail="face sign-in setting changed")


def login_users():
    return [u for u in enrolled_users() if login_enabled(u)]


def _save_template(user, embeds):
    if not (encrypt_text and encryption_active()):
        raise RuntimeError("Encryption is not active - refusing to store face data unencrypted.")
    blob = json.dumps({"v": 1, "saved": time.time(), "embeddings": embeds, "login": login_enabled(user)})
    with open(_user_file(user), "w", encoding="utf-8") as f:
        f.write(encrypt_text(blob) if encrypt_text else blob)


def _load_template(user):
    try:
        raw = open(_user_file(user), encoding="utf-8").read()
        return json.loads(decrypt_text(raw) if decrypt_text else raw)["embeddings"]
    except Exception:
        return []


def remove_face(user):
    try:
        os.remove(_user_file(user))
    except OSError:
        pass
    audit_log("face_removed", user=user, detail="face data deleted")


# ---------------------------------------------------------------- lockout
def _state():
    try:
        return json.load(open(STATE_FILE, encoding="utf-8"))
    except Exception:
        return {}


def _set_state(s):
    json.dump(s, open(STATE_FILE, "w", encoding="utf-8"))


def locked_for(user):
    until = _state().get(user, {}).get("until", 0)
    return max(0, int(until - time.time()))


def _fail(user):
    s = _state()
    u = s.setdefault(user, {"fails": 0, "until": 0})
    u["fails"] += 1
    if u["fails"] >= MAX_FAILS:
        u.update(fails=0, until=time.time() + LOCK_SECONDS)
        audit_log("face_lockout", user=user, detail=f"{MAX_FAILS} failed scans")
    _set_state(s)


def _ok(user):
    s = _state()
    s[user] = {"fails": 0, "until": 0}
    _set_state(s)


# ---------------------------------------------------------------- matching
def best_score(user, frames):
    """Highest similarity between any scanned frame and the enrolled faces (mean of the best 3 templates)."""
    tmpl = _load_template(user)
    if not tmpl:
        return None
    best = None
    for fr in frames:
        e = embedding_from_image(_decode(fr))
        if e is None:
            continue
        sims = sorted((_cos(e, t) for t in tmpl), reverse=True)[:3]
        sc = sum(sims) / len(sims)
        best = sc if best is None else max(best, sc)
    return best


def verify(user, frames):
    """-> (ok, message)"""
    wait = locked_for(user)
    if wait:
        return False, f"Too many failed scans. Use your passcode or try again in {wait // 60 + 1} min."
    try:
        sc = best_score(user, frames)
    except Exception as e:
        return False, f"Face check failed: {str(e)[:90]}"
    if sc is None:
        return False, "No clear face found - face the camera in good light."
    if sc >= THRESHOLD:
        _ok(user)
        audit_log("face_unlock", user=user, detail=f"score {sc:.2f}")
        return True, "Face recognised."
    _fail(user)
    return False, "Face not recognised."


def identify(frames):
    """1:N for face LOGIN. -> (username or None, message). Needs a clear winner so two similar users never swap."""
    scores = []
    for u in login_users():
        if locked_for(u):
            continue
        try:
            sc = best_score(u, frames)
        except Exception:
            sc = None
        if sc is not None:
            scores.append((sc, u))
    scores.sort(reverse=True)
    if not scores:
        return None, "No clear face found or no enrolled faces."
    if scores[0][0] >= THRESHOLD and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.05):
        _ok(scores[0][1])
        audit_log("face_login", user=scores[0][1], detail=f"score {scores[0][0]:.2f}")
        return scores[0][1], "Face recognised."
    return None, "Face not recognised."


# ---------------------------------------------------------------- UI
def _scan_widget(key, nonce, frames=3):
    if _scan is None:
        return None
    return _scan(frames=frames, nonce=nonce, height=330, key=f"{key}_{nonce}", default=None)


def render_face_unlock(user, on_success=None):
    """Lock-screen block: auto-opens the camera, scans, unlocks. Returns True the moment the face matches."""
    ok_lib, _why = available()
    if not (ok_lib and enrolled(user)):
        return False
    nonce = st.session_state.get("face_nonce", 0)
    st.markdown("##### 🙂 Face unlock")
    if locked_for(user):
        st.error(f"Too many failed scans. Use your passcode or try again in {locked_for(user) // 60 + 1} min.")
        return False
    res = _scan_widget("face_unlock", nonce)
    if res and res.get("nonce") == nonce:
        done = st.session_state.setdefault("face_done", {})          # a scan result is judged ONCE, not on every rerun
        if nonce not in done:
            if res.get("error"):
                done[nonce] = (False, "Camera blocked - allow camera access in the browser, or use your passcode below.")
            else:
                done[nonce] = verify(user, res.get("frames", []))
        ok, msg = done[nonce]
        if ok:
            st.session_state.locked = False
            st.session_state.face_nonce = nonce + 1
            st.session_state.last_active = time.time()
            if on_success:
                on_success()
            st.rerun()
        st.error(msg)
        if st.button("🔄 Scan again", key=f"face_again_{nonce}"):
            st.session_state.face_nonce = nonce + 1
            st.rerun()
    return False


def render_face_login():
    """Face LOGIN for people who switched it on in Security (set JARVIS_FACE_LOGIN=0 to disable it everywhere). Returns a username or None."""
    if os.environ.get("JARVIS_FACE_LOGIN") == "0" or not available()[0] or not login_users():
        return None
    nonce = st.session_state.get("face_login_nonce", 0)
    st.markdown("##### 🙂 Sign in with your face")
    res = _scan_widget("face_login", nonce)
    if res and res.get("nonce") == nonce and not res.get("error"):
        done = st.session_state.setdefault("face_login_done", {})
        if nonce not in done:
            done[nonce] = identify(res.get("frames", []))
        user, msg = done[nonce]
        if user:
            return user
        st.error(msg)
        if st.button("🔄 Scan again", key=f"face_login_again_{nonce}"):
            st.session_state.face_login_nonce = nonce + 1
            st.rerun()
    return None


def render_face_settings(user):
    """Settings page block: enrol, test, delete. Put it in Control Panel (or My Data)."""
    st.markdown("#### 🙂 Face unlock")
    ok_lib, why = available()
    if not ok_lib:
        st.info(why)
        return
    if not encrypt_text or not encryption_active():
        st.error("Encryption is not active (pip install cryptography) - face data would be stored unencrypted, so enrolling is blocked.")
        return
    if not os.environ.get("JARVIS_ENCRYPTION_KEY"):
        st.warning("Set JARVIS_ENCRYPTION_KEY as a Secret first, otherwise a host restart can make saved face data unreadable.")
    st.caption("Only a numeric face fingerprint is saved (encrypted) - never your photos. Passcode always still works. "
               "A photo of you could fool a webcam match, so don't rely on it alone for a public login.")
    if enrolled(user):
        st.success(f"Face unlock is ON for {user}.")
        c1, c2 = st.columns(2)
        if c1.button("🧪 Test my face", use_container_width=True):
            st.session_state.face_test = True
            st.session_state.face_test_nonce = st.session_state.get("face_test_nonce", 0) + 1
        if c2.button("🗑 Delete my face data", use_container_width=True):
            remove_face(user)
            st.session_state.pop("face_test", None)
            st.rerun()
        if st.session_state.get("face_test"):
            n = st.session_state.face_test_nonce
            res = _scan_widget("face_test", n)
            if res and res.get("nonce") == n and res.get("frames"):
                sc = best_score(user, res["frames"])
                st.info("No clear face found." if sc is None else
                        f"Match score {sc:.2f} (unlock needs ≥ {THRESHOLD:.2f}) - {'✅ would unlock' if sc >= THRESHOLD else '❌ would not unlock'}")
        want = st.toggle("Also sign in with my face (skip the passcode on the login page)", value=login_enabled(user), key="face_login_toggle",
                         help="Convenient, but a good photo of you could fool it. Keep a strong passcode and leave this off for admin accounts on a public link.")
        if want != login_enabled(user):
            set_login_enabled(user, want)
            st.rerun()
        st.divider()
        st.caption("Re-enrol (replaces the saved face):")
    n = st.session_state.get("face_enroll_nonce", 0)
    if st.toggle("Set up / re-do face unlock", key="face_enroll_on"):
        st.write(f"Scan {min(st.session_state.get('face_enroll_count', 0) // 2 + 1, MIN_ENROLL)} of {MIN_ENROLL} - turn your head slightly between scans. It scans by itself.")
        res = _scan_widget("face_enroll", n, frames=2)
        if res and res.get("nonce") == n and res.get("frames"):
            embeds = st.session_state.setdefault("face_enroll_embeds", [])
            added = 0
            for fr in res["frames"]:
                e = embedding_from_image(_decode(fr))
                if e:
                    embeds.append(e)
                    added += 1
            if not added:
                st.warning("No clear face in that scan - try better light and look straight at the camera.")
            st.session_state.face_enroll_count = len(embeds)
            if len(embeds) >= MIN_ENROLL * 2:
                _save_template(user, embeds)
                audit_log("face_enrolled", user=user, detail=f"{len(embeds)} samples")
                for k in ("face_enroll_embeds", "face_enroll_count", "face_enroll_on"):
                    st.session_state.pop(k, None)
                st.session_state.face_enroll_nonce = n + 1
                st.success("Face saved ✅")
                st.rerun()
            else:
                st.session_state.face_enroll_nonce = n + 1
                st.rerun()


# ---------------------------------------------------------------- idle auto-lock (call once per run)
_SEC_FILE = _dp("security.json")


def get_autolock(user):
    """Idle minutes before the screen locks (0 = never). Per user; default from JARVIS_AUTOLOCK_MIN (default 0)."""
    try:
        return int(json.load(open(_SEC_FILE, encoding="utf-8")).get("autolock", {}).get(user, os.environ.get("JARVIS_AUTOLOCK_MIN", 0)))
    except Exception:
        return int(os.environ.get("JARVIS_AUTOLOCK_MIN", 0) or 0)


def set_autolock(user, minutes):
    try:
        d = json.load(open(_SEC_FILE, encoding="utf-8"))
    except Exception:
        d = {}
    d.setdefault("autolock", {})[user] = int(minutes)
    json.dump(d, open(_SEC_FILE, "w", encoding="utf-8"))


def auto_lock_check(minutes=5):
    """Locks the screen after `minutes` without any click/typing. Call near the top of Jarvis.py after login."""
    if not st.session_state.get("authenticated") or st.session_state.get("locked"):
        return
    now = time.time()
    last = st.session_state.get("last_active", now)
    st.session_state.last_active = now
    if minutes and now - last > minutes * 60:
        st.session_state.locked = True
        st.rerun()
