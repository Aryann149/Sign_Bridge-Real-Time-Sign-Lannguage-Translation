"""
voice_avatar.py

SignBridge 3D avatar speech bridge.

Keeps the existing public API used by recognize_own_words_gru.py:

    speak_with_avatar(text, window_name="SignBridge Avatar", blocking=True)

The GRU recognizer does not need to know anything about the browser.

Flow:

    recognized sentence
        ↓
    pyttsx3
        ↓
    WAV
        ↓
    local avatar server
        ↓
    TalkingHead browser window
        ↓
    HeadAudio
        ↓
    3D avatar speaks
"""

import json
import logging
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import wave

import pyttsx3

logger = logging.getLogger("signbridge.voice_avatar")


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
AVATAR_DIR = os.path.join(PROJECT_DIR, "avatar")

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000

AVATAR_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"

SPEECH_STATE_PATH = os.path.join(
    AVATAR_DIR,
    "speech.json",
)


# ============================================================
# RUNTIME STATE
# ============================================================

_server_process = None
_browser_process = None

_state_lock = threading.Lock()


# ============================================================
# TTS
# ============================================================

def _find_female_voice_id(engine):
    """
    Looks through the installed SAPI5 voices for one flagged as female
    (Windows normally ships "Microsoft Zira" alongside the default
    male "Microsoft David"). Returns the voice id string, or None if
    no female voice is found so the caller can fall back to default.
    """

    voices = engine.getProperty("voices")

    for v in voices:

        # pyttsx3/SAPI5 voices expose gender info either via v.gender
        # or embedded in the name -- check both since it varies by
        # Windows version.
        gender = (getattr(v, "gender", "") or "").lower()
        name = (v.name or "").lower()

        if "female" in gender or "zira" in name:

            return v.id

    return None


def synthesize_to_wav(
    text,
    out_path,
    rate=170,
    voice_index=None,
    voice_gender=None,
):
    """
    Generate speech using offline pyttsx3.

    voice_gender: pass "female" or "male" to auto-pick a matching
    installed voice. Takes priority over voice_index if both given.
    """

    engine = pyttsx3.init()

    try:

        engine.setProperty(
            "rate",
            rate,
        )

        if voice_gender == "female":

            female_id = _find_female_voice_id(engine)

            if female_id is not None:

                engine.setProperty(
                    "voice",
                    female_id,
                )

            else:

                logger.warning(
                    "No female voice found on this system -- "
                    "using default voice instead."
                )

        elif voice_index is not None:

            voices = engine.getProperty(
                "voices"
            )

            if 0 <= voice_index < len(voices):

                engine.setProperty(
                    "voice",
                    voices[voice_index].id,
                )

        engine.save_to_file(
            text,
            out_path,
        )

        engine.runAndWait()

    finally:

        engine.stop()


# ============================================================
# WAV DURATION
# ============================================================

def _wav_duration(wav_path):

    try:

        with wave.open(
            wav_path,
            "rb",
        ) as wf:

            frames = wf.getnframes()
            rate = wf.getframerate()

            if rate <= 0:
                return 0.0

            return frames / float(rate)

    except Exception:

        return 0.0


# ============================================================
# CHECK SERVER
# ============================================================

def _server_is_running():

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    )

    sock.settimeout(0.25)

    try:

        result = sock.connect_ex(
            (
                SERVER_HOST,
                SERVER_PORT,
            )
        )

        return result == 0

    except Exception:

        return False

    finally:

        sock.close()


# ============================================================
# START SERVER
# ============================================================

def _ensure_server():

    global _server_process

    with _state_lock:

        # If our process exists and is alive,
        # the server is already ours.
        if (
            _server_process is not None
            and _server_process.poll() is None
        ):

            return True


        # It may have been started manually.
        if _server_is_running():

            return True


        python_executable = (
            shutil.which("python")
            or shutil.which("py")
        )

        if not python_executable:

            logger.error(
                "Python executable not found."
            )

            return False


        try:

            logger.info(
                "Starting avatar server..."
            )

            creation_flags = 0

            if os.name == "nt":

                creation_flags = (
                    subprocess.CREATE_NO_WINDOW
                )


            _server_process = subprocess.Popen(
                [
                    python_executable,
                    "-m",
                    "http.server",
                    str(SERVER_PORT),
                    "--bind",
                    SERVER_HOST,
                ],

                cwd=AVATAR_DIR,

                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,

                creationflags=creation_flags,
            )


            # Wait for server.
            deadline = time.time() + 5.0

            while time.time() < deadline:

                if _server_is_running():

                    logger.info(
                        "Avatar server ready: %s",
                        AVATAR_URL,
                    )

                    return True

                if (
                    _server_process.poll()
                    is not None
                ):

                    break

                time.sleep(0.1)


            logger.error(
                "Avatar server failed to start."
            )

            return False

        except Exception:

            logger.exception(
                "Failed to start avatar server."
            )

            return False


# ============================================================
# FIND BROWSER
# ============================================================

def _find_browser():

    chrome_candidates = [

        os.path.expandvars(
            r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"
        ),

        os.path.expandvars(
            r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
        ),

        os.path.expandvars(
            r"%LocalAppData%\Google\Chrome\Application\chrome.exe"
        ),
    ]


    edge_candidates = [

        os.path.expandvars(
            r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
        ),

        os.path.expandvars(
            r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
        ),
    ]


    for path in chrome_candidates:

        if os.path.exists(path):

            return path


    for path in edge_candidates:

        if os.path.exists(path):

            return path


    return None


# ============================================================
# OPEN AVATAR WINDOW
# ============================================================

def _open_avatar_window():

    global _browser_process

    with _state_lock:

        # If the browser process that WE started is
        # still alive, don't create another one.
        if (
            _browser_process is not None
            and _browser_process.poll() is None
        ):

            return True


        browser = _find_browser()


        try:

            if browser:

                logger.info(
                    "Opening SignBridge 3D avatar..."
                )


                _browser_process = subprocess.Popen(
                    [
                        browser,

                        "--app=" + AVATAR_URL,

                        "--autoplay-policy=no-user-gesture-required",

                        # Give this app window its own
                        # browser profile/process.
                        "--user-data-dir="
                        + os.path.join(
                            AVATAR_DIR,
                            ".avatar_browser",
                        ),

                        "--window-size=500,700",
                    ],

                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )


                return True


            # Fallback: Windows default browser.
            import webbrowser

            webbrowser.open(
                AVATAR_URL
            )

            # We cannot track a default-browser process,
            # so leave _browser_process as None.
            return True


        except Exception:

            logger.exception(
                "Could not open avatar window."
            )

            _browser_process = None

            return False


# ============================================================
# ENSURE AVATAR WINDOW
# ============================================================

def _ensure_avatar_window():

    if not _ensure_server():

        return False


    # If our browser process was closed,
    # poll() will no longer be None.
    #
    # Therefore the next speech request automatically
    # creates a fresh avatar window.

    return _open_avatar_window()


# ============================================================
# SEND SPEECH REQUEST
# ============================================================

def _notify_browser(
    wav_path,
    text,
):

    request = {

        "id": str(
            time.time_ns()
        ),

        "text": text,

        "audio": os.path.basename(
            wav_path
        ),

        "created": time.time(),
    }


    fd, temp_path = tempfile.mkstemp(
        prefix="speech_",
        suffix=".json",
        dir=AVATAR_DIR,
        text=True,
    )


    try:

        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                request,
                f,
            )


        os.replace(
            temp_path,
            SPEECH_STATE_PATH,
        )


    except Exception:

        try:

            os.remove(
                temp_path
            )

        except OSError:

            pass


        raise


# ============================================================
# PUBLIC API
# ============================================================

def speak_with_avatar(
    text,
    window_name="SignBridge Avatar",
    blocking=True,
):

    if not text:

        return


    text = str(
        text
    ).strip()


    if not text:

        return


    if not os.path.isdir(
        AVATAR_DIR
    ):

        logger.error(
            "Avatar directory does not exist: %s",
            AVATAR_DIR,
        )

        return


    try:

        # ------------------------------------------------------
        # START / REOPEN AVATAR
        # ------------------------------------------------------

        if not _ensure_avatar_window():

            logger.error(
                "Could not start 3D avatar."
            )

            return


        # ------------------------------------------------------
        # GENERATE TTS
        # ------------------------------------------------------

        timestamp = time.time_ns()

        wav_name = (
            f"signbridge_tts_{timestamp}.wav"
        )

        wav_path = os.path.join(
            AVATAR_DIR,
            wav_name,
        )


        logger.info(
            "Generating speech: %s",
            text,
        )


        synthesize_to_wav(
            text,
            wav_path,
            rate=170,
            voice_gender="female",
        )


        if not os.path.exists(
            wav_path
        ):

            raise RuntimeError(
                "pyttsx3 did not create WAV."
            )


        duration = _wav_duration(
            wav_path
        )


        # ------------------------------------------------------
        # SEND TO BROWSER
        # ------------------------------------------------------

        _notify_browser(
            wav_path,
            text,
        )


        logger.info(
            "Avatar speaking: %s",
            text,
        )


        # ------------------------------------------------------
        # PRESERVE EXISTING BLOCKING BEHAVIOR
        # ------------------------------------------------------

        if (
            blocking
            and duration > 0
        ):

            time.sleep(
                duration + 0.25
            )


    except Exception:

        logger.exception(
            "3D avatar speech failed: %r",
            text,
        )

        # Never crash the recognizer because
        # the avatar failed.


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    speak_with_avatar(
        "Hello. This is the SignBridge three D avatar."
    )