# SignBridge — Phase 1: Camera + Hand Landmark Pipeline

This is the foundation layer: DroidCam integration, MediaPipe hand
detection, and a talking-avatar TTS module. Dataset collection and the
classifier come next once you confirm this works well on your setup.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

`pyttsx3` on Windows uses SAPI5 and needs nothing extra. `simpleaudio` needs
a C++ build toolchain on some systems — if it fails to install, the avatar
will still run, just silently (a warning gets logged); you can swap in
`playsound` or `pydub` later if needed.

## 2. Connect your phone via DroidCam

**Option A — WiFi (recommended, no cable):**
1. Install "DroidCam" from the Play Store / App Store on your phone.
2. Install the DroidCam Client on your Windows laptop (dev47apps.com).
3. Connect phone and laptop to the **same WiFi network**.
4. Open the DroidCam app on your phone — it displays an IP address and port,
   e.g. `192.168.1.5:4747`.
5. Open `config.py` and set:
   ```python
   CAMERA_SOURCE = "http://192.168.1.5:4747/video"
   ```
   using your phone's actual IP.

**Option B — USB (more stable, lower latency):**
1. Install the DroidCam Client on Windows and enable USB debugging on your
   phone, then connect via USB cable.
2. DroidCam creates a **virtual webcam device** — it won't be a URL, it'll be
   a numbered camera index (like a second webcam).
3. Run `python tools/list_cameras.py` (included) to find which index it is.
4. Set `CAMERA_SOURCE = 2` (or whatever index it found) in `config.py`.

**If neither is connected**, `camera.py` automatically falls back to your
laptop's built-in webcam (index 0) so you can keep developing without your
phone nearby.

## 3. Download the hand landmark model (one-time)

```bash
python setup_model.py
```

This pulls MediaPipe's `hand_landmarker.task` model file (~7MB) into
`models/`. Needed because this project uses MediaPipe's newer **Tasks API**
rather than the older `mp.solutions.hands` API you'll see in most
tutorials — recent mediapipe pip builds for Windows/Python 3.11+ have
broken/removed `mp.solutions` entirely, so Tasks API is the reliable path.

If your network blocks the download, grab the file manually from
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
on any device and place it at `models/hand_landmarker.task`.

## 4. Run the live test

```bash
python main.py
```

You should see your camera feed with the 21-point hand skeleton drawn live,
plus FPS and hand-count debug info in the corner.

- `q` — quit
- `d` — toggle debug overlay
- `s` — save a snapshot to `logs/`

**What to check before moving to Step 4 (dataset collection):**
- FPS should stay reasonably smooth (15+ fps is fine for MediaPipe; DroidCam
  over WiFi typically gives 15-25 fps depending on router quality).
- Hands should be detected consistently at the distance/lighting you plan to
  actually sign at — test this now, not after collecting 1,800 samples.
- If DroidCam WiFi feels laggy, switch to the USB option — it's much lower
  latency and worth the cable for accuracy during data collection.

## 5. Test the talking avatar

```bash
python voice_avatar.py
```

This should speak "Hello, thanks, yes..." out loud while a simple round
avatar face opens/closes its mouth in sync with the audio volume. This is
the module `main.py` will call once a sign is confidently recognized
(hook point noted in the code — not wired in yet since there's no
classifier to trigger it from until Step 7).

## 6. Collect your dataset (fast burst-capture)

```bash
python collect_data.py
```

No manual key-per-frame tedium. Press a sign's number key once, get a
3-second countdown to get your hand in position, then it auto-captures ~60
frames over ~2 seconds while you hold the pose:

- `1` = hello, `2` = thanks, `3` = yes, `4` = no, `5` = please
- `r` = undo the last burst if you messed one up
- `q` = quit and save

**Do 3-4 bursts per sign**, varying your hand's distance/angle slightly
each time (closer, further, tilted) — this is what makes the classifier
generalize instead of memorizing one exact pose. That's ~15-20 bursts
total, roughly 5-10 minutes of actual signing.

## 7. Train the classifier

```bash
python train_model.py
```

Trains a RandomForest on your collected samples, prints accuracy + a
per-sign classification report + confusion matrix, and saves the model to
`models/asl_classifier.joblib`. If accuracy comes back under 85%, it'll
warn you — usually fixed by a couple more bursts per sign.

## 8. Run live recognition

```bash
python recognize.py
```

This is the full pipeline: sign a word, hold it briefly, it commits to a
running sentence shown at the bottom of the screen. Drop your hand for a
moment before signing the next word (that pause is what tells the system
you're done with the current sign, per the stability logic in
`config.py`).

- `space` = speak the current sentence aloud via the avatar
- `c` = clear the sentence
- `d` = toggle debug info (current prediction + confidence)
- `q` = quit

## Bonus: ASL alphabet / fingerspelling

A separate mode for spelling out words letter-by-letter, trained on the
Kaggle "asl-alphabet" image dataset instead of your own collected data —
useful for names or words that don't have a dedicated sign yet.

Unlike the word-sign pipeline, this dataset is raw photos, not landmarks —
`preprocess_asl_alphabet.py` runs each sampled image through MediaPipe first
so the output CSV matches the same feature format `train_model.py` already
expects, and everything downstream (training, live recognition) reuses the
exact same code path as your word signs.

```bash
# 1. Point config.py's ALPHABET_DATASET_DIR at wherever you extracted the
#    dataset (the folder that directly contains A/, B/, C/, ... del/, nothing/, space/)

# 2. Extract landmarks from a sample of images per letter (~5-15 min depending on machine)
python preprocess_asl_alphabet.py

# 3. Train the alphabet classifier (same RandomForest approach, separate model file)
python train_model.py --alphabet

# 4. Test it live
python recognize.py --alphabet
```

**Known limitation worth noting in your report:** real ASL "J" and "Z" are
motion signs (drawn in the air), but this dataset represents them as single
static poses like every other letter — a simplification inherited from the
dataset itself, not something introduced here. Also, fingerspelled letters
currently get spaced like separate words in the sentence buffer rather than
concatenated into one word (e.g. "H E L L O" not "HELLO") — fine for a demo,
worth flagging as a future refinement.

## Project layout

```
signbridge/
├── config.py          # camera source, MediaPipe params, paths, ASL vocab
├── camera.py           # DroidCam / webcam capture with fallback
├── hand_tracker.py     # MediaPipe Tasks API hand detection, drawing, feature extraction
├── setup_model.py      # one-time download of the hand landmark model
├── main.py              # Phase 1 checkpoint: camera + landmark overlay + FPS
├── collect_data.py     # burst-capture dataset collection (word signs)
├── preprocess_asl_alphabet.py  # converts Kaggle alphabet images -> landmarks CSV
├── train_model.py      # trains + evaluates RandomForest (words or --alphabet)
├── recognize.py         # full live pipeline: sign -> sentence -> speech (or --alphabet)
├── voice_avatar.py     # TTS + amplitude-driven lip-sync avatar
├── tools/list_cameras.py
├── data/asl_dataset.csv                 # created by collect_data.py
├── data/asl_alphabet_landmarks.csv      # created by preprocess_asl_alphabet.py
├── models/hand_landmarker.task          # created by setup_model.py
├── models/asl_classifier.joblib         # created by train_model.py
├── models/asl_alphabet_classifier.joblib  # created by train_model.py --alphabet
├── logs/
└── requirements.txt
```

## Next steps (not built yet)

- **Streamlit UI** wrapping `recognize.py` for a more presentable demo
  interface than a bare OpenCV window.
- **Two-way mode**: typed/spoken input displayed back as text.
- **Session transcript logging** to `logs/`.
- **More signs**: add entries to `VOCAB` and `VOCAB_KEYS` in `config.py`,
  re-run `collect_data.py` for the new signs, then `train_model.py` again
  (it retrains on the full dataset each time, old signs included).
