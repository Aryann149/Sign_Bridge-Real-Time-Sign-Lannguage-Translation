"""
camera.py -- handles video capture from DroidCam with automatic
fallback to the laptop's built-in webcam.

Supported sources:

1. USB DroidCam / Windows virtual camera
   CAMERA_SOURCE = 1

2. DroidCam WiFi/network stream
   CAMERA_SOURCE = "http://PHONE_IP:4747/video"

3. Laptop webcam fallback
   FALLBACK_CAMERA_INDEX = 0

For Windows virtual cameras, both Media Foundation (MSMF) and DirectShow
(DSHOW) are tried in that order -- MSMF is tried first since it has
tested cleanly with the USB DroidCam device on this setup, with DSHOW as
an automatic fallback in case a different machine/DroidCam version needs
it instead. Whichever backend actually produces a valid, non-green frame
first is the one that gets used -- the log will tell you which one won.

NOTE: never force cv2.CAP_PROP_FOURCC to MJPG here -- DroidCam's virtual
camera does not actually support MJPG. Forcing it was the original cause
of the raw-colorspace-misread-as-BGR (green-tinted) frames, because
whichever backend was in use would silently keep isOpened() == True and
keep delivering its native raw stream while OpenCV believed it was
receiving BGR/MJPG.
"""

import os
import time
import logging
import socket
from urllib.parse import urlparse

import cv2

import config


logger = logging.getLogger("signbridge.camera")


class CameraError(Exception):
    pass


def _has_green_cast(frame, ratio=1.4):
    """
    Detects the specific green-tinted look that shows up when a raw
    YUY2/NV12 buffer gets misread as BGR (green channel dominates red
    and blue). A normal, correctly-decoded frame's channel means don't
    show this skew. Used as a safety net in addition to the plain
    brightness check, since a green-cast frame is often bright enough
    to pass a mean() > threshold check on its own.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False

    b_mean = float(frame[:, :, 0].mean())
    g_mean = float(frame[:, :, 1].mean())
    r_mean = float(frame[:, :, 2].mean())

    if g_mean < 5:
        return False

    return g_mean > ratio * max(r_mean, 1.0) and g_mean > ratio * max(b_mean, 1.0)


class VideoStream:

    def __init__(
        self,
        source=None,
        width=None,
        height=None,
        connect_timeout=0.5
    ):
        self.source = (
            source
            if source is not None
            else config.CAMERA_SOURCE
        )

        self.width = (
            width
            or config.CAMERA_WIDTH
        )

        self.height = (
            height
            or config.CAMERA_HEIGHT
        )

        self.connect_timeout = connect_timeout

        self.cap = None
        self._used_fallback = False

    # ---------------------------------------------------------
    # Fast network check for DroidCam WiFi
    # ---------------------------------------------------------

    def _is_network_source_reachable(
        self,
        source,
        timeout=0.2
    ):
        """
        Quickly checks whether the IP/port in a DroidCam URL
        is reachable before asking OpenCV to open the stream.
        """

        if not isinstance(source, str):
            return True

        if not source.startswith(
            ("http://", "https://")
        ):
            return True

        try:

            parsed = urlparse(source)

            host = parsed.hostname
            port = parsed.port

            if host is None:
                return True

            if port is None:
                port = (
                    80
                    if parsed.scheme == "http"
                    else 443
                )

            sock = socket.socket(
                socket.AF_INET,
                socket.SOCK_STREAM
            )

            sock.settimeout(timeout)

            result = sock.connect_ex(
                (host, port)
            )

            sock.close()

            return result == 0

        except Exception:

            return False

    # ---------------------------------------------------------
    # Open camera
    # ---------------------------------------------------------

    def open(self):

        self._used_fallback = False

        # -----------------------------------------------------
        # Network DroidCam
        # -----------------------------------------------------

        if isinstance(
            self.source,
            str
        ):

            if not self._is_network_source_reachable(
                self.source,
                timeout=0.2
            ):

                logger.warning(
                    "DroidCam network source is unreachable: %r",
                    self.source
                )

                self.cap = None

            else:

                self.cap = self._try_open_network(
                    self.source
                )

        # -----------------------------------------------------
        # Windows / USB DroidCam camera index
        # -----------------------------------------------------

        else:

            self.cap = self._try_open_camera_index(
                self.source
            )

        # -----------------------------------------------------
        # Fallback to laptop webcam
        # -----------------------------------------------------

        if self.cap is None:

            logger.warning(
                "DroidCam unavailable -- switching to webcam index %d",
                config.FALLBACK_CAMERA_INDEX
            )

            self.cap = self._try_open_camera_index(
                config.FALLBACK_CAMERA_INDEX,
                timeout=0.8
            )

            self._used_fallback = True

        # -----------------------------------------------------
        # Nothing worked
        # -----------------------------------------------------

        if self.cap is None:

            raise CameraError(
                "No camera available. Checked DroidCam source "
                f"{self.source!r} and fallback index "
                f"{config.FALLBACK_CAMERA_INDEX}."
            )

        # -----------------------------------------------------
        # Resolution
        # -----------------------------------------------------

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.width
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.height
        )

        actual_width = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        actual_height = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        logger.info(
            "Camera opened (%s) resolution=%sx%s",
            (
                "fallback webcam"
                if self._used_fallback
                else "DroidCam"
            ),
            actual_width,
            actual_height
        )

        return self

    # ---------------------------------------------------------
    # Open Windows camera index
    # ---------------------------------------------------------

    def _try_open_camera_index(
        self,
        source,
        timeout=None
    ):
        """
        Open a Windows camera/virtual camera.

        Tries MSMF first, then falls back to DirectShow (DSHOW) if MSMF
        doesn't produce a valid, non-green frame within the timeout.
        Whichever backend actually works is logged, so if this ever
        breaks again on a different machine/DroidCam version, the log
        tells you immediately which backend was used instead of having
        to guess.
        """

        if source is None:
            return None

        if not isinstance(
            source,
            int
        ):

            return self._try_open_network(
                source,
                timeout
            )

        timeout = (
            timeout
            if timeout is not None
            else self.connect_timeout
        )

        backends = (
            (cv2.CAP_MSMF, "Media Foundation (MSMF)"),
            (cv2.CAP_DSHOW, "DirectShow (DSHOW)"),
        )

        for backend, backend_name in backends:

            logger.info(
                "Trying Windows camera index %d using %s...",
                source,
                backend_name
            )

            cap = cv2.VideoCapture(
                source,
                backend
            )

            if not cap.isOpened():

                logger.warning(
                    "%s could not open camera index %d.",
                    backend_name,
                    source
                )

                cap.release()

                continue

            cap.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                640
            )

            cap.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                480
            )

            # Log whatever fourcc got negotiated, so if this ever breaks
            # again on a different machine/DroidCam version, the log
            # tells you immediately what format you're actually getting
            # instead of having to guess.
            negotiated_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            fourcc_str = (
                "".join(chr((negotiated_fourcc >> (8 * i)) & 0xFF) for i in range(4))
                if negotiated_fourcc > 0
                else "unknown"
            )
            logger.info("%s negotiated fourcc: %s", backend_name, fourcc_str)

            # Give the driver time to initialize. The first several frames
            # can come back near-black (mean ~4) while the driver's
            # pipeline is still calibrating. We wait until we see a frame
            # with mean brightness > 10 before handing the cap back to
            # the caller.
            time.sleep(0.5)

            if self._wait_for_valid_frame(
                cap,
                timeout=3.0   # give the backend up to 3s to produce a real frame
            ):

                logger.info(
                    "Camera index %d opened successfully using %s.",
                    source,
                    backend_name
                )

                # Flush the remaining stale frames from the buffer.
                # grab() is much faster than read() -- it pulls the frame
                # off the driver queue without decoding it.
                for _ in range(10):
                    cap.grab()

                return cap

            logger.warning(
                "Camera index %d opened via %s but did not provide "
                "a valid frame -- trying next backend.",
                source,
                backend_name
            )

            cap.release()

        return None

    # ---------------------------------------------------------
    # Open network source
    # ---------------------------------------------------------

    def _try_open_network(
        self,
        source,
        timeout=None
    ):

        if source is None:
            return None

        timeout = (
            timeout
            if timeout is not None
            else self.connect_timeout
        )

        cap = cv2.VideoCapture(
            source
        )

        if self._wait_for_valid_frame(
            cap,
            timeout
        ):

            return cap

        cap.release()

        return None

    # ---------------------------------------------------------
    # Wait for valid frame
    # ---------------------------------------------------------

    def _wait_for_valid_frame(
        self,
        cap,
        timeout
    ):
        """
        Wait until OpenCV successfully returns a real frame.

        Merely having cap.isOpened() == True is not enough for
        virtual cameras.
        """

        if cap is None:
            return False

        if not cap.isOpened():
            return False

        start = time.time()

        while (
            time.time() - start
            < timeout
        ):

            try:

                ok, frame = cap.read()

                # --- DIAGNOSTIC LOGGING (remove once green-cast issue is confirmed/fixed) ---
                if ok and frame is not None and frame.size > 0:
                    logger.info(
                        "frame mean=%.1f  B=%.1f G=%.1f R=%.1f",
                        frame.mean(),
                        frame[:, :, 0].mean(),
                        frame[:, :, 1].mean(),
                        frame[:, :, 2].mean()
                    )
                # --- END DIAGNOSTIC LOGGING ---

                if (
                    ok
                    and frame is not None
                    and hasattr(frame, "size")
                    and frame.size > 0
                    and frame.mean() > 10   # reject near-black warmup frames
                    and not _has_green_cast(frame)  # reject raw-YUV-as-BGR frames
                ):

                    return True

                elif ok and frame is not None and _has_green_cast(frame):

                    logger.warning(
                        "Rejected frame with green-cast color skew "
                        "(raw colorspace misread as BGR) -- retrying."
                    )

            except cv2.error as e:

                logger.warning(
                    "Camera frame test failed: %s",
                    e
                )

            except Exception as e:

                logger.warning(
                    "Camera frame test failed: %s",
                    e
                )

            time.sleep(0.05)

        return False

    # ---------------------------------------------------------
    # Close
    # ---------------------------------------------------------

    def close(self):

        if self.cap is not None:

            try:
                self.cap.release()
            except Exception:
                pass

            self.cap = None

    # ---------------------------------------------------------
    # Context manager
    # ---------------------------------------------------------

    def __enter__(self):

        return self.open()

    def __exit__(
        self,
        exc_type,
        exc_val,
        exc_tb
    ):

        self.close()

    # ---------------------------------------------------------
    # Read frame
    # ---------------------------------------------------------

    def read(self):

        if self.cap is None:

            raise CameraError(
                "Camera not opened. Call .open() first."
            )

        try:

            ok, frame = self.cap.read()

        except cv2.error as e:

            logger.warning(
                "OpenCV error reading frame: %s",
                e
            )

            return False, None

        except Exception as e:

            logger.warning(
                "Camera read exception: %s",
                e
            )

            return False, None

        if (
            not ok
            or frame is None
            or not hasattr(frame, "size")
            or frame.size == 0
            or frame.mean() < 5   # drop near-black warmup/corrupt frames
            or _has_green_cast(frame)  # drop raw-YUV-as-BGR corrupt frames
        ):

            return False, None

        # Mirror image for natural signing view.
        frame = cv2.flip(
            frame,
            1
        )

        return True, frame

    # ---------------------------------------------------------
    # Frame generator
    # ---------------------------------------------------------

    def frames(
        self,
        max_consecutive_failures=15
    ):

        consecutive_failures = 0

        while True:

            ok, frame = self.read()

            if not ok:

                consecutive_failures += 1

                if (
                    consecutive_failures
                    >= max_consecutive_failures
                ):

                    logger.warning(
                        "Camera read failed %d times in a row.",
                        consecutive_failures
                    )

                    break

                continue

            consecutive_failures = 0

            yield frame

    # ---------------------------------------------------------
    # Fallback status
    # ---------------------------------------------------------

    @property
    def is_fallback(self):

        return self._used_fallback