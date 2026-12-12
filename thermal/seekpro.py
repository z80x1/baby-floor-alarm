"""
Драйвер Seek Thermal CompactPRO (USB 289d:0011) на pyusb + numpy.

Порт протоколу з libseek-thermal (https://github.com/OpenThermal/libseek-thermal),
MIT License, Copyright (c) 2017 Eavise Research Group.

Камера не дає абсолютної температури: значення — відносні "сирі" одиниці
(більше = тепліше). Для виявлення дитини цього достатньо.
"""
import logging
import time

import numpy as np
import usb.core
import usb.util

log = logging.getLogger("seekpro")

VID, PID = 0x289D, 0x0011
RAW_W, RAW_H = 342, 260
W, H = 320, 240
ROI_X, ROI_Y = 1, 4
REQUEST_SIZE = 13680
RAW_SIZE = RAW_W * RAW_H          # кількість uint16
OFFSET = 0x4000

# команди (bRequest)
TARGET_PLATFORM = 84
SET_OPERATION_MODE = 60
GET_FIRMWARE_INFO = 78
READ_CHIP_ID = 54
SET_FACTORY_SETTINGS_FEATURES = 86
GET_FACTORY_SETTINGS = 88
SET_FIRMWARE_INFO_FEATURES = 85
SET_IMAGE_PROCESSING_MODE = 62
START_GET_IMAGE_TRANSFER = 83

REQ_OUT = 0x41   # vendor | interface | host->device
REQ_IN = 0xC1    # vendor | interface | device->host


class SeekError(Exception):
    pass


class SeekPro:
    def __init__(self, timeout_ms=1000):
        self.timeout = timeout_ms
        self.dev = None
        self.ffc = None            # кадр затвора (flat field)
        self.dead = None           # маска битих пікселів
        self.layers = []           # порядок заповнення битих пікселів

    # ---------- USB ----------
    def _set(self, cmd, data):
        n = self.dev.ctrl_transfer(REQ_OUT, cmd, 0, 0, bytes(data), self.timeout)
        if n != len(data):
            raise SeekError(f"set {cmd}: {n} != {len(data)}")

    def _get(self, cmd, length):
        r = self.dev.ctrl_transfer(REQ_IN, cmd, 0, 0, length, self.timeout)
        if len(r) != length:
            raise SeekError(f"get {cmd}: {len(r)} != {length}")
        return bytes(r)

    def open(self):
        self.dev = usb.core.find(idVendor=VID, idProduct=PID)
        if self.dev is None:
            raise SeekError("Камеру Seek CompactPRO (289d:0011) не знайдено на USB")
        try:
            if self.dev.is_kernel_driver_active(0):
                self.dev.detach_kernel_driver(0)
        except (NotImplementedError, usb.core.USBError):
            pass
        try:
            if self.dev.get_active_configuration().bConfigurationValue != 1:
                self.dev.set_configuration(1)
        except usb.core.USBError:
            self.dev.set_configuration(1)
        usb.util.claim_interface(self.dev, 0)

        last = None
        for attempt in range(3):
            try:
                self._init_cam()
                fid = self._get_frame()
                if fid != 4:
                    raise SeekError(f"перший кадр має id {fid}, очікувався 4")
                self._build_dead_pixels(self._roi())
                self.grab()
                log.info("Камеру відкрито, битих пікселів: %d", int(self.dead.sum()))
                return
            except (SeekError, usb.core.USBError) as e:
                last = e
                log.warning("Ініціалізація, спроба %d: %s", attempt + 1, e)
                time.sleep(0.5)
        raise SeekError(f"не вдалося ініціалізувати камеру: {last}")

    def close(self):
        if self.dev is None:
            return
        for _ in range(3):
            try:
                self._set(SET_OPERATION_MODE, [0, 0])
            except Exception:
                pass
        try:
            usb.util.release_interface(self.dev, 0)
            usb.util.dispose_resources(self.dev)
        except Exception:
            pass
        self.dev = None

    def _init_cam(self):
        try:
            self._set(TARGET_PLATFORM, [0x01])
        except (SeekError, usb.core.USBError):
            # камеру не закрили минулого разу — скидаємо і пробуємо ще
            for _ in range(3):
                try:
                    self._set(SET_OPERATION_MODE, [0, 0])
                except Exception:
                    pass
            self._set(TARGET_PLATFORM, [0x01])
        self._set(SET_OPERATION_MODE, [0x00, 0x00])
        self._get(GET_FIRMWARE_INFO, 4)
        self._get(READ_CHIP_ID, 12)
        self._set(SET_FACTORY_SETTINGS_FEATURES, [0x06, 0x00, 0x08, 0x00, 0x00, 0x00])
        self._get(GET_FACTORY_SETTINGS, 12)
        self._set(SET_FIRMWARE_INFO_FEATURES, [0x17, 0x00])
        self._get(GET_FIRMWARE_INFO, 64)
        self._set(SET_FACTORY_SETTINGS_FEATURES, [0x01, 0x00, 0x00, 0x06, 0x00, 0x00])
        self._get(GET_FACTORY_SETTINGS, 2)
        self._set(SET_FACTORY_SETTINGS_FEATURES, [0x01, 0x00, 0x01, 0x06, 0x00, 0x00])
        self._get(GET_FACTORY_SETTINGS, 2)
        for addr in range(0, 2560, 32):
            self._set(SET_FACTORY_SETTINGS_FEATURES,
                      [0x20, 0x00, addr & 0xFF, (addr >> 8) & 0xFF, 0x00, 0x00])
            self._get(GET_FACTORY_SETTINGS, 64)
        self._set(SET_FIRMWARE_INFO_FEATURES, [0x15, 0x00])
        self._get(GET_FIRMWARE_INFO, 64)
        self._set(SET_IMAGE_PROCESSING_MODE, [0x08, 0x00])
        self._set(SET_OPERATION_MODE, [0x01, 0x00])

    def _get_frame(self):
        self._set(START_GET_IMAGE_TRANSFER, list(RAW_SIZE.to_bytes(4, "little")))
        todo = RAW_SIZE * 2
        buf = bytearray()
        while len(buf) < todo:
            chunk = self.dev.read(0x81, REQUEST_SIZE, self.timeout)
            if len(chunk) == 0:
                raise SeekError("порожній пакет від камери")
            buf += chunk
        self.raw = np.frombuffer(bytes(buf[:todo]), dtype="<u2").reshape(RAW_H, RAW_W)
        return int(self.raw.flat[2])   # id кадру: 4 перший, 1 затвор, 3 зображення

    def _roi(self):
        return self.raw[ROI_Y:ROI_Y + H, ROI_X:ROI_X + W].astype(np.int32)

    def grab(self):
        """Чекає наступний кадр зображення; по дорозі оновлює кадр затвора."""
        for _ in range(40):
            fid = self._get_frame()
            if fid == 3:
                return True
            if fid == 1:
                self.ffc = self._roi()
        raise SeekError("немає кадру зображення після 40 спроб")

    def read(self):
        """Повертає кадр 240×320 float32 (відносна температура)."""
        self.grab()
        img = self._roi()
        if self.ffc is not None:
            img = img + OFFSET - self.ffc
        return self._fix_dead(img.astype(np.float32))

    # ---------- биті пікселі ----------
    def _build_dead_pixels(self, frame):
        f = np.clip(frame, 0, OFFSET - 1)
        hist = np.bincount(f.ravel(), minlength=OFFSET)
        hist[0] = 0
        mode = int(hist.argmax())
        thr = mode - (int(f.max()) - mode)
        self.dead = f <= thr
        # шари: спершу ті, в кого є здорові сусіди, далі — решта
        valid = ~self.dead
        remaining = self.dead.copy()
        self.layers = []
        while remaining.any():
            cnt = _neigh_sum(valid.astype(np.float32))
            sel = remaining & (cnt > 0)
            if not sel.any():
                break
            self.layers.append(sel)
            valid = valid | sel
            remaining &= ~sel

    def _fix_dead(self, img):
        if not self.layers:
            return img
        valid = ~self.dead
        img = img.copy()
        for sel in self.layers:
            v = valid.astype(np.float32)
            s, c = _neigh_sum(img * v), _neigh_sum(v)
            img[sel] = s[sel] / np.maximum(c[sel], 1)
            valid = valid | sel
        return img


def _neigh_sum(a):
    """Сума 4-х сусідів кожного пікселя (без виходу за край)."""
    s = np.zeros_like(a)
    s[1:, :] += a[:-1, :]
    s[:-1, :] += a[1:, :]
    s[:, 1:] += a[:, :-1]
    s[:, :-1] += a[:, 1:]
    return s
