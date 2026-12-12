#!/usr/bin/env python3
"""
Сторож матрасика (тепловізор): Raspberry Pi + Seek Thermal CompactPRO.

Два типи зон:
  * "підлога"  — тривога, коли в зоні з'являється тепле тіло;
  * "матрасик" — тривога, коли з зони зникає тепле тіло.
Тривога надсилається через ntfy (застосунок на телефоні батьків) з тепловим знімком.
Налаштування — у браузері: http://<адреса-pi>:8080

Запуск:  python3 matras_thermal.py            (з камерою)
         python3 matras_thermal.py --fake     (симуляція без камери)
"""
import argparse
import io
import json
import logging
import os
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw

log = logging.getLogger("matras")
HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = {
    "zones": [],             # [{x,y,w,h,kind:"floor"|"mattress"}], координати 0..1
    "sens": 6,               # підлога: % зони, що став теплим
    "delay": 2.0,            # підлога: с
    "mattress_min": 3,       # матрасик: тривога, якщо тепла менше цього % зони
    "mattress_delay": 8.0,   # матрасик: с (дитина могла сховатись під ковдру)
    "arm_delay": 15,         # с перед стартом охорони
    "cooldown": 120,         # с паузи після тривоги
    "warm_frac": 0.35,       # частка контрасту "тіло - фон", вище якої піксель теплий
    "min_contrast": 40,      # мінімальний контраст у сирих одиницях камери
    "topic": "",
    "ntfy_server": "https://ntfy.sh",
    "photo": True,
    "notify_camera_fail": True,
    "rotate": 0,             # 0/90/180/270
    "flip": False,
    "armed": False,          # охорона вмикається сама після перезавантаження/збою живлення
}

PALETTE = [(0, 0, 0), (40, 0, 90), (130, 0, 150), (210, 40, 80), (250, 120, 0), (255, 200, 40), (255, 255, 230)]


def make_lut():
    lut = np.zeros((256, 3), np.uint8)
    n = len(PALETTE) - 1
    for i in range(256):
        p = i / 255 * n
        k = min(int(p), n - 1)
        t = p - k
        a, b = PALETTE[k], PALETTE[k + 1]
        lut[i] = [round(a[c] + (b[c] - a[c]) * t) for c in range(3)]
    return lut


LUT = make_lut()


# ---------------------------------------------------------------- камери
class FakeCamera:
    """Симуляція: дитина на матрасику, через roll_at секунд скочується на підлогу."""

    def __init__(self, roll_at=40.0):
        self.t0 = time.time()
        self.roll_at = roll_at
        yy, xx = np.mgrid[0:240, 0:320]
        self.yy, self.xx = yy, xx
        self.base = 8000 + 0.05 * xx + 0.03 * yy
        self.base[24:150, 96:224] += 15          # матрасик трохи теплий
        self.rng = np.random.default_rng(1)

    def open(self):
        pass

    def close(self):
        pass

    def read(self):
        time.sleep(0.11)
        t = time.time() - self.t0
        img = self.base + self.rng.normal(0, 6, self.base.shape)
        if t < self.roll_at:
            cx, cy = 160 + 6 * np.sin(t / 3), 85
        else:
            k = min(1.0, (t - self.roll_at) / 2)
            cx, cy = 160 + (55 - 160) * k, 85 + (190 - 85) * k
        body = ((self.xx - cx) / 28) ** 2 + ((self.yy - cy) / 40) ** 2 < 1
        img[body] += 320
        return img.astype(np.float32)


def open_camera(fake, roll_at):
    if fake:
        return FakeCamera(roll_at)
    from seekpro import SeekPro
    return SeekPro()


# ---------------------------------------------------------------- логіка
class Watcher:
    def __init__(self, cfg_path, fake=False, roll_at=40.0):
        self.cfg_path = cfg_path
        self.cfg = dict(DEFAULTS)
        self.load()
        self.fake, self.roll_at = fake, roll_at
        self.lock = threading.Lock()
        self.state = "idle"           # idle | countdown | armed | paused
        self.until = 0.0
        self.frame = None             # останній кадр 240x320 після повороту
        self.small = None             # 120x160 для аналізу
        self.bg = self.var = None
        self.c_ref = None
        self.levels = []
        self.hit_since = {}           # індекс зони -> час початку порушення
        self.alarms = []
        self.cam_ok = False
        self.cam_error = ""
        self.fps = 0.0
        self.noise = 0.0
        self.cam_fail_sent = False

    # ----- налаштування
    def load(self):
        try:
            with open(self.cfg_path) as f:
                self.cfg.update(json.load(f))
        except FileNotFoundError:
            pass
        except Exception as e:
            log.warning("Не вдалося прочитати %s: %s", self.cfg_path, e)

    def save(self):
        os.makedirs(os.path.dirname(self.cfg_path) or ".", exist_ok=True)
        tmp = self.cfg_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.cfg, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.cfg_path)

    def update_cfg(self, data):
        with self.lock:
            for k, v in data.items():
                if k in DEFAULTS:
                    self.cfg[k] = type(DEFAULTS[k])(v) if not isinstance(DEFAULTS[k], list) else v
            self.save()
            self.bg = None   # поворот/зони могли змінитись

    # ----- керування
    def arm(self):
        with self.lock:
            self.cfg["armed"] = True
            self.save()
            self.state = "countdown"
            self.until = time.time() + self.cfg["arm_delay"]
            self.hit_since = {}

    def disarm(self):
        with self.lock:
            self.cfg["armed"] = False
            self.save()
            self.state = "idle"
            self.hit_since = {}

    def pause(self, sec=120):
        with self.lock:
            self.state = "paused"
            self.until = time.time() + sec
            self.hit_since = {}

    # ----- головний цикл камери
    def run(self):
        cam = None
        while True:
            try:
                cam = open_camera(self.fake, self.roll_at)
                cam.open()
                self.cam_ok, self.cam_error = True, ""
                if self.cam_fail_sent:
                    self.notify("Камера знову працює", photo=False)
                    self.cam_fail_sent = False
                log.info("Камера працює")
                t_last, n = time.time(), 0
                while True:
                    img = cam.read()
                    self.process(img)
                    n += 1
                    if n == 20:
                        now = time.time()
                        self.fps = 20 / (now - t_last)
                        t_last, n = now, 0
            except Exception as e:
                self.cam_ok, self.cam_error = False, str(e)
                log.error("Камера: %s", e)
                if cam:
                    try:
                        cam.close()
                    except Exception:
                        pass
                if not self.cam_fail_sent and self.cfg["notify_camera_fail"] and self.state != "idle":
                    self.notify("Увага: тепловізор не працює (" + str(e)[:80] + ")", photo=False)
                    self.cam_fail_sent = True
                time.sleep(5)

    def orient(self, img):
        r = int(self.cfg["rotate"]) // 90 % 4
        if r:
            img = np.rot90(img, -r)
        if self.cfg["flip"]:
            img = img[:, ::-1]
        return np.ascontiguousarray(img)

    def process(self, img):
        img = self.orient(img)
        h, w = img.shape
        small = img[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
        now = time.time()
        with self.lock:
            self.frame = img
            self.small = small
            cfg = self.cfg
            if self.bg is None or self.bg.shape != small.shape:
                self.bg = small.copy()
                self.var = np.full(small.shape, 25.0, np.float32)
                self.c_ref = None
            med = float(np.median(small))
            contrast_now = max(cfg["min_contrast"], float(np.percentile(small, 99.7)) - med)
            if self.c_ref is None:
                self.c_ref = contrast_now

            # стан: відлік/пауза закінчились -> охорона, фон переучуємо
            if self.state in ("countdown", "paused") and now >= self.until:
                self.state = "armed"
                self.bg = small.copy()
                self.c_ref = contrast_now
                self.hit_since = {}

            sigma = np.sqrt(self.var)
            self.noise = float(np.median(sigma))
            warm_thr = cfg["warm_frac"] * self.c_ref
            warm_new = (small - self.bg) > np.maximum(warm_thr, 4 * sigma)      # для зон "підлога"
            hot_abs = (small - med) > warm_thr                                  # для зон "матрасик"

            hh, ww = small.shape
            levels, mattress_present = [], False
            for z in cfg["zones"]:
                x0, y0 = int(z["x"] * ww), int(z["y"] * hh)
                x1, y1 = max(x0 + 1, int(np.ceil((z["x"] + z["w"]) * ww))), max(y0 + 1, int(np.ceil((z["y"] + z["h"]) * hh)))
                m = warm_new if z.get("kind", "floor") == "floor" else hot_abs
                lv = float(m[y0:y1, x0:x1].mean())
                levels.append(lv)
                if z.get("kind") == "mattress" and lv * 100 >= cfg["mattress_min"]:
                    mattress_present = True
            self.levels = levels

            # контраст "тіло - фон" оновлюємо, лише коли дитина на місці
            has_mattress = any(z.get("kind") == "mattress" for z in cfg["zones"])
            if self.state == "armed" and (mattress_present or not has_mattress) and not any(
                    lv * 100 >= cfg["sens"] for lv, z in zip(levels, cfg["zones"]) if z.get("kind", "floor") == "floor"):
                self.c_ref += (contrast_now - self.c_ref) * 0.002

            # фон: швидко там, де нічого не з'явилось, і дуже повільно під теплим
            a = np.where(warm_new, 0.0005, 0.02).astype(np.float32)
            d = small - self.bg
            self.bg += d * a
            self.var = np.where(warm_new, self.var, self.var + (d * d - self.var) * 0.02)

            alarm_zone = None
            if self.state == "armed":
                for i, (z, lv) in enumerate(zip(cfg["zones"], levels)):
                    if z.get("kind", "floor") == "floor":
                        bad, need = lv * 100 >= cfg["sens"], cfg["delay"]
                    else:
                        bad, need = lv * 100 < cfg["mattress_min"], cfg["mattress_delay"]
                    if bad:
                        self.hit_since.setdefault(i, now)
                        if now - self.hit_since[i] >= need:
                            alarm_zone = (i, z)
                    else:
                        self.hit_since.pop(i, None)
            if alarm_zone:
                self.state, self.until, self.hit_since = "paused", now + cfg["cooldown"], {}
        if alarm_zone:
            self.trigger(*alarm_zone)

    # ----- тривога
    def trigger(self, idx, zone):
        t = datetime.now().strftime("%H:%M:%S")
        what = "Тепле тіло в зоні підлоги" if zone.get("kind", "floor") == "floor" else "Дитини немає на матрасику"
        msg = f"Дитина скотилася з матрасика! {what} (зона {idx + 1}), {t}"
        log.warning(msg)
        entry = {"time": t, "zone": idx + 1, "what": what, "sent": None}
        with self.lock:
            self.alarms.insert(0, entry)
            del self.alarms[50:]
        self.notify(msg, photo=self.cfg["photo"], entry=entry)

    def notify(self, msg, photo=False, entry=None):
        topic = self.cfg["topic"].strip()
        if not topic:
            log.warning("Канал ntfy не задано, сповіщення не надіслано")
            if entry is not None:
                entry["sent"] = False
            return

        def send():
            q = urllib.parse.urlencode({"title": "Сторож матрасика", "priority": "urgent", "tags": "rotating_light"})
            url = self.cfg["ntfy_server"].rstrip("/") + "/" + urllib.parse.quote(topic) + "?" + q
            ok = False
            try:
                if photo:
                    jpg = self.jpeg(scale=2, zones=True)
                    url += "&" + urllib.parse.urlencode({"message": msg, "filename": "thermal.jpg"})
                    req = urllib.request.Request(url, data=jpg, method="PUT")
                else:
                    req = urllib.request.Request(url, data=msg.encode(), method="POST")
                with urllib.request.urlopen(req, timeout=15) as r:
                    ok = 200 <= r.status < 300
            except Exception as e:
                log.error("ntfy: %s", e)
            if entry is not None:
                entry["sent"] = ok
            return ok

        threading.Thread(target=send, daemon=True).start()

    # ----- картинка
    def jpeg(self, scale=1, zones=False):
        with self.lock:
            f = None if self.frame is None else self.frame.copy()
            zs = list(self.cfg["zones"])
            lv = list(self.levels)
        if f is None:
            f = np.zeros((240, 320), np.float32)
        lo, hi = np.percentile(f, 1), np.percentile(f, 99.7)
        g = np.clip((f - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        im = Image.fromarray(LUT[g])
        if scale != 1:
            im = im.resize((im.width * scale, im.height * scale), Image.BILINEAR)
        if zones:
            dr = ImageDraw.Draw(im)
            W, H = im.size
            for i, z in enumerate(zs):
                col = (80, 200, 255) if z.get("kind") == "mattress" else (255, 255, 255)
                dr.rectangle([z["x"] * W, z["y"] * H, (z["x"] + z["w"]) * W, (z["y"] + z["h"]) * H], outline=col, width=2)
                dr.text((z["x"] * W + 4, z["y"] * H + 2), str(i + 1), fill=col)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=80)
        return b.getvalue()

    def status(self):
        with self.lock:
            return {
                "state": self.state,
                "left": max(0, round(self.until - time.time())),
                "levels": [round(v * 100, 1) for v in self.levels],
                "cfg": self.cfg,
                "alarms": self.alarms[:20],
                "cam_ok": self.cam_ok,
                "cam_error": self.cam_error,
                "fps": round(self.fps, 1),
                "contrast": round(self.c_ref or 0, 1),
                "noise": round(self.noise, 1),
                "fake": self.fake,
            }


# ---------------------------------------------------------------- веб
def make_handler(w: Watcher):
    page_path = os.path.join(HERE, "web.html")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                with open(page_path, "rb") as f:
                    self.send(200, f.read(), "text/html; charset=utf-8")
            elif p == "/frame.jpg":
                self.send(200, w.jpeg(), "image/jpeg")
            elif p == "/api/state":
                self.send(200, json.dumps(w.status(), ensure_ascii=False).encode(), "application/json")
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self.send(400, b"bad json", "text/plain")
            p = self.path
            if p == "/api/settings":
                w.update_cfg(data)
            elif p == "/api/arm":
                w.arm()
            elif p == "/api/disarm":
                w.disarm()
            elif p == "/api/pause":
                w.pause(int(data.get("sec", 120)))
            elif p == "/api/test":
                w.notify("Тест: сповіщення від тепловізора працюють", photo=w.cfg["photo"])
            else:
                return self.send(404, b"not found", "text/plain")
            self.send(200, json.dumps(w.status(), ensure_ascii=False).encode(), "application/json")

    return H


def main():
    ap = argparse.ArgumentParser(description="Сторож матрасика: тепловізор Seek CompactPRO")
    ap.add_argument("--config", default=os.environ.get("MATRAS_CONFIG", os.path.expanduser("~/.config/matras-thermal.json")))
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--fake", action="store_true", help="симуляція без камери")
    ap.add_argument("--fake-roll", type=float, default=40, help="через скільки секунд симульована дитина скотиться")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    w = Watcher(a.config, fake=a.fake, roll_at=a.fake_roll)
    threading.Thread(target=w.run, daemon=True).start()
    if w.cfg["armed"] and w.cfg["zones"]:
        log.info("Охорона була увімкнена до перезапуску — вмикаю знову")
        w.arm()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(w))
    log.info("Веб-сторінка: http://%s:%d", a.host, a.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
