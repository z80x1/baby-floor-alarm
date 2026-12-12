#!/usr/bin/env python3
"""
Сторож матрасика: Raspberry Pi + тепловізор Seek Thermal CompactPRO + ваги (HX711).

Датчики:
  * тепловізор, зона "підлога"  — тривога, коли в зоні з'являється тепле тіло;
  * тепловізор, зона "матрасик" — тривога, коли з зони зникає тепле тіло;
  * ваги під матрацом           — тривога, коли вага дитини зникла.
Поєднання: "any" — будь-який датчик (надійніше), "both" — обидва (менше хибних тривог).
Тривога надсилається через ntfy (застосунок на телефоні батьків).
Налаштування — у браузері: http://<адреса-pi>:8080

Запуск:  python3 matras_thermal.py            (з камерою і вагами)
         python3 matras_thermal.py --fake     (симуляція без обладнання)
"""
import argparse
import collections
import io
import json
import logging
import os
import statistics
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
    # --- датчики і поєднання
    "use_thermal": True,
    "use_weight": False,
    "fusion": "any",         # any | both
    "fusion_window": 15.0,   # с: для "both" обидва датчики мають спрацювати в цьому вікні
    # --- ваги
    "hx_dout": 5,            # GPIO (BCM)
    "hx_sck": 6,
    "w_offset": 0.0,         # сире значення порожнього матраца (тарування)
    "w_scale": 0.0,          # сирих одиниць на 1 кг (0 = не відкалібровано)
    "w_tared": False,
    "presence_kg": 8.0,      # дитина на місці, якщо вага більша за це
    "weight_delay": 4.0,     # с без ваги до тривоги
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


def open_scale(fake, roll_at, dout, sck):
    if fake:
        from hx711 import FakeHX711
        return FakeHX711(roll_at)
    from hx711 import HX711
    return HX711(dout, sck)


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
        self.alarms = []
        # тепловізор
        self.frame = None
        self.bg = self.var = None
        self.c_ref = None
        self.levels = []
        self.hit_since = {}           # індекс зони -> час початку порушення
        self.th_alarm = None          # (індекс, зона), якщо зона порушена досить довго
        self.need_bg_reset = False
        self.cam_ok = False
        self.cam_error = ""
        self.fps = 0.0
        self.noise = 0.0
        self.cam_fail_sent = False
        # ваги
        self.w_hist = collections.deque(maxlen=30)
        self.w_raw = None
        self.w_kg = None
        self.w_ok = False
        self.w_error = ""
        self.w_absent_since = None
        self.w_fail_sent = False
        # поєднання
        self.t_th_last = 0.0
        self.t_w_last = 0.0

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
                if k in DEFAULTS and k not in ("w_offset", "w_scale", "w_tared"):
                    d = DEFAULTS[k]
                    self.cfg[k] = v if isinstance(d, list) else type(d)(v)
            if self.cfg["fusion"] not in ("any", "both"):
                self.cfg["fusion"] = "any"
            self.save()
            self.bg = None   # поворот/зони могли змінитись

    # ----- керування
    def _reset_triggers(self):
        self.hit_since, self.th_alarm, self.w_absent_since = {}, None, None
        self.t_th_last = self.t_w_last = 0.0

    def arm(self):
        with self.lock:
            self.cfg["armed"] = True
            self.save()
            self.state = "countdown"
            self.until = time.time() + self.cfg["arm_delay"]
            self._reset_triggers()

    def disarm(self):
        with self.lock:
            self.cfg["armed"] = False
            self.save()
            self.state = "idle"
            self._reset_triggers()

    def pause(self, sec=120):
        with self.lock:
            self.state = "paused"
            self.until = time.time() + sec
            self._reset_triggers()

    def _tick_state(self, now):
        """Відлік або пауза закінчились -> охорона (викликати під lock)."""
        if self.state in ("countdown", "paused") and now >= self.until:
            self.state = "armed"
            self._reset_triggers()
            self.need_bg_reset = True

    # ----- ваги: тарування і калібрування
    def tare(self):
        with self.lock:
            if len(self.w_hist) < 5:
                return False, "Ваги ще не дали даних"
            self.cfg["w_offset"] = float(statistics.median(list(self.w_hist)[-20:]))
            self.cfg["w_tared"] = True
            self.save()
            return True, "Нуль встановлено. Тепер покладіть відомий вантаж і відкалібруйте."

    def calibrate(self, kg):
        with self.lock:
            if not self.cfg["w_tared"]:
                return False, "Спершу тарування з порожнім матрацом"
            if kg <= 0.5:
                return False, "Вкажіть вагу вантажу (більше 0,5 кг)"
            if len(self.w_hist) < 5:
                return False, "Ваги ще не дали даних"
            scale = (float(statistics.median(list(self.w_hist)[-20:])) - self.cfg["w_offset"]) / kg
            if abs(scale) < 10:
                return False, "Показання майже не змінились. Перевірте підключення тензодатчиків."
            self.cfg["w_scale"] = scale
            self.save()
            return True, f"Відкалібровано: {scale:.0f} одиниць на кг"

    # ----- цикл тепловізора
    def run_camera(self):
        cam = None
        while True:
            if not self.cfg["use_thermal"]:
                if cam:
                    cam.close()
                    cam = None
                self.cam_ok, self.cam_error = False, "вимкнено"
                time.sleep(1)
                continue
            try:
                cam = open_camera(self.fake, self.roll_at)
                cam.open()
                self.cam_ok, self.cam_error = True, ""
                if self.cam_fail_sent:
                    self.notify("Тепловізор знову працює")
                    self.cam_fail_sent = False
                log.info("Тепловізор працює")
                t_last, n = time.time(), 0
                while self.cfg["use_thermal"]:
                    self.process(cam.read())
                    n += 1
                    if n == 20:
                        now = time.time()
                        self.fps = 20 / (now - t_last)
                        t_last, n = now, 0
            except Exception as e:
                self.cam_ok, self.cam_error = False, str(e)
                log.error("Тепловізор: %s", e)
                if cam:
                    try:
                        cam.close()
                    except Exception:
                        pass
                    cam = None
                if not self.cam_fail_sent and self.cfg["notify_camera_fail"] and self.state != "idle":
                    self.notify("Увага: тепловізор не працює (" + str(e)[:80] + ")")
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
            self._tick_state(now)
            self.frame = img
            cfg = self.cfg
            med = float(np.median(small))
            contrast_now = max(cfg["min_contrast"], float(np.percentile(small, 99.7)) - med)
            if self.bg is None or self.bg.shape != small.shape or self.need_bg_reset:
                if self.bg is None or self.bg.shape != small.shape:
                    self.var = np.full(small.shape, 25.0, np.float32)
                self.bg = small.copy()
                self.c_ref = contrast_now
                self.need_bg_reset = False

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

            self.th_alarm = None
            if self.state == "armed":
                for i, (z, lv) in enumerate(zip(cfg["zones"], levels)):
                    if z.get("kind", "floor") == "floor":
                        bad, need = lv * 100 >= cfg["sens"], cfg["delay"]
                    else:
                        bad, need = lv * 100 < cfg["mattress_min"], cfg["mattress_delay"]
                    if bad:
                        self.hit_since.setdefault(i, now)
                        if now - self.hit_since[i] >= need and self.th_alarm is None:
                            self.th_alarm = (i, z)
                    else:
                        self.hit_since.pop(i, None)
            fired = self._evaluate(now)
        if fired:
            self.trigger(fired)

    # ----- цикл ваг
    def run_scale(self):
        hx = None
        kg_f = None
        while True:
            cfg = self.cfg
            if not cfg["use_weight"]:
                if hx:
                    hx.close()
                    hx = None
                self.w_ok, self.w_error, self.w_kg = False, "вимкнено", None
                time.sleep(1)
                continue
            try:
                hx = open_scale(self.fake, self.roll_at, int(cfg["hx_dout"]), int(cfg["hx_sck"]))
                self.w_ok, self.w_error = True, ""
                if self.w_fail_sent:
                    self.notify("Ваги знову працюють")
                    self.w_fail_sent = False
                log.info("Ваги працюють")
                while self.cfg["use_weight"]:
                    raw = hx.read()
                    now = time.time()
                    with self.lock:
                        self.w_raw = raw
                        self.w_hist.append(raw)
                        if self.cfg["w_tared"] and self.cfg["w_scale"]:
                            kg = (raw - self.cfg["w_offset"]) / self.cfg["w_scale"]
                            kg_f = kg if kg_f is None or abs(kg - kg_f) > 3 else kg_f + (kg - kg_f) * 0.3
                            self.w_kg = kg_f
                            # повільна корекція дрейфу нуля, поки матрац порожній
                            if abs(kg_f) < 1.0:
                                self.cfg["w_offset"] += (raw - self.cfg["w_offset"]) * 0.002
                        else:
                            self.w_kg = None
                        self._tick_state(now)
                        fired = self._evaluate(now)
                    if fired:
                        self.trigger(fired)
            except Exception as e:
                self.w_ok, self.w_error = False, str(e)
                log.error("Ваги: %s", e)
                if hx:
                    try:
                        hx.close()
                    except Exception:
                        pass
                    hx = None
                if not self.w_fail_sent and self.cfg["notify_camera_fail"] and self.state != "idle":
                    self.notify("Увага: ваги не працюють (" + str(e)[:80] + ")")
                    self.w_fail_sent = True
                time.sleep(5)

    # ----- поєднання датчиків (викликати під lock)
    def sensors(self):
        th = self.cfg["use_thermal"] and self.cam_ok and bool(self.cfg["zones"])
        w = self.cfg["use_weight"] and self.w_ok and self.cfg["w_tared"] and bool(self.cfg["w_scale"])
        mode = self.cfg["fusion"] if th and w else "any"
        return th, w, mode

    def _evaluate(self, now):
        if self.state != "armed":
            return None
        th_ok, w_ok, mode = self.sensors()
        th = self.th_alarm if th_ok else None
        w_alarm = False
        if w_ok and self.w_kg is not None:
            if self.w_kg < self.cfg["presence_kg"]:
                if self.w_absent_since is None:
                    self.w_absent_since = now
                w_alarm = now - self.w_absent_since >= self.cfg["weight_delay"]
            else:
                self.w_absent_since = None
        if th:
            self.t_th_last = now
        if w_alarm:
            self.t_w_last = now
        if mode == "any":
            fire = bool(th) or w_alarm
        else:
            win = self.cfg["fusion_window"]
            fire = now - self.t_th_last <= win and now - self.t_w_last <= win
        if not fire:
            return None
        reasons = []
        if th or (mode == "both" and now - self.t_th_last <= self.cfg["fusion_window"]):
            i, z = th if th else (None, None)
            if z is not None:
                reasons.append(("тепловізор: тепле тіло на підлозі" if z.get("kind", "floor") == "floor"
                                else "тепловізор: дитини немає на матрасику") + f" (зона {i + 1})")
            else:
                reasons.append("тепловізор")
        if w_alarm or (mode == "both" and now - self.t_w_last <= self.cfg["fusion_window"]):
            reasons.append(f"ваги: на матрасику {max(self.w_kg or 0, 0):.1f} кг")
        self.state, self.until = "paused", now + self.cfg["cooldown"]
        self._reset_triggers()
        return {"reasons": reasons, "photo": th_ok}

    # ----- тривога
    def trigger(self, fired):
        t = datetime.now().strftime("%H:%M:%S")
        what = "; ".join(fired["reasons"])
        msg = f"Дитина скотилася з матрасика! {what}. {t}"
        log.warning(msg)
        entry = {"time": t, "what": what, "sent": None}
        with self.lock:
            self.alarms.insert(0, entry)
            del self.alarms[50:]
        self.notify(msg, photo=self.cfg["photo"] and fired["photo"], entry=entry)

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

        threading.Thread(target=send, daemon=True).start()

    # ----- картинка
    def jpeg(self, scale=1, zones=False):
        with self.lock:
            f = None if self.frame is None else self.frame.copy()
            zs = list(self.cfg["zones"])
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
            th_ok, w_ok, mode = self.sensors()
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
                "weight": {
                    "ok": self.w_ok, "error": self.w_error, "raw": self.w_raw,
                    "kg": None if self.w_kg is None else round(self.w_kg, 2),
                    "absent_for": round(time.time() - self.w_absent_since, 1) if self.w_absent_since else 0,
                },
                "active": {"thermal": th_ok, "weight": w_ok, "mode": mode},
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

        def ok(self, extra=None):
            s = w.status()
            if extra:
                s.update(extra)
            self.send(200, json.dumps(s, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                with open(page_path, "rb") as f:
                    self.send(200, f.read(), "text/html; charset=utf-8")
            elif p == "/frame.jpg":
                self.send(200, w.jpeg(), "image/jpeg")
            elif p == "/api/state":
                self.ok()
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
                w.notify("Тест: сповіщення працюють", photo=w.cfg["photo"] and w.cam_ok)
            elif p == "/api/tare":
                good, msg = w.tare()
                return self.ok({"message": msg, "message_ok": good})
            elif p == "/api/calibrate":
                try:
                    kg = float(data.get("kg", 0))
                except (TypeError, ValueError):
                    kg = 0
                good, msg = w.calibrate(kg)
                return self.ok({"message": msg, "message_ok": good})
            else:
                return self.send(404, b"not found", "text/plain")
            self.ok()

    return H


def main():
    ap = argparse.ArgumentParser(description="Сторож матрасика: тепловізор Seek CompactPRO і ваги HX711")
    ap.add_argument("--config", default=os.environ.get("MATRAS_CONFIG", os.path.expanduser("~/.config/matras-thermal.json")))
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--fake", action="store_true", help="симуляція без обладнання")
    ap.add_argument("--fake-roll", type=float, default=40, help="через скільки секунд симульована дитина скотиться")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    w = Watcher(a.config, fake=a.fake, roll_at=a.fake_roll)
    threading.Thread(target=w.run_camera, daemon=True).start()
    threading.Thread(target=w.run_scale, daemon=True).start()
    if w.cfg["armed"]:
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
