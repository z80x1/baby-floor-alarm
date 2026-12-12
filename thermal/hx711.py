"""
HX711 (24-бітний АЦП для тензодатчиків) через lgpio.
Працює на Raspberry Pi 3/4/5 і Zero 2 W (Raspberry Pi OS Bookworm: пакет python3-lgpio).

Підключення за замовчуванням:
  HX711 VCC (і VDD, якщо є) -> 3.3V  (контакт 1)
  HX711 GND                 -> GND   (контакт 30)
  HX711 DT  (DOUT)          -> GPIO5 (контакт 29)
  HX711 SCK (PD_SCK)        -> GPIO6 (контакт 31)
"""
import time


class HX711Error(Exception):
    pass


class HX711:
    def __init__(self, dout=5, sck=6):
        import lgpio
        self.lg = lgpio
        self.dout, self.sck = dout, sck
        self.h = None
        last = None
        for chip in (0, 4):   # Pi 5 на старих ядрах має GPIO на gpiochip4
            try:
                h = lgpio.gpiochip_open(chip)
                lgpio.gpio_claim_input(h, dout)
                lgpio.gpio_claim_output(h, sck, 0)
                self.h = h
                break
            except Exception as e:
                last = e
                try:
                    lgpio.gpiochip_close(h)
                except Exception:
                    pass
        if self.h is None:
            raise HX711Error(f"не вдалося відкрити GPIO: {last}")

    def close(self):
        if self.h is not None:
            try:
                self.lg.gpio_write(self.h, self.sck, 1)   # >60 мкс високий = сон HX711
                self.lg.gpiochip_close(self.h)
            except Exception:
                pass
            self.h = None

    def _read_once(self, timeout=0.5):
        lg, h = self.lg, self.h
        t_end = time.time() + timeout
        while lg.gpio_read(h, self.dout):     # DOUT=0 означає "дані готові"
            if time.time() > t_end:
                raise HX711Error("HX711 не відповідає (перевірте DT/SCK/живлення)")
            time.sleep(0.002)
        v = 0
        for _ in range(24):
            lg.gpio_write(h, self.sck, 1)
            lg.gpio_write(h, self.sck, 0)
            v = (v << 1) | lg.gpio_read(h, self.dout)
        lg.gpio_write(h, self.sck, 1)          # 25-й імпульс: канал A, підсилення 128
        lg.gpio_write(h, self.sck, 0)
        if v & 0x800000:
            v -= 1 << 24
        return v

    def read(self):
        """Медіана трьох вимірів: прибирає збої, коли Linux перериває відлік імпульсів."""
        vals = []
        for _ in range(3):
            v = self._read_once()
            if v in (-1, 0x7FFFFF, -0x800000):   # насичення або збій
                continue
            vals.append(v)
        if not vals:
            raise HX711Error("HX711 повертає лише граничні значення (перевірте тензодатчики)")
        vals.sort()
        return vals[len(vals) // 2]


class FakeHX711:
    """Симуляція: матрац 4 кг + дитина 17 кг, дитина зникає через roll_at секунд."""
    OFFSET, SCALE = 84000, 21500.0

    def __init__(self, roll_at=40.0):
        import random
        self.rnd = random.Random(2)
        self.t0, self.roll_at = time.time(), roll_at

    def close(self):
        pass

    def read(self):
        time.sleep(0.1)
        kg = 4.0 + (17.0 if time.time() - self.t0 < self.roll_at else 0.0)
        return int(self.OFFSET + kg * self.SCALE + self.rnd.gauss(0, 300))
