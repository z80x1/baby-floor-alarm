#!/bin/sh
# Встановлення на Raspberry Pi OS / Debian / Ubuntu. Запуск: sudo sh install.sh
set -e
cd "$(dirname "$0")"
apt-get update
apt-get install -y python3-numpy python3-pil python3-usb python3-lgpio
getent group gpio >/dev/null || groupadd -r gpio   # служба очікує групу gpio
install -d /opt/matras-thermal
install -m 644 seekpro.py hx711.py matras_thermal.py web.html /opt/matras-thermal/
install -m 644 99-seekthermal.rules /etc/udev/rules.d/
udevadm control --reload-rules && udevadm trigger
install -m 644 matras-thermal.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now matras-thermal
systemctl restart matras-thermal
echo
echo "Готово. Відкрийте на телефоні: http://$(hostname -I | awk '{print $1}'):8080"
echo "Журнал: journalctl -u matras-thermal -f"
