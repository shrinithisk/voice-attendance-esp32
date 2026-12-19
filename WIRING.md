# Wiring (ESP32 DevKit — Right-Side Pins Only)

| Part | Pin on part | ESP32 pin (board label) |
|---|---|---|
| INMP441 mic | VDD | 3.3V (`3V3`) |
| | GND | GND |
| | L/R | 3.3V (`3V3`) |
| | WS | GPIO 19 (`D19`) |
| | SCK | GPIO 18 (`D18`) |
| | SD | GPIO 23 (`D23`) |
| OLED 0.96" | VCC | 3.3V (`3V3`) |
| | GND | GND |
| | SDA | GPIO 21 (`D21`) |
| | SCL | GPIO 22 (`D22`) |
| MODE button | one leg → GPIO 17 (`TX2`), other leg → GND |
| YES button | one leg → GPIO 16 (`RX2`), other leg → GND |
| NO button | one leg → GPIO 4 (`D4`), other leg → GND |

- Mic and OLED on **3.3V only** (not 5V/VIN).
- Buttons: use diagonal legs across the button so it actually switches.
- Check: hold MODE while plugging USB → test screen shows mic bar + button states.
