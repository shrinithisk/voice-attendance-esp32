import glob, sys
import serial

def find_port():
    pats = ["/dev/cu.usbserial*", "/dev/cu.SLAB_USBtoUART*", "/dev/cu.wchusbserial*",
            "/dev/ttyUSB*", "/dev/ttyACM*"]
    ports = [p for pat in pats for p in sorted(glob.glob(pat))]
    if not ports:
        sys.exit("ESP32 not found. Plug the USB cable in and try again.")
    return ports[0]

def open_port():
    p = find_port()
    print("ESP32 on", p)
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = p, 921600, 2
    s.dtr = False; s.rts = False   # do not reset the board
    s.open()
    return s

def read_line(s, timeout_lines=200):
    for _ in range(timeout_lines):
        l = s.readline().decode(errors="ignore").strip()
        if l:
            return l
    return ""
