import serial
import csv
import sys
import time

# =========================
# ตั้งค่า
# =========================
# วิธีใช้:  python collect_csi.py STILL              -> บันทึกเป็น STILL.csv
#           python collect_csi.py STILL STILL_2.csv  -> อัดรอบที่ 2 ของคลาสเดิม (ใช้เทสข้ามรอบได้)
PORT = "COM5"
BAUDRATE = 1000000

CLASS_NAME = sys.argv[1].upper() if len(sys.argv) > 1 else "MOVE"
OUTPUT_FILE = sys.argv[2] if len(sys.argv) > 2 else f"{CLASS_NAME}.csv"
RECORD_TIME = 75

# =========================
# เปิด Serial
# =========================
ser = serial.Serial(PORT, BAUDRATE, timeout=1)
print("Connected to", PORT)
time.sleep(15)
ser.reset_input_buffer()

print("\n==============================")
print("CSI DATA COLLECTION")
print("==============================")
print("Class :", CLASS_NAME)
print("Time  :", RECORD_TIME, "seconds")
print("File  :", OUTPUT_FILE)
print("==============================\n")

start_time = time.time()
total = 0
saved = 0
bad = 0
reboots = 0
last_ts = None

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["timestamp", "label", "rssi", "len", "csi"])

    while time.time() - start_time < RECORD_TIME:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue

        total += 1

        if line.startswith("timestamp"):
            continue

        parts = line.split(",")
        if len(parts) < 5:
            bad += 1
            continue

        try:
            timestamp = int(parts[0])
            label = parts[1]
            rssi = int(parts[2])
            csi_len = int(parts[3])
        except ValueError:
            bad += 1
            continue

        csi_data = parts[4:]
        if len(csi_data) != csi_len:
            bad += 1
            continue

        try:
            for value in csi_data:
                int(value)
        except ValueError:
            bad += 1
            continue

        # timestamp ย้อนกลับ = ESP32 รีบูตกลางการอัด (ข้อมูลช่วงหลังบูตใหม่ ๆ ไม่นิ่ง)
        if last_ts is not None and timestamp < last_ts:
            reboots += 1
            print(f"!!! ESP32 รีบูต (ครั้งที่ {reboots}) ที่แพ็กเกต {saved}")
        last_ts = timestamp

        # label ใช้ชื่อคลาสที่ระบุตอนรันสคริปต์ ไม่พึ่งค่าจาก firmware (กันติดป้ายผิดไฟล์)
        writer.writerow([timestamp, CLASS_NAME, rssi, csi_len, ",".join(csi_data)])
        saved += 1
        print("SAVE", saved, "| RSSI:", rssi, "| CSI:", csi_len)

ser.close()

print("\n==============================")
print("DONE!")
print("==============================")
print("Total lines :", total)
print("Saved       :", saved)
print("Bad packets :", bad)
print("Reboots     :", reboots, "(ถ้า > 0 ควรอัดใหม่ หรือเช็กสาเหตุรีบูต)" if reboots else "")
print("File        :", OUTPUT_FILE)
print("==============================")