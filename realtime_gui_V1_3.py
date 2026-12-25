from collections import deque
from datetime import datetime
import os
import queue
import threading
import time
import traceback
import tkinter as tk

import joblib
import numpy as np
import serial

from csi_features import (CSI_LEN, FEATURE_NAMES, FEATURE_VERSION, GRID_MS, WARMUP_MS, WINDOW_S,
                          extract_features, make_window, parse_csi_values)

# ==================== 1. ตั้งค่าระบบ ====================
SERIAL_PORT = "COM5"
BAUD_RATE = 1000000

HERE = os.path.dirname(os.path.abspath(__file__))   # หาโมเดลจากโฟลเดอร์ของสคริปต์ ไม่ขึ้นกับว่ารันจากที่ไหน
MODEL_PATH = os.path.join(HERE, "csi_model1.pkl")

PREDICT_EVERY_MS = 100  # ทำนายใหม่ทุก 0.1 วินาที (ตามเวลาของ ESP32) ตรงกับ STEP_MS ตอนเทรน
SMOOTH_N = 10           # เฉลี่ย probability 10 ผลล่าสุด (~1 วินาที) กันสถานะสะบัด
TH_SWITCH = 0.50        # เปลี่ยนสถานะเมื่อคลาสที่นำมี P เฉลี่ย >= ค่านี้ (ต่ำกว่านี้ = คงสถานะเดิม)
BUF_MAX = 600           # เก็บแพ็กเกตล่าสุดไม่เกินนี้ (พอสำหรับ window 1 วินาที ที่ถึง ~500 แพ็กเกต/วินาที)

# ==================== 2. โหลดโมเดล ====================
try:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]

    # กันเอา pkl เก่า (ฟีเจอร์/การตัด window คนละแบบ) มาใช้กับ csi_features.py ใหม่ -> จะทำนายมั่วโดยไม่ error
    if (bundle.get("features") != FEATURE_NAMES or bundle.get("feature_version") != FEATURE_VERSION
            or bundle.get("window_s") != WINDOW_S or bundle.get("grid_ms") != GRID_MS):
        raise ValueError("โมเดลไม่ตรงกับ csi_features.py -> รัน train_csi_model1_1.py ใหม่ก่อน")

    CLASS_NAMES = list(bundle["classes"])           # ["EMPTY", "STILL", "MOVE"] (label = ตำแหน่งในลิสต์)
    if list(model.classes_) != list(range(len(CLASS_NAMES))):
        raise ValueError("classes ในโมเดลไม่ตรงกับรายชื่อคลาส -> รัน train_csi_model1_1.py ใหม่")
    print(f"โหลดโมเดลสำเร็จ ({MODEL_PATH}) | {bundle.get('model_type', '?')} | window={WINDOW_S}s | classes={CLASS_NAMES}")
except Exception as e:
    print(f"เกิดข้อผิดพลาดในการโหลดโมเดล: {e}")
    raise SystemExit(1)


def parse_line(line):
    """บรรทัด serial -> (timestamp, rssi, amps[52]) หรือ None ถ้าไม่ใช่แพ็กเกต len=256 ที่สมบูรณ์"""
    p = line.strip().split(",")
    try:
        ts = int(p[0])
        rssi = int(p[2])
        if int(p[3]) != CSI_LEN:
            return None
        vals = [int(float(x)) for x in p[4:] if x.strip()]
    except (ValueError, IndexError):
        return None
    amps = parse_csi_values(vals)       # None ถ้าจำนวนค่าไม่ครบ 256 (บรรทัดขาด)
    if amps is None:
        return None
    return ts, rssi, amps


class Predictor:
    """รับแพ็กเกตทีละอัน คืนผลเมื่อถึงรอบทำนาย (แยกจาก GUI เพื่อทดสอบง่าย)

    ตัด window ตาม "เวลาของ ESP32" แล้ว resample ด้วย make_window ตัวเดียวกับตอนเทรน
    -> อัตราแพ็กเกตจะเปลี่ยนไปตามสภาพ Wi-Fi ก็ไม่ทำให้ฟีเจอร์เพี้ยน
    """

    def __init__(self):
        self.state = None                           # ยังไม่มีคลาสไหนมั่นใจพอ = ยังไม่รายงาน
        self.last_ts = None
        self.reset()

    def reset(self):
        self.ts = deque(maxlen=BUF_MAX)
        self.amps = deque(maxlen=BUF_MAX)
        self.rssi = deque(maxlen=BUF_MAX)
        self.probs = deque(maxlen=SMOOTH_N)
        self.boot_ts = None                         # เวลาแพ็กเกตแรกหลังบูต (เริ่มนับช่วงอุ่นเครื่อง)
        self.last_pred_ts = None
        self.msg_count = 0

    def _status(self, kind, value):
        self.msg_count += 1                         # ส่งข้อความสถานะทุก ๆ 10 แพ็กเกต ไม่ให้ GUI ถูกยิงถี่เกินไป
        return (kind, value, None) if self.msg_count % 10 == 0 else None

    def push(self, ts, rssi, amps):
        # timestamp ย้อนกลับ = ESP32 รีบูต -> ล้างหน้าต่างทิ้ง ไม่งั้นหน้าต่างจะมีแพ็กเกตจากสองการบูตปนกัน
        rebooted = self.last_ts is not None and ts < self.last_ts
        self.last_ts = ts
        if rebooted:
            self.reset()
            return ("REBOOT", 0, None)

        if self.boot_ts is None:
            self.boot_ts = ts
        if ts - self.boot_ts < WARMUP_MS:           # ทิ้งแพ็กเกตแรกหลังบูต เหมือนตอนเทรน
            return self._status("WARMUP", ts - self.boot_ts)

        self.ts.append(ts)
        self.amps.append(amps)
        self.rssi.append(rssi)
        span = ts - self.ts[0]
        if span < WINDOW_S * 1000:
            return self._status("WAIT", span)
        if self.last_pred_ts is not None and ts - self.last_pred_ts < PREDICT_EVERY_MS:
            return None

        w = make_window(np.array(self.ts), np.array(self.amps), np.array(self.rssi), ts)
        if w is None:                               # แพ็กเกตน้อย/ขาดช่วงนานเกินไป ข้ามรอบนี้
            return None
        self.last_pred_ts = ts

        feat = extract_features(*w).reshape(1, -1)
        p_now = model.predict_proba(feat)[0]        # ความน่าจะเป็นของแต่ละคลาส (ลำดับตาม CLASS_NAMES)
        self.probs.append(p_now)
        avg = np.mean(self.probs, axis=0)           # เฉลี่ยหลายรอบล่าสุด

        k = int(np.argmax(avg))
        if avg[k] >= TH_SWITCH:                     # มั่นใจพอจึงเปลี่ยน ไม่งั้นคงของเดิม (hysteresis)
            self.state = CLASS_NAMES[k]
        return ("PRED", p_now, avg)


# ==================== 3. หน้าจอ GUI (Tkinter) ====================
# (หัวข้อ, คำอธิบาย, สี) ของแต่ละสถานะ
STYLE = {
    "EMPTY": ("EMPTY", "ไม่มีคนในพื้นที่", "#17a2b8"),
    "STILL": ("STILL", "มีคน อยู่นิ่ง", "#d39e00"),
    "MOVE": ("MOVE", "ตรวจพบการเคลื่อนไหว", "#dc3545"),
}


def prob_text(avg):
    return "  |  ".join(f"{n} {p * 100:.0f}%" for n, p in zip(CLASS_NAMES, avg))


class CSIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CSI Presence & Motion Detection (3 คลาส)")
        self.root.geometry("600x560")
        self.root.configure(bg="#2b2b2b")

        tk.Label(root, text="ระบบตรวจจับสถานะด้วยสัญญาณ CSI",
                 font=("Cordia New", 22, "bold"), bg="#2b2b2b", fg="white").pack(pady=12)

        self.status_box = tk.Frame(root, bg="#444444", bd=4, relief=tk.RIDGE)
        self.status_box.pack(fill=tk.BOTH, expand=True, padx=25, pady=8)

        self.status_label = tk.Label(self.status_box, text="กำลังรอข้อมูลจาก ESP32...",
                                     font=("Segoe UI", 32, "bold"), bg="#444444", fg="white")
        self.status_label.pack(expand=True)

        self.sub_label = tk.Label(self.status_box, text="กำลังเริ่มการเชื่อมต่อ...",
                                  font=("Cordia New", 20), bg="#444444", fg="#ffffff")
        self.sub_label.pack(pady=10)

        # แถบความน่าจะเป็นของแต่ละคลาส (ดูได้ว่าโมเดลลังเลระหว่างคลาสไหน)
        bars = tk.Frame(root, bg="#2b2b2b")
        bars.pack(fill=tk.X, padx=25, pady=(4, 12))
        self.bar_fill, self.bar_pct = {}, {}
        for name in CLASS_NAMES:
            row = tk.Frame(bars, bg="#2b2b2b")
            row.pack(fill=tk.X, pady=3)
            tk.Label(row, text=name, width=7, anchor="w", font=("Segoe UI", 12, "bold"),
                     bg="#2b2b2b", fg="white").pack(side=tk.LEFT)
            track = tk.Frame(row, bg="#3d3d3d", height=20)
            track.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
            track.pack_propagate(False)
            fill = tk.Frame(track, bg=STYLE.get(name, ("", "", "#888888"))[2])
            fill.place(relx=0, rely=0, relwidth=0.0, relheight=1.0)
            self.bar_fill[name] = fill
            pct = tk.Label(row, text="--", width=5, anchor="e", font=("Segoe UI", 12),
                           bg="#2b2b2b", fg="#cccccc")
            pct.pack(side=tk.LEFT)
            self.bar_pct[name] = pct

        # Tkinter ไม่ thread-safe: thread อ่าน serial ห้ามแตะ widget ตรง ๆ
        # ให้ส่งผ่านคิว แล้วให้ thread หลักมาหยิบไปแสดงเอง
        self.q = queue.Queue()
        self.root.after(50, self._poll)

    def post(self, status, text, bg_color, avg=None):
        self.q.put((status, text, bg_color, avg))

    def _poll(self):
        last = None
        try:
            while True:
                last = self.q.get_nowait()          # เอาเฉพาะอันล่าสุด ไม่ต้องไล่วาดทุกอัน
        except queue.Empty:
            pass
        if last:
            self.update_ui(*last)
        self.root.after(50, self._poll)

    def update_ui(self, status, text, bg_color, avg=None):
        self.status_box.config(bg=bg_color)
        self.status_label.config(text=status, bg=bg_color)
        self.sub_label.config(text=text, bg=bg_color)
        if avg is not None:
            for name, p in zip(CLASS_NAMES, avg):
                self.bar_fill[name].place_configure(relwidth=float(min(max(p, 0.0), 1.0)))
                self.bar_pct[name].config(text=f"{p * 100:.0f}%")


# ==================== 4. อ่าน Serial ====================
def read_serial_loop(app):
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"เชื่อมต่อ ESP32 บนพอร์ต {SERIAL_PORT} สำเร็จ")
    except Exception as e:
        print(f"ไม่สามารถเปิดพอร์ต {SERIAL_PORT}: {e}")
        app.post("ERROR", f"เชื่อมต่อ {SERIAL_PORT} ไม่สำเร็จ", "#881111")
        return

    ser.reset_input_buffer()
    predictor = Predictor()
    total = used = 0
    t0 = time.time()

    while True:
        try:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            total += 1
            parsed = parse_line(line)
            if parsed is None:
                continue
            used += 1

            out = predictor.push(*parsed)
            if out is None:
                continue

            kind = out[0]
            if kind == "REBOOT":
                print("ตรวจพบ ESP32 รีบูต -> ล้างหน้าต่างและเริ่มสะสมใหม่")
                app.post("WAITING...", "ESP32 รีบูต กำลังเริ่มสะสมข้อมูลใหม่", "#444444")
            elif kind == "WARMUP":
                app.post("WAITING...", f"กำลังอุ่นเครื่อง ({out[1] / 1000:.1f}/{WARMUP_MS / 1000:.1f} วินาที)", "#444444")
            elif kind == "WAIT":
                app.post("WAITING...", f"กำลังสะสมข้อมูล ({out[1] / 1000:.1f}/{WINDOW_S:.1f} วินาที)", "#444444")
            else:
                _, p_now, p_avg = out
                now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                rate = used / max(time.time() - t0, 1e-6)
                print(f"[{now_str}] ตอนนี้: {prob_text(p_now)} | เฉลี่ย: {prob_text(p_avg)} "
                      f"-> {predictor.state} | แพ็กเกตใช้ได้ {used}/{total} ({rate:.0f}/s)")
                if predictor.state is None:
                    app.post("ANALYZING...", "ยังไม่มั่นใจพอ กำลังวิเคราะห์", "#444444", p_avg)
                else:
                    title, text, color = STYLE.get(predictor.state, (predictor.state, "", "#444444"))
                    app.post(title, text, color, p_avg)

        except serial.SerialException as e:
            print(f"พอร์ต serial หลุด: {e}")
            app.post("ERROR", "พอร์ต serial หลุด (ถอดสาย?)", "#881111")
            return
        except Exception:
            traceback.print_exc()
            time.sleep(0.05)


# ==================== 5. รันโปรแกรม ====================
if __name__ == "__main__":
    root = tk.Tk()
    app = CSIApp(root)
    threading.Thread(target=read_serial_loop, args=(app,), daemon=True).start()
    root.mainloop()
