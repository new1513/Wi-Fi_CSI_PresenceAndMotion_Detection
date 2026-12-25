"""
csi_features.py -- ตัวเดียวที่ใช้ร่วมกันทั้งตอนเทรนและตอน realtime
(ถ้าสองฝั่งใช้นิยามฟีเจอร์/การตัด window ไม่ตรงกัน โมเดลจะทำนายเพี้ยนโดยไม่ error)
"""
import numpy as np

CSI_LEN = 256                    # แพ็กเกต HT20: 128 subcarrier x (imag, real) = 256 ค่า
VALID_SC = np.r_[1:27, 38:64]    # LLTF 64 subcarrier ตัดตัวว่าง (0, 27-37) เหลือ 52 ตัวที่มีสัญญาณจริง

# ---- window ตาม "เวลาจริง" ไม่ใช่ตามจำนวนแพ็กเกต ----
# อัตราแพ็กเกตของแต่ละการอัดต่างกัน (~76-100 แพ็กเกต/วินาที) window "100 แพ็กเกต" จึงยาวไม่เท่ากัน
# และฟีเจอร์ประเภท "ต่างจากแพ็กเกตก่อนหน้า" ก็เปลี่ยนตามระยะห่างเวลา -> ตัดตามเวลาแล้ว resample เป็นกริดคงที่
WINDOW_S = 1.0                   # ความยาว window (วินาที)
GRID_MS = 20                     # ระยะห่างกริด resample (ms) ~ ระยะห่างแพ็กเกตที่ช้าที่สุดที่เจอบ่อย (p90 ~ 20 ms)
GRID_N = int(WINDOW_S * 1000 / GRID_MS)
MIN_PACKETS = 30                 # window ที่มีแพ็กเกตจริงน้อยกว่านี้ถือว่าข้อมูลขาด ไม่ทำนาย
MAX_GAP_MS = 200                 # แพ็กเกตหายต่อเนื่องนานกว่านี้ -> resample จะสร้างค่าเรียบปลอม ไม่ทำนาย
WARMUP_MS = 1000                 # ทิ้งช่วงแรกหลังบอร์ดบูต (ค่าแปรผันยังไม่นิ่ง)
FEATURE_VERSION = 3              # เก็บลง pkl เพื่อกันเอาโมเดลเก่ามาใช้กับฟีเจอร์ใหม่

FEATURE_NAMES = [
    "tstd_mean", "tstd_median", "tstd_max",   # ความแปรผัน "ตามเวลา" ของแต่ละ subcarrier
    "diff_mean", "diff_sc_std",               # ต่างจากกริดก่อนหน้าเท่าไร
    "shape_decorr",                           # รูปร่างสเปกตรัมเปลี่ยนไปจากกริดก่อนหน้าเท่าไร
    "gain_cv",                                # กำลังรวมแกว่งแค่ไหน
    "rssi_std", "rssi_diff_mean",             # RSSI แกว่งแค่ไหน
]


def parse_csi_values(vals):
    """รายการจำนวนเต็ม 256 ค่า -> amplitude 52 ค่า (หรือ None ถ้าบรรทัดขาด/ไม่ครบ)"""
    if vals is None or len(vals) != CSI_LEN:
        return None
    v = np.asarray(vals, dtype=float)
    return np.hypot(v[0:128:2], v[1:128:2])[VALID_SC]   # ESP32 เรียง (imag, real) ต่อ subcarrier


def make_window(ts, amps, rssi, t_end):
    """ตัดแพ็กเกตในช่วง WINDOW_S วินาทีที่สิ้นสุด t_end แล้ว resample เป็นกริดเวลาคงที่

    ts [N] (ms, เรียงจากน้อยไปมาก), amps [N,52], rssi [N]
    คืน (amps_grid [GRID_N,52], rssi_grid [GRID_N]) หรือ None ถ้าข้อมูลไม่พอ/ขาดช่วงนานเกินไป
    ใช้ฟังก์ชันเดียวกันทั้งตอนเทรนและตอน realtime
    """
    ts = np.asarray(ts, dtype=float)
    i1 = np.searchsorted(ts, t_end, side="right")
    i0 = np.searchsorted(ts, t_end - WINDOW_S * 1000.0, side="left")
    if i1 - i0 < MIN_PACKETS:
        return None
    i0 = max(i0 - 1, 0)                         # เอาแพ็กเกตก่อนหน้า 1 อัน ไว้ประมาณค่าที่ขอบซ้ายของ window
    t = ts[i0:i1]
    if np.max(np.diff(t)) > MAX_GAP_MS:
        return None
    grid = t_end - GRID_MS * np.arange(GRID_N - 1, -1, -1)
    a = np.asarray(amps)[i0:i1]
    r = np.asarray(rssi, dtype=float)[i0:i1]
    A = np.column_stack([np.interp(grid, t, a[:, k]) for k in range(a.shape[1])])
    return A, np.interp(grid, t, r)


def extract_features(amps, rssi):
    """amps: [W,52], rssi: [W] (บนกริดเวลาคงที่) -> เวกเตอร์ฟีเจอร์ยาว len(FEATURE_NAMES)"""
    a = np.asarray(amps, dtype=float)
    r = np.asarray(rssi, dtype=float)

    # 1) หารด้วยค่าเฉลี่ยของแต่ละแพ็กเกต -> ตัดผลของ gain/AGC/กำลังรับรวม ออกไป
    pkt_mean = np.maximum(a.mean(axis=1, keepdims=True), 1e-6)
    n = a / pkt_mean

    # 2) std ตามแกนเวลาของแต่ละ subcarrier -> ตัด "รูปร่างสเปกตรัมคงที่" ของห้อง/ตำแหน่งออก
    ts = n.std(axis=0)

    d = np.abs(np.diff(n, axis=0))

    # 3) correlation ระหว่างจุดเวลาติดกัน (คิดเป็นเวกเตอร์ทีเดียว เร็วกว่าลูป)
    c = n - n.mean(axis=1, keepdims=True)
    c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)
    corr = (c[:-1] * c[1:]).sum(axis=1)

    g = pkt_mean[:, 0]
    return np.array([
        ts.mean(), np.median(ts), ts.max(),
        d.mean(), d.mean(axis=0).std(),
        1.0 - corr.mean(),
        g.std() / g.mean(),
        r.std(), np.abs(np.diff(r)).mean(),
    ])
