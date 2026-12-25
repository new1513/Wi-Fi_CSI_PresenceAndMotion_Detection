import glob
import os
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from csi_features import (CSI_LEN, WINDOW_S, GRID_MS, WARMUP_MS, FEATURE_VERSION, FEATURE_NAMES,
                          extract_features, make_window, parse_csi_values)

# ================= ตั้งค่า =================
HERE = os.path.dirname(os.path.abspath(__file__))
# เรียงตามระดับการเคลื่อนไหว น้อย -> มาก (label = ตำแหน่งในลิสต์นี้: 0, 1, 2)
CLASS_NAMES = ["EMPTY", "STILL", "MOVE"]
N_CLASSES = len(CLASS_NAMES)
STEP_MS = 100      # ขยับ window ทีละ 0.1 วินาที = ตรงกับ PREDICT_EVERY_MS ในโปรแกรม realtime
WINDOW_MS = WINDOW_S * 1000
N_BLOCKS = 5       # แบ่งแต่ละคลาสเป็น 5 ช่วงเวลาติดกัน สลับเอาทีละช่วงมาเทส
MODEL_OUT = os.path.join(HERE, "csi_model1.pkl")
# "extratrees" = ต้นไม้หลายต้น แม่นกว่าเล็กน้อย | "logreg" = สมการเชิงเส้น อ่านน้ำหนักของแต่ละฟีเจอร์ได้ ตอบอาจารย์ง่ายกว่า
# ในข้อมูลชุดนี้สองแบบต่างกันไม่เกินความแกว่งของ CV (~75% vs ~73%)
MODEL_TYPE = "extratrees"
# ฟีเจอร์ที่ขึ้นกับ "ระยะห่างเวลา/รูปแบบ fade ของการอัดนั้น ๆ" มากกว่าตัวอื่น ใช้ทำ ablation ดูว่าโมเดลพึ่งมันแค่ไหน
ABLATE = ["diff_mean", "diff_sc_std"]


def new_model():
    if MODEL_TYPE == "logreg":
        # StandardScaler: ฟีเจอร์มีหน่วยต่างกัน (rssi_std ~2 vs diff_mean ~0.06) ต้องปรับสเกลก่อน ไม่งั้นน้ำหนักเทียบกันไม่ได้
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    # ExtraTrees: ไม่ต้อง scale ฟีเจอร์, ทนค่าผิดปกติ, ฟีเจอร์มีแค่ 9 ตัวจึงไม่ต้องใช้ต้นไม้ลึก
    # min_samples_leaf=3: ใบหนึ่งต้องมีอย่างน้อย 3 window กันจำ noise ของ window เดียว
    # class_weight="balanced": จำนวน window แต่ละคลาสไม่เท่ากัน
    return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3,
                                class_weight="balanced", random_state=42, n_jobs=-1)


def find_files(cls):
    """ไฟล์ของคลาสหนึ่ง: CLASS.csv, CLASS_2.csv, CLASS_3.csv ... (แต่ละไฟล์ = การอัดหนึ่งรอบ)"""
    fs = sorted(glob.glob(os.path.join(HERE, f"{cls}.csv")) + glob.glob(os.path.join(HERE, f"{cls}_*.csv")))
    if not fs:
        raise SystemExit(f"ไม่พบไฟล์ของคลาส {cls} (ต้องมี {cls}.csv ในโฟลเดอร์เดียวกับสคริปต์) -> อัดข้อมูลก่อน")
    return fs


def load_segments(path):
    """อ่าน CSV -> list ของ (ts[N], amps[N,52], rssi[N]) แยกตาม 'การบูตของ ESP32' แต่ละครั้ง

    ESP32 อาจรีบูตกลางการอัด (timestamp หลุดกลับไปเริ่มที่ ~2,000 ms)
    ถ้าไม่แยก window จะคาบเกี่ยวรอยต่อระหว่างการบูต แล้วกลายเป็น window ที่ค่ากระโดดผิดธรรมชาติ
    """
    df = pd.read_csv(path)
    ts = df["timestamp"].to_numpy()
    seg_id = np.r_[0, np.cumsum(np.diff(ts) < 0)]
    print(f"{os.path.basename(path)}: {len(df)} แพ็กเกต | len -> {df['len'].value_counts().to_dict()} "
          f"| บอร์ดรีบูต {int(seg_id[-1])} ครั้ง")

    segs = {}
    for sid, t, ln, rssi, csi in zip(seg_id, ts, df["len"], df["rssi"], df["csi"]):
        if ln != CSI_LEN:                       # len 128/384 เป็นแพ็กเกตชนิดอื่น โครงสร้างไม่เหมือนกัน
            continue
        a = parse_csi_values([int(float(x)) for x in str(csi).split(",") if x.strip()])
        if a is not None:
            segs.setdefault(sid, ([], [], []))
            segs[sid][0].append(t)
            segs[sid][1].append(a)
            segs[sid][2].append(rssi)           # append พร้อมกัน -> ts/amp/rssi ไม่เลื่อน
    out = [(np.array(T, float), np.array(A), np.array(R, float)) for T, A, R in segs.values()]
    durs = [round(float(T[-1] - T[0]) / 1000, 1) for T, _, _ in out]
    rates = [int(round(len(T) / max((T[-1] - T[0]) / 1000, 1e-6))) for T, _, _ in out]
    show = lambda v: v if len(v) <= 8 else f"{v[:8]} ... (รวม {len(v)} ช่วง)"
    print(f"   ความยาวแต่ละช่วงการบูต (วินาที): {show(durs)} | อัตราแพ็กเกต (แพ็กเกต/วินาที): {show(rates)}")
    return out


def build_windows():
    X, y, pos, rnd = [], [], [], []
    skipped = 0
    for label, cls in enumerate(CLASS_NAMES):
        offset = 0.0                            # เวลาสะสมของคลาสนี้ (ms) ใช้เรียงตามเวลา
        for r_idx, path in enumerate(find_files(cls)):
            for T, A, R in load_segments(path):
                t_first = T[0] + WARMUP_MS + WINDOW_MS                # window แรกต้องอยู่หลังช่วงอุ่นเครื่องทั้งหมด
                for t_end in np.arange(t_first, T[-1] + 1e-9, STEP_MS):   # window ไม่ข้ามรอยต่อการบูต
                    w = make_window(T, A, R, t_end)
                    if w is None:
                        skipped += 1
                        continue
                    X.append(extract_features(*w))
                    y.append(label)
                    pos.append(offset + (t_end - T[0]))
                    rnd.append(r_idx)                                 # รอบการอัดที่ window นี้มาจาก
                offset += T[-1] - T[0]
    print(f"(ข้าม window ที่แพ็กเกตน้อย/ขาดช่วงนานเกินไป {skipped} อัน)")
    return np.array(X), np.array(y), np.array(pos), np.array(rnd)


def purged_block_cv(X, y, pos, return_proba=False):
    """CV แบบแบ่งตามช่วงเวลา + ตัด window ฝั่ง train ที่ซ้อนทับกับ test ทิ้ง (purge)

    window ติดกันซ้อนกัน 90% ถ้าไม่ purge ข้อมูลเทสจะรั่วเข้าไปในชุดเทรน ทำให้คะแนนสูงเกินจริง
    """
    blk = np.zeros(len(y), int)
    for c in range(N_CLASSES):
        idx = np.where(y == c)[0]
        idx = idx[np.argsort(pos[idx])]
        for b, chunk in enumerate(np.array_split(idx, N_BLOCKS)):
            blk[chunk] = b

    oof = np.zeros(len(y), int)
    proba = np.zeros((len(y), N_CLASSES))
    accs, f1s = [], []
    for k in range(N_BLOCKS):
        te = blk == k
        tr = ~te
        for c in range(N_CLASSES):
            tp = pos[te & (y == c)]
            if len(tp):
                tr &= ~((y == c) & (pos > tp.min() - WINDOW_MS) & (pos < tp.max() + WINDOW_MS))
        m = new_model().fit(X[tr], y[tr])
        proba[te] = m.predict_proba(X[te])
        oof[te] = proba[te].argmax(axis=1)
        accs.append(accuracy_score(y[te], oof[te]))
        f1s.append(f1_score(y[te], oof[te], average="macro"))
    if return_proba:
        return accs, f1s, oof, proba
    return accs, f1s, oof


def leave_one_round_out(X, y, rnd):
    """เทสข้ามรอบการอัดจริง ๆ (รอบ k ของทุกคลาสเป็นชุดเทส เทรนด้วยรอบอื่น) -- เข้มงวดกว่า block CV

    ใช้ได้เมื่อทุกคลาสมีอย่างน้อย 2 ไฟล์ (เช่น STILL.csv + STILL_2.csv) ทดสอบว่าโมเดล
    ใช้ได้กับการอัดครั้งใหม่ ไม่ใช่แค่ช่วงอื่นของการอัดเดิม
    """
    n_rounds = min(len(find_files(c)) for c in CLASS_NAMES)
    if n_rounds < 2:
        return None
    res = []
    for r in range(n_rounds):
        te, tr = rnd == r, rnd != r
        m = new_model().fit(X[tr], y[tr])
        p = m.predict(X[te])
        res.append((r, accuracy_score(y[te], p), f1_score(y[te], p, average="macro")))
    return res


def main():
    # ================= 1. สร้าง window =================
    X, y, pos, rnd = build_windows()
    counts = [int((y == c).sum()) for c in range(N_CLASSES)]
    print(f"\nwindow={WINDOW_S:.1f} วินาที (resample กริด {GRID_MS} ms), step={STEP_MS} ms, "
          f"ทิ้งช่วงอุ่นเครื่อง {WARMUP_MS} ms/การบูต")
    print("จำนวน window:", ", ".join(f"{n}={c}" for n, c in zip(CLASS_NAMES, counts)))
    if min(counts) < 100:
        print("คำเตือน: บางคลาสมี window น้อยกว่า 100 -> ผล CV จะแกว่งมาก ควรอัดเพิ่ม")

    # ================= 2. ประเมินแบบไม่รั่ว =================
    accs, f1s, oof = purged_block_cv(X, y, pos)
    print("\n" + "=" * 50)
    print(f"Purged block CV ({N_BLOCKS} folds): acc = {np.mean(accs) * 100:.1f}% ± {np.std(accs) * 100:.1f}% "
          f"| macro-F1 = {np.mean(f1s):.3f}   (เดาสุ่ม = {100 / N_CLASSES:.0f}%)")
    print("  แต่ละ fold:", [f"{a * 100:.0f}%" for a in accs])
    print("=" * 50)
    print(classification_report(y, oof, target_names=CLASS_NAMES, digits=3))
    print(f"Confusion matrix (แถว=จริง, คอลัมน์=ทำนาย) {CLASS_NAMES}:\n", confusion_matrix(y, oof))

    loro = leave_one_round_out(X, y, rnd)
    if loro:
        print("\nเทสข้ามรอบการอัด (leave-one-round-out):")
        for r, a, f in loro:
            print(f"  รอบที่ {r + 1}: acc = {a * 100:.1f}% | macro-F1 = {f:.3f}")
    else:
        print("\n(ยังไม่มีการอัดซ้ำ: อัดแต่ละคลาสเพิ่มเป็น CLASS_2.csv เพื่อเทสข้ามรอบ ซึ่งเป็นการทดสอบที่ตรงที่สุด)")

    # ================= 3. Ablation: โมเดลพึ่งฟีเจอร์ที่เสี่ยงติดสภาพการอัดแค่ไหน =================
    keep = [i for i, n in enumerate(FEATURE_NAMES) if n not in ABLATE]
    a2, _, _ = purged_block_cv(X[:, keep], y, pos)
    print(f"\nAblation: ตัด {ABLATE} ออก -> acc = {np.mean(a2) * 100:.1f}% ± {np.std(a2) * 100:.1f}% "
          f"(เทียบกับ {np.mean(accs) * 100:.1f}%)")
    print("  ยิ่งตกมาก = โมเดลยิ่งพึ่งฟีเจอร์ที่อาจสะท้อนตำแหน่ง/เซสชันของการอัด ไม่ใช่การเคลื่อนไหวโดยตรง")

    # ================= 4. เช็กความสมเหตุสมผลเชิงฟิสิกส์ =================
    print("\nค่าเฉลี่ยของฟีเจอร์ในแต่ละคลาส (ฟีเจอร์ 'ความแปรผัน' ควรเรียง EMPTY <= STILL <= MOVE):")
    print(f"  {'':16s}" + "".join(f"{n:>11s}" for n in CLASS_NAMES))
    for i, n_ in enumerate(FEATURE_NAMES):
        print(f"  {n_:16s}" + "".join(f"{X[y == c, i].mean():11.4f}" for c in range(N_CLASSES)))

    # ================= 5. เทรนด้วยข้อมูลทั้งหมด แล้วบันทึก =================
    final = new_model().fit(X, y)
    if MODEL_TYPE == "logreg":
        coef = final[-1].coef_                              # [คลาส, ฟีเจอร์] บนสเกลมาตรฐาน เทียบกันได้
        print("\nน้ำหนักของฟีเจอร์ (บวก = ดันไปทางคลาสนั้น):")
        print(f"  {'':16s}" + "".join(f"{n:>9s}" for n in CLASS_NAMES))
        for i, n_ in enumerate(FEATURE_NAMES):
            print(f"  {n_:16s}" + "".join(f"{coef[c, i]:9.2f}" for c in range(N_CLASSES)))
    else:
        print("\nความสำคัญของฟีเจอร์:")
        for n_, v in sorted(zip(FEATURE_NAMES, final.feature_importances_), key=lambda t: -t[1]):
            print(f"  {n_:16s} {v:.3f}")

    joblib.dump({"model": final, "window_s": WINDOW_S, "grid_ms": GRID_MS, "features": FEATURE_NAMES,
                 "feature_version": FEATURE_VERSION, "warmup_ms": WARMUP_MS,
                 "classes": CLASS_NAMES, "model_type": MODEL_TYPE, "sklearn": sklearn.__version__}, MODEL_OUT)
    print(f"\nบันทึกโมเดลแล้ว: {MODEL_OUT} (model={MODEL_TYPE}, window={WINDOW_S}s, classes={CLASS_NAMES}, sklearn {sklearn.__version__})")


if __name__ == "__main__":
    main()
