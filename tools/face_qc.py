#!/usr/bin/env python3
"""脸部质检: MediaPipe 量骨相比例 + InsightFace ArcFace 查撞脸。
用法:
  face_qc.py measure <face.jpg>            量骨相比例
  face_qc.py add <name> <face.jpg>         把脸加入撞脸库
  face_qc.py check <face.jpg>              与库里所有脸比相似度
  face_qc.py measure-check <face.jpg>      量比例+查撞脸
库文件: 同目录 face_library.json (name -> 512维向量)
"""
import json, math, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "face_library.json")

def landmarks(path):
    import mediapipe as mp
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"读不到图片: {path}")
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         refine_landmarks=True) as fm:
        r = fm.process(rgb)
    if not r.multi_face_landmarks:
        raise SystemExit("MediaPipe 没检测到脸")
    pts = np.array([[p.x * w, p.y * h] for p in r.multi_face_landmarks[0].landmark])
    return pts

def dist(pts, a, b):
    return float(np.linalg.norm(pts[a] - pts[b]))

def measure(path):
    p = landmarks(path)
    face_len = dist(p, 10, 152)          # 额顶到下巴
    cheek = dist(p, 234, 454)            # 颧骨宽
    forehead = dist(p, 54, 284)          # 额宽
    jaw = dist(p, 58, 288)               # 下颌宽
    eye_gap = dist(p, 133, 362)          # 内眼角距(眼距)
    eye_w = (dist(p, 33, 133) + dist(p, 362, 263)) / 2
    nose_w = dist(p, 129, 358)           # 鼻翼宽
    mouth_w = dist(p, 61, 291)           # 嘴宽
    lip_t = dist(p, 13, 14)              # 唇厚(上下唇内缘距近似)
    # 不对称: 左右眼高低差 / 脸宽
    asym = abs(p[33][1] - p[263][1]) / cheek
    m = {
        "脸长/颧宽": round(face_len / cheek, 3),
        "额宽/颧宽": round(forehead / cheek, 3),
        "下颌/颧宽": round(jaw / cheek, 3),
        "眼距/眼宽": round(eye_gap / eye_w, 3),
        "鼻宽/颧宽": round(nose_w / cheek, 3),
        "嘴宽/鼻宽": round(mouth_w / nose_w, 3),
        "左右眼高低差/脸宽": round(float(asym), 4),
    }
    print(json.dumps(m, ensure_ascii=False, indent=2))
    return m

_app = None
def embedding(path):
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        _app.prepare(ctx_id=-1, det_size=(640, 640))
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"读不到图片: {path}")
    faces = _app.get(img)
    if not faces:
        raise SystemExit("InsightFace 没检测到脸")
    face = max(faces, key=lambda f: f.det_score)
    e = face.embedding.astype(float)
    return (e / np.linalg.norm(e)).tolist()

def load_lib():
    if os.path.exists(LIB):
        with open(LIB) as f:
            return json.load(f)
    return {}

def add(name, path):
    lib = load_lib()
    lib[name] = embedding(path)
    with open(LIB, "w") as f:
        json.dump(lib, f)
    print(f"已入库 {name}, 库里共 {len(lib)} 张")

def check(path):
    lib = load_lib()
    if not lib:
        print("撞脸库为空, 先 add")
        return
    e = np.array(embedding(path))
    sims = sorted(((name, float(np.dot(e, np.array(v)))) for name, v in lib.items()),
                  key=lambda x: -x[1])
    for name, s in sims[:5]:
        flag = "  <-- 太像, 建议重出" if s > 0.45 else ("  <-- 有点像" if s > 0.35 else "")
        print(f"{name}: {s:.3f}{flag}")
    print(f"(共比对 {len(lib)} 张; 同一人通常>0.4, 不同人通常<0.3)")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "measure":
        measure(sys.argv[2])
    elif cmd == "add":
        add(sys.argv[2], sys.argv[3])
    elif cmd == "check":
        check(sys.argv[2])
    elif cmd == "measure-check":
        measure(sys.argv[2]); check(sys.argv[2])
    else:
        raise SystemExit(__doc__)
