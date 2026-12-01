"""FER2013 — yuz ifodasini aniqlash. Streamlit Community Cloud uchun.
CNN og'irliklari Hugging Face Space'dan (farrux2004/fer2013-yuz-ifodasi) avtomatik yuklab olinadi,
RNN modellari esa shu repozitoriyda saqlanadi."""
import json, os
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import streamlit as st
from PIL import Image

HF_SPACE = "farrux2004/fer2013-yuz-ifodasi"
HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES_UZ = ["g‘azab", "jirkanish", "qo‘rquv", "xursandlik", "xafalik", "hayrat", "neytral"]
EMOJI = ["😠", "🤢", "😨", "😄", "😢", "😲", "😐"]
COLOR = ["#ef4444", "#84cc16", "#a855f7", "#f59e0b", "#3b82f6", "#ec4899", "#64748b"]
K = 7
torch.set_num_threads(max(1, os.cpu_count() or 1))

st.set_page_config(page_title="Yuz ifodasini aniqlash", page_icon="🙂", layout="wide")


# ----------------------------- modellar -----------------------------
def vgg_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))


class VGGFace(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(vgg_block(1, 64), vgg_block(64, 128), vgg_block(128, 256), vgg_block(256, 512))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(512 * 9, 1024), nn.ReLU(inplace=True),
                                  nn.Dropout(0.5), nn.Linear(1024, 1024), nn.ReLU(inplace=True), nn.Linear(1024, K))

    def forward(self, x):
        return self.head(self.features(x))


def resnet18_fer():
    m = torchvision.models.resnet18(num_classes=K)
    m.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False); m.maxpool = nn.Identity()
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, K))
    return m


class SimpleRNNNet(nn.Module):
    def __init__(self, f=48, h=160):
        super().__init__(); self.rnn = nn.RNN(f, h, batch_first=True); self.head = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, K))
    def forward(self, x):
        _, hn = self.rnn(x); return self.head(hn[-1])


class LSTMNet(nn.Module):
    def __init__(self, f=48, h=160):
        super().__init__(); self.rnn = nn.LSTM(f, h, batch_first=True); self.head = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, K))
    def forward(self, x):
        _, (hn, _) = self.rnn(x); return self.head(hn[-1])


class GRUNet(nn.Module):
    def __init__(self, f=48, h=160):
        super().__init__(); self.rnn = nn.GRU(f, h, batch_first=True); self.head = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, K))
    def forward(self, x):
        _, hn = self.rnn(x); return self.head(hn[-1])


class BiLSTMNet(nn.Module):
    def __init__(self, f=48, h=160):
        super().__init__(); self.rnn = nn.LSTM(f, h, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * h, 64), nn.ReLU(), nn.Linear(64, K))
    def forward(self, x):
        _, (hn, _) = self.rnn(x); return self.head(torch.cat([hn[-2], hn[-1]], 1))


RNN_CLASSES = {"SimpleRNN": SimpleRNNNet, "LSTM": LSTMNet, "GRU": GRUNet, "BiLSTM": BiLSTMNet}


def fetch(name):
    """Avval repozitoriydan, bo'lmasa Hugging Face Space'dan yuklab oladi."""
    local = os.path.join(HERE, name)
    if os.path.exists(local):
        return local
    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN")
    if not token:
        try: token = st.secrets.get("HF_TOKEN")
        except Exception: token = None
    return hf_hub_download(HF_SPACE, name, repo_type="space", token=token)


def load_sd(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


@st.cache_resource(show_spinner="Modellar yuklanmoqda (birinchi marta ~1 daqiqa)...")
def load_all():
    cfg = json.load(open(fetch("config.json")))
    cnn = [load_sd(VGGFace(), fetch("vggface.pth")), load_sd(resnet18_fer(), fetch("resnet18_fer.pth"))]
    rnn, info = {}, {}
    rc_path = os.path.join(HERE, "rnn_config.json")
    if os.path.exists(rc_path):
        rc = json.load(open(rc_path))
        for kind, inf in rc["models"].items():
            try:
                rnn[kind] = load_sd(RNN_CLASSES[kind](rc.get("F", 48), rc.get("hidden", 160)), fetch(inf["file"])); info[kind] = inf
            except Exception as e:
                print("RNN yuklanmadi:", kind, e)
    try:
        face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except Exception:
        face = cv2.CascadeClassifier()
    return cfg, cnn, rnn, info, face


CFG, CNN, RNN, RNN_INFO, FACE = load_all()
MEAN, STD, TEST_ACC = CFG["mean"], CFG["std"], CFG.get("test_acc")
SHIFTS = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]


def preprocess(img):
    a = np.array(img.convert("L"))
    faces = [] if FACE.empty() else FACE.detectMultiScale(a, 1.1, 5, minSize=(40, 40))
    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3]); m = int(0.1 * w)
        a = a[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
    return cv2.resize(a, (48, 48), interpolation=cv2.INTER_AREA), len(faces) > 0


@torch.no_grad()
def cnn_prob(a48):
    x = (torch.from_numpy(a48).float().div(255)[None, None] - MEAN) / STD
    p = F.pad(x, (2, 2, 2, 2), mode="replicate")
    v = [p[:, :, 2 + dy:50 + dy, 2 + dx:50 + dx] for dy, dx in SHIFTS]
    v = torch.cat(v + [t.flip(3) for t in v])                        # TTA: 10 ko'rinish
    return (sum(F.softmax(m(v), 1).mean(0) for m in CNN) / len(CNN)).numpy()


@torch.no_grad()
def rnn_prob(kind, a48):
    x = torch.from_numpy(a48).float().div(255)[None]                  # (1, T=48, F=48)
    return F.softmax(RNN[kind](x), 1)[0].numpy()


CNN_LABEL = f"CNN ansambli — {TEST_ACC:.1%}" if TEST_ACC else "CNN ansambli"
CHOICES = {CNN_LABEL: cnn_prob}
for k in ["GRU", "BiLSTM", "LSTM", "SimpleRNN"]:
    if k in RNN:
        CHOICES[f"{k} (RNN) — {RNN_INFO[k]['test_acc']:.1%}"] = (lambda a, k=k: rnn_prob(k, a))

# ----------------------------- interfeys -----------------------------
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 1.6rem;}
.hdr {text-align:center; margin-bottom: 1.2rem}
.hdr h1 {font-size: 2.4rem; font-weight: 800; margin: 0;
  background: linear-gradient(90deg,#6366f1,#ec4899,#f59e0b); -webkit-background-clip:text; background-clip:text; color:transparent;}
.hdr p {opacity:.75; margin:.4rem 0 .9rem}
.badges {display:flex; gap:10px; justify-content:center; flex-wrap:wrap}
.badge {padding:6px 14px; border-radius:999px; font-size:.9rem; background:rgba(99,102,241,.12); border:1px solid rgba(99,102,241,.35)}
.hero {display:flex; align-items:center; gap:20px; padding:20px 24px; border-radius:18px; margin-bottom:14px;
  background: linear-gradient(135deg, color-mix(in srgb, var(--c) 22%, transparent), transparent);
  border:1px solid color-mix(in srgb, var(--c) 45%, transparent);}
.hero .emo {font-size:4rem; line-height:1}
.hero .cap {font-size:.8rem; text-transform:uppercase; letter-spacing:.08em; opacity:.7}
.hero .name {font-size:2.2rem; font-weight:800; color:var(--c); line-height:1.15}
.bar-row {display:grid; grid-template-columns:130px 1fr 56px; align-items:center; gap:10px; margin:7px 0}
.bar-track {height:12px; border-radius:999px; background:rgba(148,163,184,.2); overflow:hidden}
.bar-fill {height:100%; border-radius:999px}
.cmp {width:100%; border-collapse:collapse; font-size:.92rem}
.cmp td, .cmp th {padding:6px 10px; border-bottom:1px solid rgba(148,163,184,.25); text-align:left}
.cmp tr.sel td {background:rgba(99,102,241,.14); font-weight:700}
</style>""", unsafe_allow_html=True)

badge_rnn = f'<span class="badge">🔁 + {len(RNN)} ta RNN modeli</span>' if RNN else ""
st.markdown(f"""<div class="hdr"><h1>Yuz ifodasini aniqlash</h1>
<p>Kamerada surat oling yoki rasm yuklang — sun’iy intellekt 7 ta his-tuyg‘udan birini aniqlaydi</p>
<div class="badges"><span class="badge">🎯 Test aniqligi: <b>{TEST_ACC:.1%}</b></span>
<span class="badge">🧠 VGG + ResNet18 ansambli</span><span class="badge">📚 FER2013 · 35 000+ yuz</span>{badge_rnn}</div></div>""",
            unsafe_allow_html=True)

left, right = st.columns([5, 4], gap="large")
with left:
    choice = st.selectbox("🧠 Model tanlash", list(CHOICES))
    tab_cam, tab_up = st.tabs(["📷 Kamera", "🖼️ Rasm yuklash"])
    with tab_cam:
        cam = st.camera_input("Suratga oling", label_visibility="collapsed")
    with tab_up:
        up = st.file_uploader("Rasm tanlang", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
        if up is not None:
            st.image(up, width=380)
    src = cam or up

with right:
    if src is None:
        st.markdown('<div class="hero" style="--c:#94a3b8"><div class="emo">🙂</div><div><div class="cap">Natija shu yerda chiqadi</div>'
                    '<div style="font-weight:600">Kamerada surat oling yoki rasm yuklang</div></div></div>', unsafe_allow_html=True)
    else:
        img = Image.open(src).convert("RGB")
        a48, found = preprocess(img)
        p = CHOICES[choice](a48); c = int(np.argmax(p)); conf = float(p[c])
        level = "yuqori" if conf >= .6 else ("o‘rtacha" if conf >= .4 else "past")
        st.markdown(f'<div class="hero" style="--c:{COLOR[c]}"><div class="emo">{EMOJI[c]}</div><div><div class="cap">Aniqlangan ifoda</div>'
                    f'<div class="name">{CLASSES_UZ[c]}</div><div>Ishonch: <b>{conf:.0%}</b> · {level}</div></div></div>', unsafe_allow_html=True)
        if not found:
            st.warning("Yuz aniq topilmadi — butun rasm tahlil qilindi. Yuzni markazga olib, yorug‘roq joyda sinab ko‘ring.")
        bars = "".join(f'<div class="bar-row"><b>{EMOJI[i]} {CLASSES_UZ[i]}</b><div class="bar-track"><div class="bar-fill" '
                       f'style="width:{p[i]*100:.1f}%;background:{COLOR[i]}"></div></div><span>{p[i]*100:.1f}%</span></div>'
                       for i in np.argsort(-p))
        st.markdown(bars, unsafe_allow_html=True)
        with st.expander("📊 Barcha modellar javobi", expanded=len(CHOICES) > 1):
            rows = ""
            for name, fn in CHOICES.items():
                q = fn(a48); k_ = int(np.argmax(q)); sel = ' class="sel"' if name == choice else ""
                rows += f"<tr{sel}><td>{name}</td><td>{EMOJI[k_]} {CLASSES_UZ[k_]}</td><td>{q[k_]:.0%}</td></tr>"
            st.markdown(f'<table class="cmp"><tr><th>Model (test aniqligi)</th><th>Ifoda</th><th>Ishonch</th></tr>{rows}</table>',
                        unsafe_allow_html=True)
        with st.expander("🔍 Model ko‘rgan rasm (48×48)"):
            st.image(cv2.resize(a48, (192, 192), interpolation=cv2.INTER_NEAREST), clamp=True)

with st.expander("ℹ️ Loyiha haqida"):
    rnn_txt = ", ".join(f"{k} {v['test_acc']:.1%}" for k, v in RNN_INFO.items()) or "yuklanmagan"
    st.markdown(f"""
| | |
|---|---|
| **Dataset** | FER2013 — 48×48 oq-qora yuz suratlari, 7 sinf |
| **CNN** | VGG uslubidagi CNN + ResNet18 ansambli, 10 ko‘rinishli TTA — test aniqligi **{TEST_ACC:.1%}** |
| **RNN** | rasm 48 qatorli ketma-ketlik (T=48, F=48) sifatida o‘qiladi, hidden 160 — {rnn_txt} |
| **Ish tartibi** | OpenCV yuzni topadi → 48×48 oq-qora → model → 7 ta ifoda ehtimolligi |

Rasmlar saqlanmaydi. Model xato qilishi mumkin — ayniqsa qo‘rquv/hayrat va xafalik/neytral ifodalarida.""")
st.caption("FER2013 · Chuqur o‘qitish asoslari, 15-variant")
