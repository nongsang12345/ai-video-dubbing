# 🎬 AI Video Dubbing Online

เว็บแอปพลิเคชันสำหรับแปลงวิดีโอภาษาต่างประเทศเป็นวิดีโอพากย์ภาษาไทย (หรือภาษาอื่น ๆ) โดยใช้ AI

## 🆓 Open Source & ฟรีทั้งหมด

โปรเจกต์นี้ใช้เฉพาะ **ซอฟต์แวร์ open source** และ **บริการฟรี** (ไม่ต้องสมัคร API key / ไม่มีค่าใช้จ่าย):

| ส่วน | โปรแกรม/ไลบรารี | ลิซενส์ | หมายเหตุ |
|------|------------------|--------|----------|
| เว็บ | FastAPI, Uvicorn | MIT | Open source |
| ดาวน์โหลดวิดีโอ | yt-dlp | Unlicense | Open source |
| แยก/รวมเสียง | FFmpeg | LGPL/GPL | Open source |
| ถอดเสียง (STT) | faster-whisper (Whisper) | MIT | Open source, รันในเครื่อง |
| แปลภาษา | deep-translator | Apache 2.0 | Open source, ใช้ Google Translate แบบฟรี (ไม่ต้องใช้ API key) |
| สร้างเสียง (TTS) | edge-tts | MIT | ไลบรารี open source, เรียก Microsoft Edge TTS (บริการฟรี) |

- **ไม่ต้องลงทะเบียน** API key หรือ token ใด ๆ สำหรับการทำงานปกติ  
- **Whisper** โหลดโมเดลจาก Hugging Face (ฟรี) รันบนเครื่องของคุณ  
- **การแปล** ผ่าน Google Translate แบบไม่เสียค่าใช้จ่าย (deep-translator)  
- **TTS** ใช้ Microsoft Edge TTS ฟรี (เสียงคุณภาพสูง รองรับภาษาไทย)

โปรเจกต์นี้ใช้ลิซেনส์ **MIT** — นำไปใช้ แก้ไข แจกจ่ายได้อย่างอิสระ

## ✨ ฟีเจอร์หลัก

- 📤 **อัปโหลดวิดีโอ** หรือวาง **URL (YouTube, etc.)** ผ่าน yt-dlp
- 🎙️ **Speech-to-Text** ถอดเสียงพร้อม timestamps ด้วย OpenAI Whisper
- 🌐 **แปลภาษา** อัตโนมัติรายเซกเมนต์ (รองรับหลายภาษา)
- 🗣️ **Text-to-Speech** สร้างเสียงพากย์ด้วย Edge TTS (เสียงไทยคุณภาพสูง)
- ⏱️ **ปรับความยาวเสียง** ให้ตรงกับเซกเมนต์ต้นฉบับ
- 🎞️ **รวมเสียงกลับเข้าวิดีโอ** พร้อมดูตัวอย่างและดาวน์โหลด
- 📊 **ติดตามความคืบหน้า** แบบ real-time ผ่าน WebSocket

## 🏗️ สถาปัตยกรรม (Pipeline)

ขั้นตอนการทำงานตรงกับ flow นี้:

```
Video → Extract Audio → STT (with timestamps) → Segment
                                                      ↓
Preview/Export ← Merge ← Align duration ← TTS (per segment) ← Translate (per segment)
```

- **Video** — อัปโหลดไฟล์ หรือใส่ URL (YouTube ฯลฯ) → ดาวน์โหลดด้วย **yt-dlp**
- **Extract Audio** — แยกเสียงจากวิดีโอด้วย **FFmpeg**
- **STT** — ถอดเสียงเป็นข้อความพร้อม timestamps ด้วย **faster-whisper**
- **Segment** — ใช้เซกเมนต์จาก Whisper (เริ่ม–จบเวลา + ข้อความ)
- **Translate** — แปลแต่ละเซกเมนต์ (Google Translate)
- **TTS** — สร้างเสียงพากย์แต่ละเซกเมนต์ (Edge TTS)
- **Align duration** — ปรับความยาวเสียงพากย์ให้ตรงเวลา (FFmpeg atempo)
- **Merge** — รวมเสียงพากย์เข้าวิดีโอ (FFmpeg)
- **Preview / Export** — ดูตัวอย่างและดาวน์โหลดวิดีโอพากย์

## 📁 โครงสร้างโปรเจกต์

```
ai-video-dubbing-online/
├── backend/
│   ├── main.py                    # FastAPI application
│   ├── config.py                  # การตั้งค่าต่าง ๆ
│   ├── requirements.txt           # Python dependencies
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py             # Pydantic models
│   └── services/
│       ├── __init__.py
│       ├── pipeline.py            # ตัวควบคุม pipeline ทั้งหมด
│       ├── video_downloader.py    # ดาวน์โหลดวิดีโอจาก URL (yt-dlp)
│       ├── audio_extractor.py     # แยกเสียงจากวิดีโอ (FFmpeg)
│       ├── stt_service.py         # ถอดเสียงเป็นข้อความ (Whisper)
│       ├── translator.py          # แปลภาษา
│       ├── tts_service.py         # สร้างเสียงพากย์ (Edge TTS)
│       ├── audio_aligner.py       # ปรับความยาวเสียง (FFmpeg)
│       └── merger.py              # รวมเสียง + วิดีโอ (FFmpeg)
├── frontend/
│   ├── index.html                 # หน้าเว็บหลัก
│   ├── css/
│   │   └── style.css              # สไตล์
│   └── js/
│       └── app.js                 # Frontend logic
├── uploads/                       # วิดีโอที่อัปโหลด
├── temp/                          # ไฟล์ระหว่างประมวลผล
├── outputs/                       # ผลลัพธ์วิดีโอพากย์
└── README.md
```

## 🛠️ ข้อกำหนดเบื้องต้น (Prerequisites)

### ซอฟต์แวร์ที่ต้องติดตั้ง

1. **Python 3.10+**
   - https://www.python.org/downloads/

2. **FFmpeg** (จำเป็น)
   ```bash
   # Windows (via winget)
   winget install FFmpeg

   # Windows (via choco)
   choco install ffmpeg

   # macOS
   brew install ffmpeg

   # Ubuntu/Debian
   sudo apt install ffmpeg
   ```

3. **yt-dlp** (สำหรับดาวน์โหลดวิดีโอจาก URL) — ติดตั้งอัตโนมัติเมื่อ `pip install -r backend/requirements.txt` หรือติดตั้งเอง:
   ```bash
   pip install yt-dlp
   ```
   ตรวจสอบ: `yt-dlp --version`

### ตรวจสอบการติดตั้ง

```bash
python --version    # ต้องเป็น 3.10+
ffmpeg -version     # ต้องแสดงข้อมูล version
yt-dlp --version    # ต้องแสดง version number
```

## 🚀 วิธีติดตั้งและรัน

### 1. Clone โปรเจกต์

```bash
git clone <repository-url>
cd ai-video-dubbing-online
```

### 2. สร้าง Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. ติดตั้ง Dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. ตั้งค่า Environment Variables (ถ้าต้องการ)

สร้างไฟล์ `.env` ในโฟลเดอร์ `backend/`:

```env
# ขนาดไฟล์สูงสุด (MB) - ค่าเริ่มต้น 500MB
MAX_UPLOAD_SIZE_MB=500

# Whisper model size: tiny, base, small, medium, large-v2
WHISPER_MODEL=base

# ภาษาเป้าหมายสำหรับการแปล
DEFAULT_TARGET_LANG=th

# Edge TTS voice สำหรับภาษาไทย
DEFAULT_TTS_VOICE=th-TH-PremwadeeNeural

# ═══ ปรับประสิทธิภาพ (ใช้ทรัพยากรเต็มที่) ═══
# FFmpeg: 0 = ใช้ทุก core (ค่าเริ่มต้น)
# FFMPEG_THREADS=0

# Whisper: จำนวน thread (CPU), 0 = auto — เพิ่มความเร็วบน CPU
# WHISPER_CPU_THREADS=0
# WHISPER_BATCH_SIZE=8
# WHISPER_CONDITION_ON_PREVIOUS_TEXT=true  # ใช้ context จากประโยคก่อนหน้า (แม่นยำขึ้น)
# WHISPER_WARMUP_ON_STARTUP=false  # true = โหลดโมเดลตอนเริ่มต้น (งานแรกเร็วขึ้น)

# มี GPU Nvidia: ระบบจะใช้ float16 อัตโนมัติเพื่อความเร็ว

# TTS: จำนวน request พร้อมกัน (ค่าเริ่มต้น 8)
# TTS_MAX_CONCURRENT=8

# แปลภาษา: จำนวน batch ที่รันพร้อมกัน (ค่าเริ่มต้น 12)
# TRANSLATION_PARALLEL_CHUNKS=12
# TRANSLATION_BATCH_SIZE=30

# จัดเรียงเสียง: จำนวนเซกเมนต์ที่รันพร้อมกัน (ค่าเริ่มต้น 8)
# ALIGNMENT_PARALLEL_SEGMENTS=8

# วิดีโอ output: preset เร็วขึ้น = encode เร็ว (fast, veryfast, medium)
# OUTPUT_VIDEO_PRESET=fast

# (ถ้ามี) Hugging Face token สำหรับโหลด Whisper เร็วขึ้น — ลงทะเบียนที่ https://huggingface.co
# HF_TOKEN=hf_xxxx
```

หมายเหตุ: คำเตือนเรื่อง symlinks ของ Hugging Face บน Windows ถูกปิดในโค้ดแล้ว (cache ยังใช้ได้ปกติ)

### 5. รันแอปพลิเคชัน

```bash
cd backend
python main.py
```

หรือใช้ uvicorn โดยตรง:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 6. เปิดเว็บเบราว์เซอร์

ไปที่ **http://localhost:8000**

## 📖 วิธีใช้งาน

1. **เลือกวิดีโอ** - อัปโหลดไฟล์วิดีโอ หรือวาง URL จาก YouTube / เว็บอื่น ๆ
2. **ตั้งค่า** - เลือกภาษาต้นทาง ภาษาเป้าหมาย เสียงพากย์ และโมเดล Whisper
3. **เริ่มประมวลผล** - กดปุ่ม "เริ่มพากย์" แล้วรอ
4. **ติดตามความคืบหน้า** - ดูสถานะแต่ละขั้นตอนแบบ real-time
5. **ตรวจสอบ & แก้ไข** - ดูคำบรรยายที่ถอดได้ แก้ไขคำแปลได้ก่อนสร้างเสียง
6. **ดาวน์โหลด** - ดูตัวอย่างวิดีโอพากย์แล้วดาวน์โหลด

## 🔧 เทคโนโลยีที่ใช้

| ส่วน | เทคโนโลยี | ลิซενส์ / ค่าใช้จ่าย |
|------|-----------|------------------------|
| Backend | FastAPI (Python) | MIT, open source |
| Frontend | Vanilla HTML/CSS/JS | ไม่ใช้ framework เพิ่ม |
| Video Download | yt-dlp | Unlicense, open source |
| Audio Processing | FFmpeg | LGPL/GPL, open source |
| Speech-to-Text | faster-whisper (Whisper) | MIT, open source, รันในเครื่อง |
| Translation | deep-translator | Apache 2.0, ใช้ Google แบบฟรี |
| Text-to-Speech | edge-tts | MIT, เรียกบริการ TTS ฟรีของ Microsoft |

## 🎤 เสียงพากย์ไทยที่รองรับ (Edge TTS)

| Voice ID | ชื่อ | เพศ |
|----------|-----|-----|
| `th-TH-PremwadeeNeural` | เปรมวดี | หญิง |
| `th-TH-NiwatNeural` | นิวัฒน์ | ชาย |

## ⚠️ ข้อจำกัด

- ขนาดไฟล์สูงสุด: 500MB (ปรับได้ใน config)
- รองรับรูปแบบวิดีโอ: MP4, AVI, MKV, MOV, WebM, FLV
- การถอดเสียง Whisper ต้องการ RAM อย่างน้อย 4GB (โมเดล base)
- คุณภาพการแปลขึ้นอยู่กับ Google Translate
- TTS อาจไม่สมบูรณ์แบบสำหรับทุกประโยค

## 📄 License

โปรเจกต์นี้ใช้ **MIT License** — ใช้ แก้ไข แจกจ่าย ได้อย่างอิสระ (รวมเชิงพาณิชย์) โดยคงข้อความ license และ attribution#   a i - v i d e o - d u b b i n g  
 