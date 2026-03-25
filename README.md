# 🎬 AI Video Dubbing Online

แปลงวิดีโอภาษาต่างประเทศเป็นวิดีโอพากย์ภาษาไทย (หรือภาษาอื่น ๆ) โดยใช้ AI ทั้งหมด **ฟรี** และ **Open Source**

**Convert foreign language videos to Thai dubbed videos using AI — completely FREE and Open Source**

---

## ✨ Features

- 📤 **Upload or Stream** — อัปโหลดไฟล์วิดีโอหรือใส่ URL จาก YouTube
- 🎙️ **Speech-to-Text** — ถอดเสียงเป็นข้อความด้วย OpenAI Whisper พร้อม timestamps
- 🌐 **Auto Translation** — แปลข้อความอัตโนมัติไปยังภาษาเป้าหมาย (รองรับ 100+ ภาษา)
- 🗣️ **Text-to-Speech** — สร้างเสียงพากย์ด้วย Microsoft Edge TTS
- ⏱️ **Audio Alignment** — ปรับความยาวเสียงให้ตรงกับเซกเมนต์ต้นฉบับ
- 🎞️ **Video Merge** — รวมเสียงพากย์เข้าวิดีโอ
- 📊 **Real-time Progress** — ติดตามสถานะผ่าน WebSocket
- ✏️ **Edit Translations** — แก้ไขการแปลก่อนสร้างเสียง

---

## 🆓 Free & Open Source

ใช้เฉพาะซอฟต์แวร์ open source และบริการฟรี **ไม่ต้องสมัคร API key**

| ส่วน | เครื่องมือ | ลิซันส์ |
|------|-----------|--------|
| Backend | FastAPI | MIT |
| Download Videos | yt-dlp | Unlicense |
| Audio/Video Processing | FFmpeg | LGPL/GPL |
| Speech-to-Text | Whisper (faster-whisper) | MIT |
| Translation | Google Translate (via deep-translator) | Apache 2.0 |
| Text-to-Speech | Microsoft Edge TTS | Free |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **FFmpeg** — ติดตั้ง:
  ```bash
  # Windows
  winget install FFmpeg
  
  # macOS
  brew install ffmpeg
  
  # Ubuntu/Debian
  sudo apt install ffmpeg
  ```

### Installation

```bash
# 1. Clone repository
git clone https://github.com/nongsang12345/ai-video-dubbing.git
cd ai-video-dubbing

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r backend/requirements.txt
```

### Run

```bash
# Method 1: Direct Python
cd backend
python main.py

# Method 2: Uvicorn
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**Open browser:** http://localhost:8000

---

## 📖 How to Use

1. **Upload/Paste URL** — เลือกวิดีโอ หรือวาง URL จาก YouTube
2. **Configure** — เลือก:
   - ภาษาต้นทาง (auto-detect หรือกำหนด)
   - ภาษาเป้าหมาย (เลือก: Thai, English, etc.)
   - เสียง TTS ที่ต้องการ
   - โมเดล Whisper (tiny, base, small, medium, large)
3. **Process** — กด "เริ่มพากย์" เพื่อเริ่มการประมวลผล
4. **Monitor** — ดูสถานะแบบ real-time
5. **Edit & Review** — (Optional) แก้ไขการแปลก่อนสร้างเสียง
6. **Download** — ดาวน์โหลดวิดีโอพากย์ที่สำเร็จ

---

## 🏗️ Architecture

```
Video → Extract Audio → STT → Segments
                                  ↓
Export ← Merge ← Align ← TTS ← Translate
```

### Processing Steps

1. **Video Download** — ดาวน์โหลดจาก URL (yt-dlp)
2. **Audio Extraction** — แยกเสียงจากวิดีโอ (FFmpeg)
3. **Transcription** — ถอดเสียงเป็นข้อความพร้อม timestamps (Whisper)
4. **Translation** — แปลเซกเมนต์ (Google Translate)
5. **TTS Synthesis** — สร้างเสียงพากย์ (Microsoft Edge TTS)
6. **Audio Alignment** — ปรับความยาวเสียง (FFmpeg atempo)
7. **Merge** — รวมเสียงพากย์เข้าวิดีโอ (FFmpeg)

---

## 📁 Project Structure

```
ai-video-dubbing/
├── backend/
│   ├── main.py                      # FastAPI entry point
│   ├── config.py                    # Configuration & settings
│   ├── requirements.txt             # Python dependencies
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py               # Pydantic models
│   └── services/
│       ├── __init__.py
│       ├── pipeline.py              # Main processing pipeline
│       ├── video_downloader.py      # Download videos (yt-dlp)
│       ├── audio_extractor.py       # Extract audio (FFmpeg)
│       ├── stt_service.py           # Speech-to-text (Whisper)
│       ├── translator.py            # Translation service
│       ├── tts_service.py           # Text-to-speech (Edge TTS)
│       ├── audio_aligner.py         # Align audio duration
│       └── merger.py                # Merge audio+video
├── frontend/
│   ├── index.html                   # Main UI
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js                   # Frontend logic
├── uploads/                         # Uploaded videos
├── temp/                            # Temporary files
├── outputs/                         # Output dubbed videos
└── README.md
```

---

## ⚙️ Configuration

ตั้งค่าผ่านไฟล์ `.env` ในโฟลเดอร์ `backend/`:

```env
# Server
HOST=0.0.0.0
PORT=8000
DEBUG=false

# Upload
MAX_UPLOAD_SIZE_MB=500

# Whisper (Speech-to-Text)
WHISPER_MODEL=base                    # tiny, base, small, medium, large
WHISPER_CPU_THREADS=0                 # 0 = auto

# Translation
DEFAULT_TARGET_LANG=th                # Default: Thai

# Text-to-Speech
DEFAULT_TTS_VOICE=th-TH-PremwadeeNeural

# Performance
FFMPEG_THREADS=0                      # 0 = use all cores
TTS_MAX_CONCURRENT=8
TRANSLATION_PARALLEL_CHUNKS=12
```

---

## 🎤 Supported TTS Voices

### Thai (ไทย)

| Voice ID | ชื่อ | เพศ |
|----------|-----|-----|
| `th-TH-PremwadeeNeural` | เปรมวดี | หญิง |
| `th-TH-NiwatNeural` | นิวัฒน์ | ชาย |

### Other Languages

Supports voices from Microsoft Edge TTS for 100+ languages (en-US, ja-JP, ko-KR, etc.)

---

## 📚 API Endpoints

### Core

- `GET /` — Serve frontend
- `GET /health` — Health check + tool availability
- `GET /docs` — Swagger API documentation

### Jobs

- `POST /api/jobs` — Create new dubbing job
- `GET /api/jobs` — List all jobs
- `GET /api/jobs/{job_id}` — Get job details
- `DELETE /api/jobs/{job_id}` — Delete job
- `PUT /api/jobs/{job_id}/segments` — Edit translations
- `POST /api/jobs/{job_id}/resume` — Resume from TTS

### WebSocket

- `WS /ws/{job_id}` — Real-time progress updates

---

## 🛠️ Technology Stack

- **Backend**: FastAPI, Python 3.10+
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Video Processing**: FFmpeg
- **Speech Recognition**: OpenAI Whisper (faster-whisper)
- **Translation**: Google Translate (deep-translator)
- **Text-to-Speech**: Microsoft Edge TTS
- **Download**: yt-dlp

---

## ⚠️ Limitations

- Max upload size: 500MB (configurable)
- Supported formats: MP4, AVI, MKV, MOV, WebM, FLV
- Whisper requires 4GB+ RAM (base model)
- Translation quality depends on Google Translate
- First run downloads Whisper model (~1-7GB depending on size)

---

## 🚀 Deployment

### Simple: Railway, Render, Replit

```bash
# 1. Push to GitHub
git push origin main

# 2. Connect repository to deployment platform
# 3. Set environment variables
# 4. Deploy!
```

### Production: Docker

```bash
# Build
docker build -t ai-video-dubbing .

# Run
docker run -p 8000:8000 \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/outputs:/app/outputs \
  ai-video-dubbing
```

### VPS/Server

See deployment guide in README or use `systemd` service

---

## 📝 License

MIT License — ทำการแก้ไข ใช้ และแจกจ่ายได้อย่างอิสระ

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## 📧 Support

- GitHub Issues: Report bugs & request features
- Discussions: Ask questions & share ideas

---

## 🙏 Acknowledgments

- **OpenAI** — Whisper model
- **FFmpeg** — Audio/video processing
- **Microsoft** — Edge TTS
- **yt-dlp** — Video downloading
- **FastAPI** — Web framework

---

**Made with ❤️ for video creators and language learners**

GitHub: https://github.com/nongsang12345/ai-video-dubbing
