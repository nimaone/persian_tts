<div align="center">

<img src="web/logo.png" width="128" alt="لوگوی پارسی‌گو">

<h1 align="center">پارسی‌گو (تبدیل متن فارسی به گفتار)</h1>

<p align="center"><b>pocket-tts-farsi-v2 — ONNX version setup</b></p>

**فارسی** | [English](README.en.md)

<a href="docs/demo.mp4"><img src="docs/demo-poster.jpg" width="640" alt="دموی ویدیویی پارسی‌گو — انتخاب صدا، تایپ متن و تولید گفتار در وب‌اپ"></a>

https://github.com/user-attachments/assets/dfc735c3-65fb-473a-a437-747efd8ede20

🎬 **دموی ویدیویی ۷۰ ثانیه‌ای (با صدا)** — انتخاب صدای مرجع، تولید جملهٔ نمونه،
آپلود یک نمونهٔ صوتی ۵ ثانیه‌ای و کلونینگ آن روی یک پاراگراف بلند.
(نسخهٔ دانلودی داخل ریپو: [docs/demo.mp4](docs/demo.mp4) — پوستر:
[docs/demo-poster.jpg](docs/demo-poster.jpg))

</div>

تبدیل متن فارسی به گفتار با **کلونینگ صدا**، کاملاً آفلاین روی **CPU** — بدون GPU، بدون
ارتباط با اینترنت در زمان اجرا. متن فارسی را مستقیم می‌گیرد، فونم‌سازی و سنتز را خودش
انجام می‌دهد و خروجی WAV با نرخ نمونه ۲۴ کیلوهرتز میدهد. (اجرای روی GPU هم به‌صورت
اختیاری و بدون torch پشتیبانی می‌شود — [بخش GPU](#اجرای-روی-gpu-اختیاری--کاملاً-بدون-torch).)

معماری برنامه **موتور-محور** است: سرور (`scripts/server.py`) هر موتور موجود را
lazy بار می‌کند و UI هم موتورهای نصب‌شده را به‌صورت خودکار نشان می‌دهد
(presence-driven — موتوری که کدش یا وزن‌هایش نباشد اصلاً لیست نمی‌شود). موتور
عمومی «پارسی‌گو» (pocket) فونم را ورودی می‌گیرد (G2P خودکار + ویرایش دستی)، روی
pocket-tts-farsi-v2 (FlowLM ۶ لایه) با ONNX خالص (بدون torch) و RTF ~۰٫۹ سنتز
می‌کند و یک مسیر torch مرجع (`scripts/tts.py`) هم برای توسعه و صحت‌سنجی دارد.

دموی وب: `./env/Scripts/python.exe scripts/server.py` → http://127.0.0.1:8000
(host/port با متغیرهای محیطی `PARSIGO_HOST`/`PARSIGO_PORT` قابل تغییر است)

- 🎧 **نمونه صدا (بدون نصب):** [دموی آنلاین](https://nimaone-persian-tts-onnx.static.hf.space)
  — سه صدای داخلی رو آنلاین گوش بدید.
- 📦 **پکیج آمادهٔ ONNX:** [`Nimaone/pocket-tts-farsi-v2-onnx`](https://huggingface.co/Nimaone/pocket-tts-farsi-v2-onnx)
  — نیازی به torch و ساخت پکیج نیست؛ مستقیم دانلود و اجرا کنید.

## مقایسهٔ مسیر ONNX و PyTorch

هر دو مسیر **همان مدل** را اجرا می‌کنند (وزن‌های یکسان pocket-tts-farsi-v2)؛ تفاوت در
محیط اجرا، حجم نصب و قابلیت حمل است. مسیر ONNX حاصل یک پروژهٔ export بود که هدفش
«اجرا روی هر سیستمی، بدون GPU و بدون اینترنت» بود.

| معیار | مسیر ONNX (توصیه‌شده) | مسیر PyTorch (مرجع) |
|---|---|---|
| وابستگی‌ها | onnxruntime، numpy، scipy، soundfile، sentencepiece | torch، transformers، pocket-tts، soundfile |
| حجم وابستگی‌های نصب‌شده (ویندوز) | **~۲۵۰MB** حداقلِ زمان اجرا — onnxruntime ۵۴ + numpy ۵۴ + scipy ۱۳۴ + sentencepiece + soundfile (scipy فقط برای resample صدای مرجع استفاده می‌شود ولی فعلاً import غیرشرطی است)؛ نصب کامل با `requirements.txt` ~۴۰۰MB است چون بسته‌های ساخت پکیج (onnx/onnxscript) را هم می‌آورد | **~۱٫۲GB** — torch ۵۳۶ + transformers ۱۱۲ + pocket-tts (این محیط torch نسخهٔ CPU دارد؛ نصب پیشفرض torch با CUDA بزرگتر است) |
| بستهٔ مدل | `model/onnx/` — ۴۶۹MB: ۴ گراف ONNX + `weights.npz` + `decode_state_init.npz` + `tokenizer_ph.model` و `normalize_fa.py` | `model/v2/` ۴۲۰MB + `model/g2p/` ۳۲MB |
| GPU | **لازم نیست** — فقط `CPUExecutionProvider` | لازم نیست (نسخهٔ CPUِ torch) |
| سیستم‌عامل / معماری | هر چیزی که ORT پشتیبانی می‌کند: ویندوز، لینوکس، macOS روی x64 و ARM64 | ویندوز، لینوکس، macOS (فقط در پایتون) |
| استفاده از زبان‌های دیگر | بله — پکیج ONNX استاندارد در C#/.NET، جاوا، Node.js و موبایل | خیر (فقط پایتون) |
| اینترنت در زمان اجرا | **لازم نیست** | لازم نیست |
| زمان استارت | سریع (بارگذاری سبک ORT) | کندتر (بارگذاری torch + transformers) |
| G2P فارسی | ONNX خالص: توکنایزر ByT5 در پایتون خالص + دی‌کد greedy در host | transformers + beam-5 |
| سرعت سنتز (۲٫۸s صدا، CPU) | ۳۲۸۳ms | ۳۴۲۳ms |
| دقت در برابر مرجع | اختلاف موج **۷٫۵e-۴** (ناشنیدنی) | — (خود مرجع است) |
| بازتولید با seed | بله — نویز در host با numpy نمونه‌گیری می‌شود | بله |
| متن طولانی | جمله‌بندی + چانک‌بندی + مکث خودکار | جمله‌به‌جمله؛ چسباندن خروجی‌ها دستی |
| کنترل کیفیت خروجی | retry تا ۳ تلاش، تطبیق بلندی، فشرده‌سازی سکوت | تابع خام مدل |
| پچ فورک pocket-tts | **لازم ندارد** | لازم است (۳ فایل؛ بخش آخر README) |

### بهینه‌سازی‌هایی که اجرای روی هر سیستمی را ممکن کرد

مسیر ONNX فقط «export گرفتن» نبود — export اولیه روی CPU حدود ۱۰٪ **کندتر** از torch
بود (هر گام ۱۲٫۶MB کپی کَش می‌داد) و هنوز به torch نیاز داشت. این تغییرات آن را سبک،
قابل حمل و هم‌سرعت کرد:

1. **حذف کامل torch در زمان اجرا** — export یک‌باره انجام می‌شود (یکبار، با torch) و
   بعد از آن کل خط لوله با ORT اجرا می‌شود. اثبات: اجرای کامل خط لوله با بلاکِ
   import torch در سطح `sys.meta_path` → موفق؛ torch هرگز در `sys.modules` نیامد.
2. **ادغام سه گراف FlowLM در یک گراف** — گراف‌های prompt و gen فقط در طول `text_emb`
   (۶ در برابر ۰) فرق داشتند و گام voice هم `sequence` خالی داشت. با
   `torch._dynamo.mark_dynamic` روی هر دو بعد، **یک گراف** هر سه حالت را پوشش می‌دهد
   (نکته فنی: بعد داینامیک با اندازهٔ ۰ در ORT درست کار می‌کند).
3. **خروجی K/V-only به‌جای کل کَش** — هر گام به‌جای کل کش KV (~۱۲٫۶MB در FlowLM)،
   فقط K/V همان گام (~۵۰KB) برمی‌گرداند و میزبان آن را با numpy در کش پایدار scatter
   می‌کند. ورودی/خروجی دیکدر هم از ۵۷ به ۲۷ تنسور کاهش یافت. گراف‌های K/V-only
   **بیت‌به‌بیت** با نسخهٔ کش‌کامل مطابق‌اند (diff = ۰).
4. **نویز تصادفی در host** — `torch.nn.init.normal_` قابل trace نیست و seed در ONNX
   قابل حمل نیست. نویز در numpy نمونه‌گیری و به‌عنوان ورودی به گراف داده می‌شود — که
   علاوه بر portability، بازتولید دقیق با `--seed` را روی هر سیستمی تضمین می‌کند.
5. **توکنایزر ByT5 در پایتون خالص** — G2P از ByT5 استفاده می‌کند یعنی
   `id = بایت UTF-8 + ۳`، بدون هیچ فایل مدل توکنایزر. به‌جای transformers با چند خط
   پایتون پیاده شد و تطابق کامل دارد.
6. **دی‌کد greedy به‌جای beam-5** — حلقهٔ دیکد G2P در host اجرا می‌شود (گراف decoder
   stateless است). در ۱۲ جمله تستی (اعداد، اضافه، اسم خاص، جملهٔ مرکب) خروجی
   **دقیقاً** با beam-5 در torch یکی بود — beam search برای این مدل تفاوتی ایجاد
   نمی‌کند.
7. **تنظیمات ORT برای CPU** — `ORT_ENABLE_ALL` (حداکثر بهینه‌سازی گراف)،
   `intra_op_num_threads=2` و `inter_op_num_threads=1` برای جلوگیری از oversubscription
   وقتی تا ۴ چانک موازی تولید می‌شوند؛ فقط `CPUExecutionProvider` یعنی رفتار یکسان
   روی ماشین‌های بدون GPU.
8. **ثابت‌های میزبان در `weights.npz`** — جدول LUT، `speaker_proj`، بردار BOS صدای
   مرجع و آمارهٔ normalize از گراف جدا شده‌اند تا هر گراف سبک بماند.
9. **وزن‌ها در فایل `.data` کناری** — `torch.onnx` از فایل بالای ۲GB پشتیبانی
   نمی‌کند؛ وزن‌های float32 (~۳۴۱MB) کناری نگه داشته شده‌اند.

دو مسیر هم **امتحان شدند و جواب ندادند** (ثبت شده تا تکرار نشوند): IOBinding با
اتصال مجدد در هر گام **کندتر** بود (۸۲٫۶ms در برابر ۷۴٫۴ms هر گام)، و int8
quantization به دلیل shape inference ناقصِ sliceهای داینامیک ممکن نشد. موتور هیبریدی
(FlowLM در torch + Mimi در ONNX) ۱۳٪ سریع‌تر از خود torch شد ولی torch را حذف
نمی‌کند — برای هدف «اجرا روی هر سیستمی» انتخاب نشد. جزئیات کاملِ اندازه‌گیری‌ها در
[`docs/onnx-optimizations.md`](docs/onnx-optimizations.md).

## اجرای روی GPU (اختیاری — کاملاً بدون torch)

موتورها با ONNX Runtime اجرا می‌شوند و مسیر GPU هم همان است — بدون CUDA SDK دستی و بدون PyTorch:

```bash
pip uninstall -y onnxruntime
pip install -r requirements-gpu.txt
```

- **DirectML** (`onnxruntime-directml`) — جامع‌ترین: هر GPU با DirectX 12 (NVIDIA/AMD/Intel)، فقط درایور، بدون هیچ SDK. پیشنهاد پیش‌فرض.
- **CUDA** (`onnxruntime-gpu`) — سریع‌ترین روی انویدیا: GPUهای Maxwell (9xx) به بعد؛ برای RTX 50xx بیلد CUDA 12.8+ لازم است.

**رفتار هوشمند:** موتور موقع بارگذاری، اگر provider گرافیکی موجود باشد یک میکروبنچمارک یک‌گامی GPU در برابر CPU می‌گیرد و بردنده را انتخاب می‌کند — GPU ناموجود، کند (مثل کارت‌های قدیمی ۲GB) یا کم‌حافظه، شفاف به CPU برمی‌گردد و هیچ تنظیمی لازم نیست. اجبار دستی: متغیر محیطی `PARSIGO_EP=cpu|cuda|dml`.

نکته: `onnxruntime-directml`/`onnxruntime-gpu` جایگزین پکیج CPU می‌شوند (یک import مشترک)؛ CPU provider داخلشان باقی می‌ماند. برای سرعت واقعی GPU (مثلاً T4 کولاب)، CUDA EP با `PARSIGO_EP=cuda` سریع‌ترین است.

## ساختار پروژه

```
persian_tts/
├── env/               محیط مجازی پایتون (torch, transformers, pocket-tts)
├── model/
│   ├── v2/            مدل اصلی TTS (mehdi-hf/pocket-tts-farsi-v2) — فقط مسیر torch
│   ├── g2p/           مدل G2P فارسی→فونم (mehdi-hf/Homo-GE2PE-Persian-HF)
│   └── onnx/          پکیج ONNX یکپارچه (~۴۸۰MB): گراف‌ها + manifest.json + tokenizer_ph.model و normalize_fa.py
├── voices/            صداهای مرجع داخلی (≤ ۵ ثانیه)
├── output/            فایل‌های WAV تولیدشده (در گیت نیست)
├── uploads/           صداهای بارگذاری‌شده از طریق دمو (در گیت نیست)
├── docs/              مستندات فنی: امکان‌سنجی و بهینه‌سازی ONNX
├── scripts/
│   ├── persian_tts.py ماژول خط لوله torch (load_g2p, phonemise, synthesize)
│   ├── tts.py         CLI مسیر torch
│   ├── tts_onnx.py    موتور و CLI مسیر ONNX (بدون torch)
│   ├── g2p_onnx.py    G2P خالص ONNX (قابل استفاده مستقل)
│   ├── server.py      سرور دموی وب (FastAPI) + API
│   ├── export_unified.py  سازندهٔ پکیج model/onnx/ (یکبار، با torch)
│   ├── test_tts_onnx.py   صحت‌سنجی و بنچمارک موتور ONNX در برابر torch
│   └── onnx_dev/      اسکریپت‌های توسعه ONNX (spike/parity؛ تاریخی)
├── web/index.html     رابط فارسی RTL دموی وب
├── README.md          مستندات فارسی
└── README.en.md       English documentation
```

## راه‌اندازی از کلون تازه

### مسیر ONNX (توصیه‌شده — بدون torch)

پکیج آمادهٔ ONNX از HuggingFace دانلود می‌شود؛ نیازی به torch یا ساخت پکیج نیست.

> **نسخهٔ پایتون: ۳٫۱۱ تا ۳٫۱۴.** `onnxruntime` (تا نسخهٔ ۱٫۳۲) برای پایتون ۳٫۱۵ wheel ندارد
> و نصب آن شکست می‌خورد؛ روی پایتون ۳٫۱۰ و پایین‌تر pip نسخهٔ قدیمی‌تر (۱٫۲۳) را نصب می‌کند
> که با این پروژه تست نشده است. در ویندوز اگر چند نسخهٔ پایتون نصب دارید، محیط را با
> نسخهٔ دلخواه بسازید: `py -3.12 -m venv env`.

**۱) کلون پروژه و محیط مجازی (وابستگی‌ها ~۴۰۰MB)**

```bash
git clone https://github.com/nimaone/persian_tts
cd persian_tts
python -m venv env
./env/Scripts/python.exe -m pip install -r requirements.txt
```

> مسیر `./env/Scripts/python.exe` برای Git Bash و PowerShell است. در cmd همان را با
> بک‌اسلش بنویسید (`.\env\Scripts\python.exe`)، یا اول `env\Scripts\activate` را اجرا
> کنید و از آن به بعد به‌جای مسیر کامل فقط `python` و `hf` بنویسید.

**۲) دانلود پکیج ONNX از HuggingFace**

```bash
./env/Scripts/python.exe -m pip install -U "huggingface_hub[cli]"
# گراف‌ها، وزن‌ها، توکنایزر و نرمال‌ساز متن (~۴۶۹MB) -> model/onnx
./env/Scripts/hf.exe download Nimaone/pocket-tts-farsi-v2-onnx --local-dir model/onnx
```

> پکیج همه‌چیزِ لازم برای اجرا را دارد. `tokenizer_ph.model` و `normalize_fa.py` را کد از
> خودِ پکیج می‌خواند؛ اگر در `model/v2/` هم باشند (مسیر torch) همان‌ها اولویت دارند.
> پکیج را پیش‌تر دانلود کرده‌اید؟ همین دستور را دوباره اجرا کنید؛ فقط فایل‌های تازه
> دانلود می‌شوند.

**۳) اجرا**

```bash
./env/Scripts/python.exe scripts/tts_onnx.py "سلام، حال شما چطور است؟"
./env/Scripts/python.exe scripts/server.py   # دموی وب: http://127.0.0.1:8000
```

> پکیج `Nimaone/pocket-tts-farsi-v2-onnx` شامل تمام گراف‌های ONNX، ثابت‌ها، manifest و دو
> فایل کوچکِ `tokenizer_ph.model` و `normalize_fa.py` است — همان محتویاتی که
> `scripts/export_unified.py` می‌سازد، به‌علاوهٔ آن دو فایل. نیازی به اجرای torch ندارید.

### مسیر torch (فقط برای توسعه و صحت‌سنجی)

وزن‌های مدل در گیت نیستند (~۹۲۰MB) — این سه مرحله:

**۱) محیط مجازی و وابستگی‌ها**

```bash
python -m venv env
./env/Scripts/python.exe -m pip install -r requirements.txt
```

`requirements.txt` دو بخش دارد و می‌توانید فقط بخش موردنیاز را نصب کنید:

- **مسیر torch** (`scripts/tts.py`): `pocket-tts`، `transformers`، `soundfile`
- **مسیر ONNX** (`scripts/tts_onnx.py` و دمو): `onnxruntime`، `numpy`، `scipy`،
  `soundfile`، `sentencepiece` (+ `fastapi`/`uvicorn`/`pydantic`/`typer`/`python-multipart` برای سرور، `onnx`/`onnxscript`
  و `pedalboard` فقط برای ساخت مجدد پکیج و کنترل سرعت)

**۲) دانلود مدل‌ها از HuggingFace** (در دسترس است، بدون پراکسی)

```bash
mkdir -p model/v2 model/g2p
B=https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2/resolve/main
for f in model.yaml normalize_fa.py tokenizer_ph.model model.safetensors; do
  curl -L -o "model/v2/$f" "$B/$f"; done
G=https://huggingface.co/mehdi-hf/Homo-GE2PE-Persian-HF/resolve/main
for f in config.json generation_config.json tokenizer_config.json added_tokens.json model.safetensors; do
  curl -L -o "model/g2p/$f" "$G/$f"; done
```

**۳) ساخت پکیج ONNX یکپارچه** (یکبار نیاز به torch دارد؛ بعد از آن torch دیگر لازم نیست)

```bash
./env/Scripts/python.exe scripts/export_unified.py
```

> **نکته:** مرحلهٔ ۳ به torch نیاز دارد چون گراف‌ها را از مدل اصلی export می‌کند، اما
> *خروجی* آن (`model/onnx/`) کاملاً بدون torch اجرا می‌شود. وقتی پکیج ساخته شد، می‌توانید
> مسیر ONNX را با همان وابستگی‌ها اجرا کنید.

## دموی وب (UI)

```bash
./env/Scripts/python.exe scripts/server.py
```

سپس در مرورگر: http://127.0.0.1:8000

![نمای دموی وب پارسی‌گو](web/readme-demo.png)

موتورها به‌صورت خودکار از `/api/config` می‌آیند: هر موتوری که روی ماشین نصب
باشد چیپ خودش را کنار انتخاب صدا دارد (در نصب‌های چندموتوره، موتورهای بدون
مرحلهٔ فونم تب فونم را غیرفعال می‌کنند). نشان کنار هر موتور، دستگاه اجرا را
نشان می‌دهد (CPU / GPU).

### نحوهٔ کار با دمو

1. متن فارسی موردنظر را در کادر متن بنویسید یا یکی از نمونه‌های آماده را انتخاب کنید.
2. صدای مرجع داخلی را انتخاب کنید یا فایل WAV/MP3/OGG/FLAC خود را در کادر کناری رها کنید.
3. حالت گفتار («با مکث ویرگول‌ها» یا «یکپارچه و روان») و سرعت گفتار را تنظیم کنید.
4. **ساخت گفتار** را بزنید؛ فونم‌ها، مدت صدا و موج‌نگار پس از تولید نمایش داده می‌شوند.
5. خروجی را پخش، در موج‌نگار جلو و عقب ببرید، WAV آن را دانلود یا از تاریخچهٔ ۸ مورد اخیر دوباره پخش کنید.

### ویرایش دستی فونم (اصلاح تلفظ)

اگر G2P واژه‌ای را اشتباه تلفظ کرد (مثلاً «test» انگلیسی را به‌صورت «tost» = «تُست»
تولید کرد)، می‌توانید فونم‌ها را دستی اصلاح کنید:

1. متن را در کادر بنویسید و **«اصلاح تلفظ / ویرایش فونم»** را بزنید.
2. فونم‌های تولیدشده در کادر قابل‌ویرایش نمایش داده می‌شوند.
3. بخش اشتباه را اصلاح کنید؛ مثلاً `tost` را به `test` تغییر دهید.
4. **«ساخت گفتار از فونم اصلاح‌شده»** را بزنید — صدا مستقیماً از فونم تولید می‌شود
   و متن دوباره از G2P عبور نمی‌کند.

> **نکته:** در کادر فونم فقط حروف لاتین مجاز است. اگر حروف فارسی بنویسید، خطا
> دریافت می‌کنید — متن فارسی را در کادر بالاتر بنویسید.

- رابط فارسی RTL با تم تیره مدرن (`web/index.html`) — بدون نیاز به اینترنت
- انتخاب صدای مرجع + **بارگذاری صدای خودتان** (WAV/MP3/OGG/FLAC؛ خودکار به ۵ ثانیه
  بریده، یک کاناله و به ۲۴kHz ресample می‌شود؛ حداقل ۱ ثانیه لازم است)
- **دو حالت گفتار**: «با مکث ویرگول‌ها» (split — هر ویرگول/خط تیره مکث خودش را
  می‌گیرد) و «یکپارچه و روان» (pack — عبارات ویرگولی در نفس‌های بلندتر ادغام
  می‌شوند؛ مکث دونقطه/خط تیره/پایان جمله حفظ می‌شود)
- **کنترل سرعت گفتار** ۰٫۷× تا ۱٫۳۵× (در سرور ۰٫۶–۱٫۵ محدود می‌شود)
- نمایش فونم‌های تولیدشده، پلیر با موج‌نگار و seek، دانلود WAV، تاریخچهٔ ۸ مورد اخیر
- همان موتور ONNX بدون torch — کل سرور فقط onnxruntime/numpy/scipy/soundfile می‌خواهد

صداهای مرجع داخلی:

| فایل | نام در دمو | توضیح |
|---|---|---|
| `voices/male_hello.wav` | آقا · صمیمی | صدای مرد، لحن آرام و دوستانه |
| `voices/female_narration.wav` | بانو · روایت | صدای زن، روایت‌گر |
| `voices/male_news.wav` | آقا · خبری | صدای مرد، لحن خبرگزاری |

> `male_hello.wav` با بعضی متن‌ها به‌جای خواندن متن، حرف خودِ صدای مرجع را می‌گوید
> (ایشوی #3). تا رفع آن، `male_news.wav` یا `female_narration.wav` را انتخاب کنید.

محدودیت دمو: حداکثر ۸۰۰ نویسه متن در هر درخواست.

## استفاده از خط فرمان

### مسیر ONNX (توصیه‌شده — بدون torch)

```bash
./env/Scripts/python.exe scripts/tts_onnx.py "متن فارسی" [صدای-مرجع.wav] [خروجی.wav] [--seed N] [--pack]
```

| آرگومان | پیشفرض | توضیح |
|---|---|---|
| متن | `سلام، حال شما چطور است؟` | متن فارسی **یا** رشتهٔ فونم (خودکار تشخیص داده می‌شود) |
| صدای مرجع | `voices/male_news.wav` | فایل WAV مرجع (≤ ۵ ثانیه) |
| خروجی | `output/tts_onnx.wav` | مسیر فایل خروجی |
| `--seed N` | تصادفی | برای بازتولید دقیق یک خروجی |
| `--pack` | خالی | حالت «یکپارچه و روان» (ادغام عبارات ویرگولی) |

متن چندجمله‌ای بهصورت خودکار جمله‌بندی، فونم‌سازی و با مکث مناسب چسبانده می‌شود.

### مسیر torch

جمله ساده با صدای پیش‌فرض (زن)، و صدای مرد خبرنگار با خروجی دلخواه:

```bash
./env/Scripts/python.exe scripts/tts.py "سلام، حال شما چطور است؟"
./env/Scripts/python.exe scripts/tts.py "متن شما" voices/male_news.wav output/my.wav
```

> مسیر torch متن را **جمله به جمله** پردازش می‌کند (هر بار فونم‌سازی + سنتز). برای
> متن طولانی، جمله‌ها را خودتان جدا کنید و خروجی‌ها را با ~۰٫۴۵ ثانیه سکوت به هم
> بچسبانید — مسیر ONNX این کار را خودش انجام میدهد.

### در کد پایتون

```python
import sys; sys.path.insert(0, "scripts")

# مسیر ONNX (بدون torch)
from tts_onnx import OnnxTts
eng = OnnxTts()                       # seed= برای بازتولید
audio = eng.synthesize_text("سلام دنیا", "voices/male_news.wav", mode="pack")
# یا مستقیماً روی فونم: eng.synthesize("salAm donyA", voice, pace=1.0)

# مسیر torch
from persian_tts import load_g2p, load_tts, synthesize
g2p = load_g2p(); tts = load_tts()
synthesize("سلام دنیا", "voices/male_news.wav", "output/x.wav", tts=tts, g2p=g2p)

# G2P بهتنهایی
from g2p_onnx import OnnxG2P
print(OnnxG2P().phonemise("اقتصاد آمریکا"))   # -> "?eqtesAde ?AmrikA"
# keep_ezafe=True نشانگر اضافه را نگه می‌دارد: "?eqtesAde1 ?AmrikA"
```

## API سرور (برای توسعه‌دهندگان)

`scripts/server.py` یک FastAPI است با این نقاط پایانی:

| روش | مسیر | ورودی | خروجی |
|---|---|---|---|
| `GET` | `/` | — | صفحهٔ دمو (`web/index.html`) |
| `GET` | `/api/config` | — | `{max_text, max_phonemes, engines: [{id, name, phonemes, available}]}` |
| `GET` | `/api/voices` | — | `{voices: [{id, name, desc, builtin}]}` |
| `POST` | `/api/tts` | `{text, voice, pace?, mode?, engine?}` | `{id, phonemes, duration, pace, mode, sentences, engine}` |
| `POST` | `/api/phonemize` | `{text, mode?}` | `{phonemes}` |
| `POST` | `/api/tts-phonemes` | `{phonemes, voice, pace?}` | `{id, phonemes, duration, pace, mode, sentences}` |
| `GET` | `/api/audio/{id}` | — | WAV (`audio/wav`) |
| `POST` | `/api/voice/upload` | `multipart/form-data` (فیلد `file`) | `{id, name, seconds}` |

نمونه:

```bash
curl -X POST localhost:8000/api/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"سلام، حال شما چطور است؟","voice":"male_news.wav","mode":"pack"}'
# -> {"id":"a1b2c3d4e5f6","phonemes":"salAm hAle SomA Cetor ?ast","duration":2.41,...}
# صدا:  curl localhost:8000/api/audio/a1b2c3d4e5f6 --output out.wav

# تبدیل متن به فونم (بدون ساخت صدا):
curl -X POST localhost:8000/api/phonemize \
  -H 'Content-Type: application/json' \
  -d '{"text":"اولین test را انجام دادم","mode":"split"}'
# -> {"phonemes":"?avvalin tost rA ?anjAm dAdam"}

# ساخت صدا از فونم اصلاح‌شده:
curl -X POST localhost:8000/api/tts-phonemes \
  -H 'Content-Type: application/json' \
  -d '{"phonemes":"?avvalin test rA ?anjAm dAdam","voice":"male_news.wav"}'
# -> {"id":"b2c3d4e5f6a1","phonemes":"?avvalin test rA ?anjAm dAdam","duration":1.57,...}
```

- `voice` یا نام یک صدای داخلی است یا `upload:NAME.wav` (از `/api/voices`).
- `mode` باید `split` یا `pack` باشد؛ `pace` در ۰٫۶–۱٫۵ محدود می‌شود.
- `engine` شناسهٔ موتور است (`pocket` پیش‌فرض)؛ لیست موتورهای نصب‌شده از
  `/api/config` می‌آید. `/api/phonemize` و `/api/tts-phonemes` فقط برای pocket
  هستند (موتورهای بدون مرحلهٔ فونم این endpointها را نمی‌پذیرند).
- صداهای بارگذاری‌شده در `uploads/voices/` ذخیره می‌شوند (در گیت نیستند).

## نکات مهم و رفع مشکل

- **خطای `NOT_FOUND: ...tokenizer_ph.model` یا `ModuleNotFoundError: No module named 'normalize_fa'`**:
  پکیج ONNXِ دانلودشده قدیمی است و آن دو فایل را ندارد؛ دستور دانلود مرحلهٔ ۲ را دوباره
  اجرا کنید (فقط فایل‌های تازه دانلود می‌شوند).

- **صدای مرجع**: حتماً ≤ ۵ ثانیه باشد؛ طولانی‌تر باعث می‌شود مدل جملهٔ خودش را ادامه
  دهد به جای متن شما. در دمو و موتور ONNX برش خودکار انجام می‌شود. صدایی که هجای
  اولش بسیار بلندتر از بقیه است نیز بهطور خودکار اصلاح می‌شود (در غیر این صورت مدل
  آن شروع را روی کلمهٔ اول هر بخش بازتولید می‌کند). این اصلاح برای همهٔ صداها کافی
  نیست؛ اگر با یک صدای مرجع خروجی بی‌ربط به متن شد، صدای مرجع را عوض کنید.
- **تکرار یا خروجی معیوب**: موتور ONNX هر بخش را تا ۳ بار تولید می‌کند و بهترین را
  برمی‌گزیند (سکوت، انفجار-سکوت، کلمات افتاده، طول غیرعادی، سکوت میان‌جمله). اگر باز
  هم مشکل بود، دوباره اجرا کنید — تصادفی است. برای بازتولید دقیق `--seed 42` بدهید.
- **فونم‌ها مستقیم**: مدل متن فارسی خام نمی‌فهمد؛ همیشه از `phonemise()` یا
  `synthesize_text()` رد کنید. (در CLI مسیر ONNX، دادن رشتهٔ فونم هم پشتیبانی می‌شود.)
- **کلمات انگلیسی**: متن فارسی وسط انگلیسی (مثل «ویندوز»، «network») خودکار به خط
  فارسی تبدیل می‌شود — در غیر این صورت حذف می‌شوند.
- **متن طولانی بدون نقطه‌گذاری**: G2P در پنجره‌های ≤۳۰ کلمه با برش روی حرف ربط اجرا
  می‌شود؛ جملهٔ سراسری بدون نقطه‌گذاری از ~۴۵ کلمه به بالا وگرنه خروجی تکراری میداد.

## معماری و کیفیت صدا

چون مدل تصادفی (stochastic) است و گاهی خروجی معیوب میدهد، موتور ONNX لایه‌های
کنترل کیفیت قابل توجهی دارد (جزئیات و اعداد در `docs/`):

- **برنامه‌ریزی عبارات آگاه از نقطه‌گذاری** — ویرگول ۰٫۱۶s (نفس کوتاه)، دونقطه/خط
  تیره ۰٫۲۶s (مکث واقعی)، پایان جمله ۰٫۴۵s؛ عبارات کوتاه و افعال سبک آغازین ادغام
  می‌شوند تا کلمه‌ای نیفتد.
- **بسته‌بندی چانکها روی مرز واژه** — بودجهٔ ~۱۸ توکن؛ اصلاح مرز برای اضافه، حرف ربط،
  افعال سبک و حرف اضافه؛ چانکهای یک‌دو توکنی که بد درمی‌آیند ادغام می‌شوند.
- **تولید موازی** چانکهای مستقل (تا ۴ worker) + کش صدای مرجع (LRU، ۴ مورد).
- **تطبیق بلندی** بخشها به میانه + گارد پیک + fade کوتاه برای خروجی پیوسته.
- **فشرده‌سازی سکوت**های اضافی که مدل در میان جمله تولید می‌کند.
- **اعتبارسنجی**: موج خروجی ONNX در برابر torch با نویز یکسان ۷٫۵e-۴ اختلاف
  (ناشنیدنی) و هم‌سرعت (RTF ~۰٫۸۸×؛ جزئیات در `scripts/test_tts_onnx.py`).

## مستندات فنی

- [`docs/onnx-feasibility.md`](docs/onnx-feasibility.md) — امکان‌سنجی export ONNX:
  پنج گراف مدل، موانع export و راه‌حلها، نتایج عددی هر جزء.
- [`docs/onnx-optimizations.md`](docs/onnx-optimizations.md) — بهینه‌سازی‌های پیاده‌شده
  (K/V-only، IOBinding، موتور هیبریدی)، اندازه‌گیری‌ها، و یکپارچه‌سازی نهایی.

## اعتبارها و مجوزها

وزن‌های مدل ساختهٔ این مخزن نیستند؛ این پروژه از مدل‌های منتشرشدهٔ دیگران استفاده می‌کند:

| بخش | مدل / کد | سازنده | مجوز |
|---|---|---|---|
| TTS فارسی + کلونینگ صدا | [`mehdi-hf/pocket-tts-farsi-v2`](https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2) | `mallahyari` — کد و خط لولهٔ آموزش: [`mallahyari/pocket-tts`](https://github.com/mallahyari/pocket-tts) | **CC-BY-NC-4.0** |
| G2P فارسی→فونم | [`mehdi-hf/Homo-GE2PE-Persian-HF`](https://huggingface.co/mehdi-hf/Homo-GE2PE-Persian-HF) | بازبسته‌بندی از [`MahtaFetrat/Homo-GE2PE-Persian`](https://huggingface.co/MahtaFetrat/Homo-GE2PE-Persian) نوشتهٔ **Elnaz Rahmati** و همکاران | MIT © 2025 Elnaz Rahmati |
| کتابخانه و معماری پایه | [`pocket-tts`](https://pypi.org/project/pocket-tts/) نسخهٔ ۳.۱.۰ | [Kyutai](https://kyutai.org) | MIT |

**هشدارهای مجوز:**

- مدل pocket با مجوز **CC-BY-NC-4.0** منتشر شده است (محدودیتی که از دادهٔ آموزش
  به ارث رسیده) و استفادهٔ تجاری از خروجی آن مجاز نیست.

**دربارهٔ G2P:** آنچه در `mehdi-hf/Homo-GE2PE-Persian-HF` قرار دارد مدل جدیدی نیست؛ وزن‌ها بایت‌به‌بایت همان `MahtaFetrat/Homo-GE2PE-Persian` هستند و تغییر فقط در بسته‌بندی است (فرمت `from_pretrained` بدون وابستگی به Parsivar). همهٔ اعتبار مدل به نویسندگان اصلی می‌رسد.

کد این مخزن (اسکریپت‌ها و رابط وب) نوشتهٔ همین پروژه است؛ مدل‌ها و کتابخانهٔ پایه متعلق به سازندگان بالا هستند.

## نکته فنی نصب (پچ فورک)

پکیج PyPI نسخه ۳.۱.۰ سه فلگ `capitalize_first_letter` و... را نمی‌شناسد که بدون آن‌ها
کلمهٔ اول هر chunk حذف می‌شود. سه فایل فورک `mallahyari/pocket-tts` روی
`env/Lib/site-packages/pocket_tts/` جایگزین شده‌اند:
`utils/config.py`, `models/text_chunking.py`, `models/tts_model.py`.
اگر محیط را از نو ساختید، این سه فایل را دوباره از
`https://cdn.jsdelivr.net/gh/mallahyari/pocket-tts@main/<path>` بگیرید و جایگزین کنید.
(این پچ فقط مسیر torch را نیاز دارد؛ مسیر ONNX از پکیج PyPI استفاده نمی‌کند.)
