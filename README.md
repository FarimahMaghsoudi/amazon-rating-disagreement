# تحلیل اختلاف امتیاز کاربران برای محصولات یکسان در آمازون

**درس:** تحلیل داده — پاییز ۱۴۰۵  
**پژوهشگر:** فریماه مقصودی  
**وضعیت پروژه:** فاز سوم تکمیل شده — مدل‌سازی پیش‌بینانه، ارزیابی و تحلیل اختلاف امتیاز کاربران
**مسیر انتخابی:** مسیر ب، Amazon Reviews’23 (تحلیل چندمنبعی/چندوجهی)

## ۱. معرفی و سؤال پژوهش

میانگین امتیاز یک محصول به‌تنهایی نشان نمی‌دهد کاربران تا چه اندازه درباره آن اتفاق‌نظر دارند. دو محصول با میانگین مشابه ممکن است توزیع امتیازهای بسیار متفاوتی داشته باشند. این پروژه اختلاف امتیاز کاربران **برای یک محصول یکسان** را بررسی می‌کند و در مراحل بعد ارتباط آن را با جنبه‌های مطرح‌شده در نقدها و امکان تعمیم الگوها بین دسته‌های مختلف محصولات مطالعه خواهد کرد.

**سؤال اصلی:** چه جنبه‌هایی از تجربه گزارش‌شده کاربران با تفاوت امتیازهای ثبت‌شده برای یک محصول یکسان ارتباط دارند و این الگوها تا چه اندازه میان دسته‌های مختلف محصولات قابل تعمیم‌اند؟

- **واحد تحلیل اختلاف امتیاز:** محصول در سطح `parent_asin`، با بررسی حساسیت در سطح `asin`.
- **واحد تحلیل متن:** نقد کاربر (`review`).
- **تحلیل مکمل:** پیش‌بینی امتیاز نقد از متن و ویژگی‌های مجاز محصول؛ این تحلیل جایگزین سؤال اصلی نیست.

تفسیر نتایج بر اساس **ارتباط آماری** است، نه اثبات علت قطعی اختلاف امتیاز.

## ۲. داده‌ها و منبع دریافت

منبع رسمی: [Amazon Reviews’23](https://amazon-reviews-2023.github.io/).

| دسته | نقدها | محصولات دارای نقد (`parent_asin`) | رکوردهای Metadata |
|---|---:|---:|---:|
| `All_Beauty` | 701,528 | 112,565 | 112,590 |
| `Health_and_Personal_Care` | 494,121 | 60,274 | 60,293 |
| `Appliances` | 2,128,605 | 94,319 | 94,327 |
| **مجموع** | **3,324,254** | **267,158** | **267,210** |

برای هر دسته از دو منبع استفاده می‌شود: فایل **Reviews** (متن، عنوان، امتیاز، زمان، شناسه‌ها و ...) و فایل **Metadata** (عنوان محصول، ویژگی‌ها، توضیحات، قیمت و نشانی تصاویر). اتصال این دو منبع بر اساس `parent_asin` انجام می‌شود.

### آماده‌سازی فایل‌های خام

فایل‌های مربوط به این سه دسته را از منبع رسمی دریافت کرده و با **نام‌های دقیق زیر** در مسیر `data/raw/` قرار دهید:

```text
data/raw/
├── All_Beauty.jsonl
├── meta_All_Beauty.jsonl
├── Health_and_Personal_Care.jsonl
├── meta_Health_and_Personal_Care.jsonl
├── Appliances.jsonl
└── meta_Appliances.jsonl
```

دستورهای این پروژه با همین فایل‌های JSONL اجرا شده‌اند. در صورتی که فایل‌های منبع را به‌شکل فشرده دریافت می‌کنید، برای سازگاری با تمام اسکریپت‌ها نسخه‌های `.jsonl` را در همین مسیر قرار دهید. فایل‌های داده خام و خروجی‌های پردازش‌شده حجیم در GitHub بارگذاری نمی‌شوند.

## ۳. ساختار مخزن

```text
amazon-rating-disagreement/
├── README.md                 # راهنمای پروژه و اجرای تحلیل‌ها
├── PROJECT_CARD.md           # تعریف علمی مسئله و طرح پژوهش
├── requirements.txt          # کتابخانه‌های لازم
├── .gitignore
├── data/
│   ├── raw/                  # شش فایل JSONL (خارج از Git)
│   └── processed/            # داده‌های میانی و نمونه متنی (خارج از Git)
├── src/                      # اسکریپت‌های تحلیل فاز اول
├── figures/                  # نمودارهای گزارش
├── reports/                  # نتایج CSV/JSON و گزارش phase1.pdf
├── docs/                     # مستندات روش‌شناسی و سیاست پاک‌سازی
└── notebooks/                # فضای تحلیل اکتشافی در صورت نیاز
```

اطلاعات دقیق‌تر درباره سؤال‌های پژوهشی، خط مبنا، تقسیم داده و خطرات نشت اطلاعات در [`PROJECT_CARD.md`](PROJECT_CARD.md) و سیاست پاک‌سازی در [`docs/data_cleaning_policy.md`](docs/data_cleaning_policy.md) ثبت شده است.

## ۴. راه‌اندازی محیط در Windows / PowerShell

دستورهای زیر باید از **ریشه مخزن**، یعنی پوشه `amazon-rating-disagreement`، اجرا شوند.

```powershell
# فقط برای ایجاد محیط در اولین اجرا
py -m venv .venv

# در صورت محدودیت اجرای اسکریپت در PowerShell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

# فعال‌سازی محیط
.\.venv\Scripts\Activate.ps1

# نصب وابستگی‌ها
python -m pip install -r requirements.txt
```

کتابخانه‌های استفاده‌شده شامل `numpy`، `pandas`، `matplotlib`، `scikit-learn`، `tqdm`، `ipykernel` و `langdetect` هستند. برای بازتولید ممیزی زبان، مطمئن شوید `requirements.txt` شامل `langdetect>=1.0.9,<2` است.

در اجرای مجدد، اگر `.venv` موجود است فقط آن را فعال کنید؛ نیازی به ساخت دوباره محیط نیست.

## ۵. بازتولید نتایج فاز اول

پس از قرار دادن شش فایل JSONL در `data/raw/` و نصب وابستگی‌ها، اسکریپت‌ها را به ترتیب زیر اجرا کنید:

```powershell
python src/01_inspect_data.py
python src/02_dataset_overview.py
python src/03_product_disagreement.py
python src/04_visualize_disagreement.py
python src/05_inspect_product_reviews.py
python src/06_aspect_exploration.py
python src/07_sample_reviews.py
python src/08_quality_audit.py
python src/09_multimodal_join_audit.py
python src/10_review_length_analysis.py
python src/11_temporal_language_audit.py
```

| اسکریپت | هدف و خروجی اصلی |
|---|---|
| `01_inspect_data.py` | بررسی نمونه رکوردها و ساختار فیلدها در ترمینال |
| `02_dataset_overview.py` | حجم داده و توزیع امتیازها؛ `reports/phase1_dataset_overview.json` |
| `03_product_disagreement.py` | شاخص‌های پراکندگی هر محصول؛ CSVهای `data/processed/` و `reports/phase1_disagreement_summary.csv` |
| `04_visualize_disagreement.py` | شش نمودار در `figures/` برای میانگین/پراکندگی و دو محصول متضاد |
| `05_inspect_product_reviews.py` | مشاهده نمونه نقدهای مثبت و منفی دو محصول در ترمینال |
| `06_aspect_exploration.py` | بررسی اولیه واژه‌های مرتبط با جنبه‌ها؛ `reports/phase1_aspect_exploration.csv` |
| `07_sample_reviews.py` | نمونه‌گیری متنی؛ `data/processed/phase1_text_sample.csv` و گزارش‌های نمونه‌گیری |
| `08_quality_audit.py` | ممیزی نقص، مقادیر نامعتبر و تکراری احتمالی؛ دو CSV کیفیت و missingness |
| `09_multimodal_join_audit.py` | بررسی اتصال Reviews/Metadata و پوشش منابع؛ `reports/phase1_multimodal_coverage.csv` |
| `10_review_length_analysis.py` | طول نقد بر حسب امتیاز؛ CSV و دو نمودار در `figures/` |
| `11_temporal_language_audit.py` | بازه زمانی، نویسه‌ها و تخمین نمونه‌ای زبان؛ سه CSV در `reports/` |

**بذر تصادفی:** در نمونه‌گیری مرحله ۱۶ (`07_sample_reviews.py`) مقدار پایه `SEED = 42` و در ممیزی زبان (`11_temporal_language_audit.py`) مقدار پایه `SEED = 42` استفاده شده است؛ جزئیات انتخاب تصادفی در کد ثبت شده‌اند. تحلیل‌های اکتشافی این مراحل با داده خام یکسان و ترتیب ثابت رکوردها قابل بازتولید هستند.

> **توجه:** خروجی‌های `data/processed/` در مخزن Git نگهداری نمی‌شوند و در اجرای مجدد از روی داده خام تولید می‌شوند. اسکریپت‌های ۰۴ تا ۰۷ برای اجرا به خروجی مرحله ۰۳ نیاز دارند.

## ۶. مهم‌ترین نتایج فاز اول

- مجموعاً **۳٬۳۲۴٬۲۵۴** نقد بررسی شده است. تمام نقدهای بررسی‌شده بر اساس `parent_asin` به Metadata متناظر در همان دسته متصل شده‌اند.
- در ممیزی اولیه، **۳۵٬۰۶۴ نقد تکراری احتمالی** یافت شده که هنوز حذف نشده‌اند و نیازمند بررسی بیشترند.
- پوشش هم‌زمان **متن نقد + URL تصویر محصول** برای هر سه دسته حدود **۹۹٫۹٪** است؛ این عدد به معنی آزمایش موفق دانلود تصاویر نیست.
- پوشش هم‌زمان **متن + URL تصویر + قیمت** به‌ترتیب برای Beauty، Health و Appliances برابر **۲۶٫۴۲٪، ۳۴٫۱۸٪ و ۷۵٫۱۰٪** است.
- درصد نقدهای دارای **حداقل ۲۰ واژه** در سه دسته به‌ترتیب **۴۹٫۷۵٪، ۵۱٫۲۹٪ و ۴۴٫۵۹٪** است؛ بنابراین فیلتر طول متن بر ترکیب امتیازها اثر می‌گذارد.
- نقدها از **اکتبر ۲۰۰۰ تا سپتامبر ۲۰۲۳** را پوشش می‌دهند. تشخیص زبان در نمونه ۳٬۰۰۰ نقدی دارای حداقل ۲۰ واژه، **۹۹٫۶۷٪ انگلیسی** گزارش کرده است؛ این نسبت برآوردی برای کل نقدها نیست.
- نمونه اکتشافی متن شامل **۱۲٬۲۲۶ نقد از ۹۰۰ محصول** است؛ این نمونه به‌طور هدفمند از گروه‌های کم‌اختلاف و پر‌اختلاف انتخاب شده و نماینده تصادفی تمام محصولات نیست.

گزارش تفصیلی: [`reports/phase1.pdf`](reports/phase1.pdf).

## ۷. تصمیم‌های روش‌شناختی و محدودیت‌ها

- **اختلاف امتیاز** در سطح محصول محاسبه می‌شود. مقایسه انحراف معیار بدون توجه به میانگین امتیاز می‌تواند گمراه‌کننده باشد؛ چون امتیازها در بازه ۱ تا ۵ محدود شده‌اند.
- **حذف خودکار داده‌ها انجام نشده است.** نقدهای تکراری احتمالی، داده‌های گمشده و متن‌های کوتاه طبق سیاست پاک‌سازی و با توجه به تحلیل مدیریت خواهند شد.
- برای ارزیابی مدل، تفکیک آموزش/آزمون باید در سطح **`parent_asin`** انجام شود؛ همچنین طرح **Leave-One-Category-Out** برای سنجش تعمیم‌پذیری میان سه دسته پیش‌بینی شده است.
- متغیرهای Metadata مانند `average_rating` و `rating_number` ممکن است حاوی **نشت اطلاعات** باشند و بدون طراحی زمانی معتبر، ویژگی مستقیم پیش‌بینی امتیاز نخواهند بود.
- استخراج خودکار جنبه‌ها، TF-IDF/NMF، مدل پیش‌بینی و تحلیل احساسات در سطح جنبه **برنامه مراحل بعدی** هستند و نباید به‌عنوان نتایج اجراشده فاز اول معرفی شوند.
- داده‌ها مشاهده‌ای هستند؛ الگوهای نقدها **علت قطعی** امتیازهای متفاوت را اثبات نمی‌کنند.

## ۸. مستندات و وضعیت تحویل

- [`PROJECT_CARD.md`](PROJECT_CARD.md): صورت‌بندی علمی و نقشه پژوهش.
- [`docs/data_cleaning_policy.md`](docs/data_cleaning_policy.md): سیاست پیشنهادی پاک‌سازی.
- [`reports/phase1.pdf`](reports/phase1.pdf): گزارش تحلیل اکتشافی فاز اول.
- `src/` و `reports/`: کد و خروجی‌های بازتولیدپذیر فاز اول.

پس از بازبینی همه فایل‌ها و ثبت Commit نهایی، نسخه فاز اول باید با تگ Git به نام `phase-1` مشخص شود. **فایل `AI_USAGE.md` نیز طبق سیاست عمومی صورت پروژه الزامی است** و باید قبل از تحویل نهایی، نقش ابزارهای هوش مصنوعی و نحوه اعتبارسنجی خروجی آن‌ها را مستند کند.

## ۹. یادداشت حقوقی و اخلاقی

داده‌ها از مجموعه عمومی Amazon Reviews’23 دریافت می‌شوند. شرایط استفاده و انتشار مجدد باید مطابق شرایط منبع اصلی رعایت شود. داده‌های خام و اطلاعات شناسایی‌کننده کاربران در مخزن عمومی بازنشر نمی‌شوند. یافته‌ها فقط در محدوده داده‌های بررسی‌شده و با ذکر محدودیت‌های نمونه‌گیری و سوگیری گزارش می‌شوند.


## ۱۰. فاز دوم: آماده‌سازی داده، مهندسی ویژگی و کشف الگو

### ۱۰.۱. بررسی اولیه فایل‌های ورودی

در نخستین مرحله فاز دوم، دسترسی به فایل‌های خام و
اعتبار ساختاری اولیه آن‌ها بررسی شد.

این بررسی برای اطمینان از وجود فایل‌های موردنیاز،
فیلدهای ضروری و معتبر بودن امتیازها انجام شده است.

**داده‌های مورد بررسی:**

- All_Beauty
- Health_and_Personal_Care
- Appliances

برای هر دسته، دو فایل Reviews و Metadata بررسی شد.

**اسکریپت اجرا:**

`src/phase2_01_check_inputs.py`

**دستور اجرا:**

```powershell
python src/phase2_01_check_inputs.py
```

**نتایج:**

- هر شش فایل ورودی با موفقیت شناسایی شدند.
- از هر فایل ۱۰۰۰ رکورد ابتدایی غیرخالی بررسی شد.
- مجموعاً ۶۰۰۰ رکورد مورد بررسی قرار گرفت.
- در رکوردهای بررسی‌شده، هیچ مقدار گمشده‌ای در
  فیلدهای ضروری شناسایی نشد.
- هیچ امتیاز نامعتبری شناسایی نشد.
- مقادیر گمشده قابل‌توجهی در ویژگی قیمت مشاهده شد.
- در این مرحله هیچ رکوردی حذف یا اصلاح نشد.

**خروجی:**

`reports/phase2/input_preflight.json`

**محدودیت:**

این بررسی فقط شامل رکوردهای ابتدایی فایل‌ها بوده و
نمونه‌گیری تصادفی یا ممیزی کامل کیفیت داده‌ها نیست.
بنابراین نتایج آن به کل مجموعه‌داده تعمیم داده نمی‌شوند.

گزارش فارسی مراحل فاز دوم در فایل
`reports/phase2_draft.md` نگهداری خواهد شد.
### ۱۰.۲. اعتبارسنجی نمونه متنی فاز اول

پیش از شروع استخراج ویژگی‌های متنی، سازگاری نمونه تولیدشده در فاز اول با گزارش‌های نمونه‌گیری بررسی شد.

**اسکریپت:**

`src/phase2_02_audit_sample.py`

**دستور اجرا:**

`python src/phase2_02_audit_sample.py`

**فایل‌های ورودی:**

- `data/processed/phase1_text_sample.csv`
- `reports/phase1_selected_products.csv`
- `reports/phase1_sampling_summary.csv`

**نتایج:**

- تعداد نقدهای نمونه: ۱۲٬۲۲۶
- تعداد محصولات نمونه: ۹۰۰
- محصولات دارای نقد مثبت و منفی: ۷۱۱
- درصد محصولات دارای هر دو گروه: ۷۹٪
- نتیجه پنج کنترل اعتبارسنجی: موفق (`PASS`)

این مرحله فقط سازگاری نمونه را بررسی می‌کند و هیچ تغییری در داده‌های اصلی ایجاد نمی‌کند.

**خروجی:**

`reports/phase2/sample_audit.json`

**محدودیت:** نمونه فاز اول هدفمند است و نتایج آن بدون بررسی تکمیلی به کل مجموعه‌داده تعمیم داده نمی‌شوند.
### ۱۰.۳. آماده‌سازی و نرمال‌سازی متن نقدها

در قدم سوم فاز دوم، نمونه متنی فاز اول برای استخراج ویژگی‌های متنی آماده شد.

**هدف:** ایجاد نسخه استاندارد متن و بررسی مشکلات احتمالی، بدون حذف نقدها یا تغییر داده اصلی.

**اسکریپت:**

`src/phase2_03_prepare_text.py`

**دستور اجرا:**

`python src/phase2_03_prepare_text.py`

**فایل ورودی:**

`data/processed/phase1_text_sample.csv`

**عملیات انجام‌شده:**

- نرمال‌سازی Unicode با روش NFC
- یکسان‌سازی فاصله‌های اضافی
- حفظ ستون اصلی متن و ایجاد ستون `text_prepared`
- شناسایی متن‌های خالی و کوتاه
- علامت‌گذاری رکوردهای دارای امضای تکراری احتمالی
- حفظ تمام رکوردها بدون حذف خودکار

**نتایج اجرا:**

- نقدهای ورودی و خروجی: ۱۲٬۲۲۶
- محصولات حفظ‌شده: ۹۰۰
- متن‌های خالی: صفر
- متن‌های تغییرکرده: صفر
- ردیف‌های دارای امضای تکراری احتمالی: ۱۶۰
- ردیف‌های مازاد بر اولین امضای هر گروه: ۸۶

**فایل خروجی:**

`data/processed/phase2_text_prepared.csv`

**گزارش کنترل کیفیت:**

`reports/phase2/text_preprocessing_audit.json`

فایل پردازش‌شده از روی نمونه فاز اول بازتولید می‌شود و نیازی به ذخیره آن در GitHub نیست.

**محدودیت:** موارد دارای امضای تکراری هنوز تکراری قطعی محسوب نمی‌شوند و در این مرحله حذف نشده‌اند.
### ۱۰.۴. مهندسی ویژگی‌های ساختاریافته

در قدم چهارم فاز دوم، ویژگی‌هایی از نقدهای کاربران و اطلاعات محصولات استخراج شد.

**هدف:** ترکیب ویژگی‌های سطح نقد و سطح محصول برای پشتیبانی از تحلیل متن و بررسی اختلاف امتیازها.

**اسکریپت:**

`src/phase2_04_structured_features.py`

**دستور اجرا:**

`python src/phase2_04_structured_features.py`

**ورودی:**

`data/processed/phase2_text_prepared.csv`

و فایل‌های Metadata موجود در `data/raw/`.

**نتایج:**

- ۱۲٬۲۲۶ نقد بدون کاهش تعداد رکورد پردازش شدند.
- تمام ۹۰۰ محصول منتخب به Metadata متصل شدند.
- زمان ثبت نامعتبر یا بعد از مرجع شناسایی نشد.
- قیمت عددی قابل‌استفاده برای ۵۱۰ محصول از ۹۰۰ محصول موجود نبود.
- هیچ جایگذاری داده گمشده یا مقیاس‌بندی انجام نشد.

**خروجی داده:**

`data/processed/phase2_structured_features.csv`

**گزارش کنترل کیفیت:**

`reports/phase2/structured_feature_audit.json`

**فرهنگ ویژگی‌ها:**

`docs/feature_dictionary.md`

ویژگی‌های ساخته‌شده در مراحل بعدی، با توجه به سؤال پژوهشی و خطر نشت اطلاعات، برای تحلیل انتخاب خواهند شد.
در کنترل تکمیلی کیفیت ویژگی‌ها، هیچ رکورد تکراری Metadata برای محصولات منتخب، هیچ مقدار نامعتبر یا گمشده در `helpful_votes` و هیچ مقدار نامشخص در `verified_purchase_flag` شناسایی نشد. همچنین میانه طول نقدها ۴۰ واژه بود. مجموعاً ۱۵ ویژگی مهندسی‌شده ایجاد شد.
### ۱۰.۵. بازنمایی متن با TF-IDF

در قدم پنجم فاز دوم، متن نقدهای آماده‌شده به بردارهای عددی TF-IDF تبدیل شد.

**هدف:** ایجاد بازنمایی عددی متن برای مراحل کاهش بُعد، خوشه‌بندی و تحلیل الگوهای محتوایی.

**اسکریپت:**

`src/phase2_05_tfidf.py`

**دستور اجرا:**

`python src/phase2_05_tfidf.py`

**ورودی:**

`data/processed/phase2_structured_features.csv`

**تنظیمات اصلی:**

- Unigram و Bigram
- `min_df=5`
- `max_df=0.95`
- `max_features=6000`
- `sublinear_tf=True`
- نرمال‌سازی L2
- بدون حذف خودکار Stopwordها

**نتایج:**

- تعداد نقدها: ۱۲٬۲۲۶
- تعداد ویژگی‌های متنی: ۶٬۰۰۰
- تعداد وزن‌های غیرصفر: ۶۷۲٬۱۴۷
- تنکی ماتریس: ۹۹٫۰۸۳۷٪
- بردارهای کاملاً صفر: صفر
- میانه ویژگی‌های غیرصفر در هر نقد: ۴۳

**خروجی‌های اصلی:**

- `data/processed/phase2_tfidf_matrix.npz`
- `data/processed/phase2_tfidf_vocabulary.csv`
- `data/processed/phase2_tfidf_rows.csv`
- `reports/phase2/tfidf_audit.json`
- `reports/phase2/tfidf_top_terms.csv`

بازنمایی فعلی برای تحلیل اکتشافی است. پیش از تفسیر موضوعات یا خوشه‌ها، تأثیر واژه‌های عمومی و تنظیمات واژگان بررسی خواهد شد.

در مدل‌سازی پیش‌بینانه، واژگان و وزن‌های IDF باید فقط با داده آموزش برازش شوند.
### ۱۰.۶. کاهش بُعد متن با TruncatedSVD

در قدم ششم فاز دوم، ماتریس TF-IDF با استفاده از روش TruncatedSVD به بازنمایی کم‌بُعد LSA تبدیل شد.

**هدف:** فشرده‌سازی ویژگی‌های متنی، بررسی ساختار داده و آماده‌سازی بازنمایی برای کشف الگو.

**اسکریپت:**

`src/phase2_06_lsa.py`

**دستور اجرا:**

`python src/phase2_06_lsa.py`

**تنظیمات:**

- تعداد مؤلفه‌ها: ۵۰
- الگوریتم: `randomized`
- تکرارهای الگوریتم: ۷
- بذر تصادفی: ۴۲

**نتایج اصلی:**

- ابعاد ورودی: ۱۲٬۲۲۶ × ۶٬۰۰۰
- ابعاد خروجی: ۱۲٬۲۲۶ × ۵۰
- واریانس توضیح‌داده‌شده تجمعی: ۱۰٫۲۸٪
- واریانس توضیح‌داده‌شده محورهای نمودار دوبعدی: ۰٫۸۷٪
- تعداد بردارهای صفر: صفر

در نمودار دسته‌های محصول، تفاوت نسبی توزیع برخی دسته‌ها همراه با هم‌پوشانی گسترده مشاهده شد.

در نمودار گروه‌های امتیازی، تفکیک بصری مشخصی میان نقدهای مثبت، منفی و خنثی مشاهده نشد.

مؤلفه اول عمدتاً دارای بارگذاری بالا برای واژه‌های عمومی بود.

**گزارش:**

`reports/phase2/lsa_k50_seed42_audit.json`

**فهرست واژه‌های مؤلفه‌ها:**

`reports/phase2/lsa_k50_seed42_component_terms.csv`

**نمودارها:**

- `figures/phase2/lsa_k50_seed42_by_category.png`
- `figures/phase2/lsa_k50_seed42_by_rating_group.png`
- `figures/phase2/lsa_k50_seed42_variance.png`

بازنمایی ۵۰بُعدی فعلی به‌عنوان Baseline نگهداری می‌شود. تعداد مؤلفه‌ها و اثر واژه‌های عمومی در تحلیل‌های مقایسه‌ای بعدی بررسی خواهد شد.
### ۱۰.۷. تحلیل حساسیت بازنمایی متن

در قدم هفتم فاز دوم، اثر تعداد مؤلفه‌های LSA و حذف محدود واژه‌های عمومی بر حفظ ساختار همسایگی نقدها بررسی شد.

**اسکریپت:**

`src/phase2_07_representation_sensitivity.py`

**دستور اجرا:**

`python src/phase2_07_representation_sensitivity.py`

**تنظیمات آزمایش:**

- دو نسخه TF-IDF: Baseline و Filtered
- تعداد مؤلفه‌های LSA: ۵۰ و ۱۰۰
- حذف محدود ۹ واژه عمومی در نسخه Filtered
- حفظ واژه‌های نفی مهم
- زیرنمونه تشخیصی: ۴۰۰ نقد
- تعداد همسایه‌ها: ۱۰
- Seed: برابر ۴۲

**نتایج اصلی:**

- Baseline، ۵۰ مؤلفه: حفظ همسایگی ۲۷٫۷۰٪
- Baseline، ۱۰۰ مؤلفه: حفظ همسایگی ۳۷٫۴۷٪
- Filtered، ۵۰ مؤلفه: حفظ همسایگی ۲۹٫۰۰٪
- Filtered، ۱۰۰ مؤلفه: حفظ همسایگی ۳۷٫۴۸٪

افزایش تعداد مؤلفه‌ها از ۵۰ به ۱۰۰ در هر دو بازنمایی باعث حفظ بهتر همسایگی شد.

مقایسه مستقیم دو نسخه براساس این معیار محدودیت دارد؛ زیرا همسایگان مرجع برای هر نسخه از فضای TF-IDF همان نسخه استخراج شده‌اند.

**خروجی‌ها:**

- `reports/phase2/representation_sensitivity_audit.json`
- `reports/phase2/representation_sensitivity_results.csv`
- `reports/phase2/representation_sensitivity_terms.csv`
- `figures/phase2/representation_sensitivity_neighbors.png`

**نتیجه:** هیچ بازنمایی به‌عنوان گزینه نهایی انتخاب نشده است. انتخاب نهایی پس از ارزیابی خوشه‌بندی و پایداری انجام خواهد شد.
### ۱۰.۸. خوشه‌بندی اکتشافی نقدها با K-Means

در قدم هشتم فاز دوم، نقدهای کاربران با الگوریتم K-Means خوشه‌بندی شدند.

**هدف:** شناسایی الگوهای واژگانی مشترک و بررسی ارتباط اولیه آن‌ها با گروه‌های امتیازی و دسته‌های محصول.

**اسکریپت:**

`src/phase2_08_cluster_reviews.py`

**دستور اجرا:**

`python src/phase2_08_cluster_reviews.py`

**روش:**

- استفاده از بازنمایی‌های LSA با ۱۰۰ مؤلفه
- مقایسه نسخه‌های Baseline و Filtered
- بررسی تعداد خوشه‌های ۴، ۶، ۸ و ۱۰
- اجرای K-Means با `random_state=42` و `n_init=5`
- محاسبه Silhouette روی زیرنمونه ثابت ۱۰۰۰ نقدی
- بررسی اندازه و پروفایل واژگانی خوشه‌ها

**نتایج اصلی:**

- تعداد نقدهای خوشه‌بندی‌شده: ۱۲٬۲۲۶
- تعداد آزمایش‌ها: ۸
- بیشترین Silhouette مشاهده‌شده: ۰٫۰۲۸۷۲
- حالت متناظر: Filtered با ۱۰ خوشه
- تعداد خوشه‌های کوچک‌تر از یک درصد: صفر

مقادیر Silhouette در تمام آزمایش‌ها نزدیک صفر بودند؛ بنابراین تفکیک خوشه‌ها ضعیف ارزیابی شد.

بااین‌حال، بعضی خوشه‌ها شامل واژه‌ها و عبارت‌های مرتبط با نفی عملکرد، محصولات مو، فیلتر آب و دستگاه یخ‌ساز بودند.

در حالت Filtered با ۱۰ خوشه، سهم نقدهای منفی در خوشه ۲ برابر ۶۸٫۵۶ درصد و سهم نقدهای مثبت در خوشه ۵ برابر ۷۰٫۵۸ درصد بود.

برخی خوشه‌ها نیز تمرکز بالایی در یک دسته محصول داشتند. بنابراین این ارتباط‌ها هنوز به‌عنوان نتیجه اختلاف تجربه کاربران برای یک محصول یکسان تفسیر نمی‌شوند.

**خروجی‌ها:**

- `reports/phase2/clustering_kmeans_audit.json`
- `reports/phase2/clustering_kmeans_comparison.csv`
- `reports/phase2/clustering_kmeans_profiles.csv`
- `figures/phase2/clustering_kmeans_silhouette.png`
- `data/processed/phase2_cluster_assignments.csv`

**وضعیت:** بازنمایی Filtered با ۱۰ خوشه یک نامزد بررسی پایداری است و هنوز مدل نهایی انتخاب نشده است.
### ۱۰.۹. ارزیابی پایداری خوشه‌بندی K-Means

در قدم نهم فاز دوم، پایداری خوشه‌بندی در برابر تغییر مقداردهی اولیه و تغییر زیرنمونه‌های آموزشی بررسی شد.

**اسکریپت:**

`src/phase2_09_cluster_stability.py`

**دستور اجرا:**

`python src/phase2_09_cluster_stability.py`

**روش:**

- مقایسه بازنمایی‌های Baseline و Filtered
- تعداد خوشه: ۱۰
- تعداد مؤلفه‌های LSA: ۱۰۰
- ارزیابی تغییر Seed با مقادیر ۷، ۲۱ و ۹۹
- ارزیابی زیرنمونه‌گیری ۸۰درصدی
- استفاده از مجموعه ثابت ۱۰۰۰ نقدی برای مقایسه تقسیم‌بندی‌های زیرنمونه‌ای
- استفاده از معیار Adjusted Rand Index یا ARI

**نتایج اصلی:**

| شاخص | Baseline | Filtered |
|---|---:|---:|
| میانگین ARI تغییر Seed | ۰٫۵۸۴۱۶ | ۰٫۴۷۶۰۹ |
| میانگین ARI زیرنمونه‌گیری | ۰٫۶۰۹۲۷ | ۰٫۵۰۴۵۹ |
| میانگین ARI جفت‌به‌جفت | ۰٫۵۵۷۲۴ | ۰٫۴۶۰۷۹ |

بازنمایی Baseline در میانگین آزمایش‌های انجام‌شده، توافق بیشتری میان تقسیم‌بندی‌ها نشان داد.

بااین‌حال، هر دو بازنمایی نسبت به شرایط اجرا حساس بودند و مقادیر پایین Silhouette از قدم هشتم همچنان محدودیت مهمی محسوب می‌شوند.

**خروجی‌ها:**

- `reports/phase2/clustering_stability_k10_audit.json`
- `reports/phase2/clustering_stability_k10_seeds.csv`
- `reports/phase2/clustering_stability_k10_pairwise.csv`
- `reports/phase2/clustering_stability_k10_subsamples.csv`
- `figures/phase2/clustering_stability_k10_seeds.png`
- `figures/phase2/clustering_stability_k10_subsamples.png`

**وضعیت:** هنوز هیچ مدل نهایی انتخاب نشده است. برای پاسخ به سؤال پژوهش باید ارتباط الگوهای متنی با اختلاف امتیازها در سطح محصول بررسی شود.
### ۱۰.۱۰. تحلیل جنبه‌های تجربه کاربران درون یک محصول

در قدم دهم فاز دوم، ارتباط میان اشاره به جنبه‌های تجربه کاربران و گروه امتیازی نقدها در سطح یک محصول بررسی شد.

**اسکریپت:**

`src/phase2_10_within_product_aspects.py`

**دستور اجرا:**

`python src/phase2_10_within_product_aspects.py`

**داده‌ها:**

- ۱۲٬۲۲۶ نقد
- ۹۰۰ محصول انتخاب‌شده
- ۷۱۱ محصول واجد شرایط مقایسه مثبت–منفی
- ۹ جنبه تجربه کاربران
- سه دسته All_Beauty، Health_and_Personal_Care و Appliances

**روش:**

برای هر نقد، اشاره به ۹ جنبه با فرهنگ واژگان ثابت و Regex بررسی شد.

سپس برای هر محصول، نرخ اشاره به هر جنبه در نقدهای مثبت و منفی محاسبه گردید.

اختلاف نرخ‌ها با رابطه زیر تعیین شد:

`Gap = Negative mention rate - Positive mention rate`

نتایج با وزن یکسان برای محصولات تجمیع شدند و بازه‌های توصیفی با ۱۰۰۰ تکرار Bootstrap محاسبه شد.

**نتایج برجسته:**

- خدمات و مرجوعی: +۱۳٫۹۵۹ واحد درصد
- دوام: +۶٫۳۰۷ واحد درصد
- کیفیت و جنس: +۳٫۱۴۶ واحد درصد
- عملکرد: −۵٫۶۰۶ واحد درصد
- سهولت استفاده: −۶٫۰۹۷ واحد درصد

علامت مثبت به معنای نرخ اشاره بالاتر در نقدهای منفی و علامت منفی به معنای نرخ اشاره بالاتر در نقدهای مثبت است.

جهت اختلاف تمام ۹ جنبه در بررسی حداقل ۱، ۲ و ۳ نقد از هر گروه ثابت باقی ماند.

**محدودیت اصلی:**

این مرحله فراوانی اشاره به جنبه‌ها را شناسایی می‌کند، نه احساس نسبت به هر جنبه را. نمونه نیز هدفمند بوده و نتایج آن مستقیماً به کل محصولات Amazon قابل تعمیم نیست.

**خروجی‌ها:**

- `reports/phase2/aspect_within_product_audit.json`
- `reports/phase2/aspect_within_product_summary.csv`
- `reports/phase2/aspect_threshold_sensitivity.csv`
- `reports/phase2/aspect_lexicon.csv`
- `figures/phase2/aspect_within_product_gaps.png`

خروجی‌های سطح نقد و محصول نیز در پوشه `data/processed/` قرار دارند.

**وضعیت:** تحلیل درون‌محصولی انجام شده است. مقایسه تفصیلی میان دسته‌های محصول و ادغام با ویژگی‌های ساختاریافته در قدم بعدی بررسی می‌شود.
**کنترل کیفیت فرهنگ واژگان:** نمونه‌های تطبیق‌یافته به‌صورت مقدماتی بررسی شدند. در این بررسی، یک خطای معنایی مربوط به عبارت `in return for an honest review` شناسایی و با یک قانون زمینه‌ای محدود در جنبه خدمات و مرجوعی اصلاح شد. پس از اجرای مجدد، اختلاف میانگین این جنبه به ۱۴٫۰۲۹ واحد درصد رسید و نتایج سایر جنبه‌ها ثابت ماندند. این بررسی جایگزین اعتبارسنجی مستقل با برچسب‌گذاری انسانی نیست.
### ۱۰.۱۱. مقایسه میان دسته‌ها و ادغام ویژگی‌های متنی و ساختاریافته

**هدف:** بررسی تفاوت الگوهای جنبه‌ای میان دسته‌های محصول و ارتباط توصیفی آن‌ها با ویژگی‌های ساختاریافته نقدها و Metadata محصولات.

**اسکریپت:**

`src/phase2_11_cross_category_structured.py`

**دستور اجرا:**

`python src/phase2_11_cross_category_structured.py`

**ورودی‌ها:** خروجی‌های استخراج جنبه در قدم دهم و ویژگی‌های ساختاریافته آماده‌شده در قدم چهارم.

**داده‌های تحلیل:**

- ۱۲٬۲۲۶ نقد از ۹۰۰ محصول
- ۷۱۱ محصول واجد شرایط مقایسه مثبت–منفی
- ۹ جنبه متنی
- سه دسته All_Beauty، Health_and_Personal_Care و Appliances

**روش:**

اختلاف نرخ اشاره به هر جنبه ابتدا در سطح همان محصول محاسبه شد. سپس میانگین اختلاف‌ها در هر دسته و زیرگروه ساختاریافته با وزن برابر برای محصولات به دست آمد.

مقایسه‌های زوجی میان دسته‌ها با ۱۰۰۰ تکرار Bootstrap در سطح محصول بررسی شدند.

برای ادغام متن و ویژگی‌های ساختاریافته، از گروه‌های قیمت محصول، وجود فهرست ویژگی‌های Metadata، وضعیت خرید تأییدشده و طول نقد استفاده شد.

**یافته‌های اصلی:**

از ۹ جنبه، ۶ جنبه در هر سه دسته جهت اختلاف یکسان داشتند.

جنبه خدمات و مرجوعی در هر سه دسته بیشترین اختلاف مثبت را نشان داد:

- All_Beauty: ‏۱۳٫۰۷۴+
- Health_and_Personal_Care: ‏۱۲٫۹۲۰+
- Appliances: ‏۱۵٫۹۹۶+

در مقابل، جنبه قیمت و ارزش در Beauty و Health اختلاف مثبت و در Appliances اختلاف منفی داشت.

در تحلیل قیمت، ۳۹۹ محصول از ۷۱۱ محصول واجد شرایط فاقد قیمت ثبت‌شده بودند. در گروه قیمت بالاتر، اختلاف خدمات و مرجوعی ۲۰٫۳۳۵+ و اختلاف دوام ۱۱٫۲۱۴+ واحد درصد مشاهده شد.

**محدودیت:** مقایسه‌ها اکتشافی هستند؛ بازه‌های Bootstrap برای مقایسه‌های متعدد تعدیل نشده‌اند و زیرگروه‌های ساختاریافته لزوماً مجموعه‌های یکسانی از محصولات را شامل نمی‌شوند.

**خروجی‌ها:**

- `reports/phase2/aspect_category_gaps.csv`
- `reports/phase2/aspect_category_contrasts.csv`
- `reports/phase2/aspect_category_direction.csv`
- `reports/phase2/aspect_metadata_strata.csv`
- `reports/phase2/aspect_review_strata.csv`
- `reports/phase2/aspect_selection_strata.csv`
- `reports/phase2/aspect_cross_category_structured_audit.json`
- `figures/phase2/aspect_cross_category_heatmap.png`
- `figures/phase2/aspect_price_band_heatmap.png`

**وضعیت:** تحلیل مقایسه‌ای و ادغام اکتشافی داده‌های متنی و ساختاریافته انجام شده است. ارزیابی نهایی الزامات و آماده‌سازی تحویل فاز دوم در قدم دوازدهم انجام می‌شود.
## ۱۱. فاز سوم: مدل‌سازی پیش‌بینانه و طراحی آزمایش

### ۱۱.۱. آماده‌سازی نمونه مستقل

برای ارزیابی معتبر مدل‌های پیش‌بینی امتیاز، نمونه‌ای مستقل از نمونه اکتشافی فاز دوم ایجاد شده است.

این نمونه شامل ۶۰٬۰۰۰ نقد از ۳٬۰۰۰ محصول در سه دسته محصول است. نمونه‌گیری بدون سهمیه‌بندی امتیازها و با Random Seed برابر با ۴۲ انجام شده است.

#### اجرای نمونه‌گیری

```powershell
python src/phase3_01_sample_reviews.py
```

#### خروجی‌ها

- `data/processed/phase3_review_sample.csv`: داده‌های نمونه‌گیری‌شده
- `reports/phase3/selected_products.csv`: فهرست محصولات منتخب
- `reports/phase3/sampling_audit.json`: گزارش نمونه‌گیری
- `reports/phase3_draft.md`: مستندات علمی فاز سوم

فایل‌های خام و داده‌های پردازش‌شده حجیم در مخزن Git ثبت نمی‌شوند.

### ۱۱.۲. ممیزی کیفیت و تحلیل ترکیب نمونه

پس از نمونه‌گیری مستقل، اعتبار رکوردها، مقادیر گمشده، شناسه‌ها و نقدهای تکراری بررسی شدند. با حذف ۴۰۸ رکورد اضافی، نمونه نهایی شامل ۵۹٬۵۹۲ نقد از ۳٬۰۰۰ محصول است.

#### اجرای تحلیل‌ها

```powershell
python src/phase3_02_quality_audit.py
python src/phase3_03_class_distribution.py
```

#### خروجی‌ها

- `data/processed/phase3_reviews_clean.csv`
- `reports/phase3/quality_audit.json`
- `reports/phase3/class_distribution.csv`
- `reports/phase3/sample_composition.json`
- `figures/phase3/class_distribution.png`

نمونه نهایی دارای عدم توازن کلاس‌ها با نسبت ۱۱٫۷۵۸ است. بنابراین ارزیابی مدل‌ها علاوه بر Accuracy، بر Macro-F1 و معیارهای عملکرد هر کلاس متکی خواهد بود.

### ۱۱.۳. تقسیم داده و ممیزی نشت اطلاعات

داده‌ها با Seed برابر با ۴۲ و در سطح محصول، به نسبت ۷۰/۱۵/۱۵ تقسیم شدند. کنترل هم‌پوشانی شناسه محصولات، نسخه محصولات، نقدها و کاربران انجام شد.

پس از کنارگذاری دو نقد دارای متن بلند مشترک میان محصولات متفاوت، مجموعه نهایی مدل‌سازی شامل ۵۹٬۵۹۰ نقد از ۳٬۰۰۰ محصول است.

#### اجرای تحلیل‌ها

```powershell
python src/phase3_04_product_split.py
python src/phase3_05_leakage_audit.py
```

#### خروجی‌ها

- `reports/phase3/product_split.csv`
- `reports/phase3/split_audit.json`
- `reports/phase3/leakage_audit.json`
- `data/processed/phase3_model_reviews.csv`

تقسیم محصولات ثابت بوده و مجموعه Test فقط برای ارزیابی نهایی آزمایش اصلی استفاده خواهد شد.

### 11.4 Feature Engineering and Preprocessing

در این مرحله ویژگی‌های ساختاریافته و متنی
برای مدل‌سازی پیش‌بینانه آماده شدند.

اجرای مراحل:

```bash
python src/phase3_06_structured_features.py
python src/phase3_07_validate_preprocessing.py
```

خروجی‌های اصلی:

- `data/processed/phase3_model_features.csv`
- `reports/phase3/structured_feature_audit.json`
- `reports/phase3/preprocessing_audit.json`

در مجموع 11 ویژگی ساختاریافته و 6000 ویژگی
متنی برای تنظیمات اولیه مدل‌سازی آماده شدند.

پیش‌پردازش آماری فقط با داده آموزشی انجام شد
و اعتبارسنجی پیش‌پردازش با موفقیت به پایان رسید.

### 11.5 Initial Predictive Benchmarks

چهار مدل اولیه برای پیش‌بینی امتیاز نقدها
آموزش داده شدند:

- Dummy Classifier
- Structured-only Logistic Regression
- Text-only Logistic Regression
- Fusion Logistic Regression

اجرای اسکریپت:

```bash
python src/phase3_08_benchmark.py
```

گزارش نتایج:

- `reports/phase3/baseline_metrics.json`
- `reports/phase3/logistic_benchmarks.json`

معیار اصلی مقایسه مدل‌ها Macro-F1 است.
نتایج اولیه صرفاً مربوط به مجموعه اعتبارسنجی هستند.

### 11.6 Nonlinear Model and Initial Comparison

برای مقایسه مدل‌های خطی و غیرخطی، دو مدل
Logistic Regression و Random Forest با
نمایش یکسان LSA Fusion آموزش داده شدند.

نمایش LSA Fusion شامل 100 ویژگی متنی و
11 ویژگی ساختاریافته است.

اجرای اسکریپت:

```bash
python src/phase3_09_nonlinear_benchmark.py
```

خروجی‌های اصلی:

- `reports/phase3/nonlinear_benchmarks.json`
- `reports/phase3/initial_benchmark.csv`

جدول مقایسه اولیه شامل شش مدل از سه خانواده
مدل‌سازی است و بر اساس Macro-F1 مرتب شده است.

### 11.7 Hyperparameter Tuning

برای تنظیم ابرپارامترها از اعتبارسنجی متقاطع
سه‌بخشی محصول‌محور استفاده شد.

- Cross-validation: StratifiedGroupKFold
- Group: parent_asin
- Scoring: Macro-F1
- Number of configurations: 28
- Total model fits: 84

اجرای اسکریپت:

```bash
python src/phase3_10_hyperparameter_tuning.py
```

گزارش‌های خروجی:

- `reports/phase3/cv_fold_audit.json`
- `reports/phase3/cv_tuning_results.csv`
- `reports/phase3/best_cv_parameters.csv`

تمام مراحل جست‌وجوی ابرپارامترها صرفاً روی
مجموعه آموزشی انجام شدند.

### 11.8 Final Model Selection and Evaluation

مدل‌ها با بهترین ابرپارامترهای انتخاب‌شده
روی مجموعه اعتبارسنجی مستقل ارزیابی شدند.

مدل منتخب:
Text-only Logistic Regression

- C: 0.1
- class_weight: balanced

برای ارزیابی نهایی، مجموعه‌های Train و
Validation ترکیب شده و مدل‌ها روی Test
مستقل ارزیابی شدند.

اجرای مراحل:

```bash
python src/phase3_11_tuned_validation.py
python src/phase3_12_final_evaluation.py
```

خروجی‌های اصلی:

- `reports/phase3/tuned_validation_metrics.json`
- `reports/phase3/tuned_validation_benchmark.csv`
- `reports/phase3/final_test_metrics.json`
- `reports/phase3/final_test_benchmark.csv`
- `data/processed/phase3_test_predictions.csv`

Macro-F1 نهایی مدل منتخب برابر 0.5324 است.
انتخاب مدل بر اساس Validation انجام شد و
پس از مشاهده نتایج Test تغییر نکرد.

### 11.9 Category and Modality Analysis

برای بررسی عملکرد مدل‌ها در دسته‌های مختلف،
ارزیابی دسته‌محور و مقایسه کنترل‌شده ارزش
افزوده منابع اطلاعاتی انجام شدند.

همچنین تعمیم‌پذیری مدل‌ها به دسته‌های دیده‌نشده
با روش Leave-One-Category-Out بررسی شد.

اجرای مراحل:

```bash
python src/phase3_13_category_modality_analysis.py
python src/phase3_14_cross_category_evaluation.py
```

خروجی‌های اصلی:

- `reports/phase3/category_benchmark.csv`
- `reports/phase3/modality_contribution.csv`
- `reports/phase3/cross_category_benchmark.csv`
- `reports/phase3/cross_category_comparison.csv`
- `figures/phase3/category_modality_comparison.png`

در مقایسه کنترل‌شده، اطلاعات متنی در هر سه
دسته محصول موجب افزایش Macro-F1 شدند.

نتایج LOCO نیز قابلیت انتقال اطلاعات متنی
میان دسته‌ها را نشان دادند.

### 11.10 Bootstrap Uncertainty Analysis

برای بررسی عدم قطعیت معیارهای ارزیابی،
از Stratified Paired Product-level Bootstrap
با 2000 تکرار و فاصله اطمینان 95 درصدی
استفاده شد.

اجرای اسکریپت:

```bash
python src/phase3_15_bootstrap_uncertainty.py
```

خروجی‌های اصلی:

- `reports/phase3/bootstrap_model_intervals.csv`
- `reports/phase3/bootstrap_paired_differences.csv`
- `figures/phase3/bootstrap_confidence_intervals.png`

فاصله اطمینان Macro-F1 مدل منتخب:

0.5324 [0.5174, 0.5464]

مقایسه‌های زوجی از ارزش افزوده اطلاعات متنی
در هر سه دسته محصول حمایت کردند.

شواهد کافی برای برتری قطعی Fusion نسبت به
Text-only در کل مجموعه آزمون مشاهده نشد.

### 11.11 Systematic Error Analysis

برای بررسی رفتار مدل‌ها، تحلیل عملکرد
هر کلاس، ماتریس درهم‌ریختگی، جهت و شدت
خطاها و تحلیل زیرگروه‌ها انجام شدند.

اجرای مراحل:

```bash
python src/phase3_16_error_analysis.py
python src/phase3_17_subgroup_errors.py
```

خروجی‌های اصلی:

- `reports/phase3/per_class_metrics.csv`
- `reports/phase3/error_summary.csv`
- `reports/phase3/confusion_matrices.csv`
- `reports/phase3/subgroup_error_metrics.csv`
- `figures/phase3/confusion_matrix_comparison.png`
- `figures/phase3/subgroup_error_comparison.png`

نتایج نشان دادند نقدهای طولانی‌تر در نمونه
آزمون با خطاهای شدیدتر و MAE بالاتر همراه
بوده‌اند.

### 11.12 Qualitative and Within-product Analysis

برای تکمیل تحلیل سیستماتیک خطاها،
نمونه‌های واقعی نقدها، بازنمایی اختلاف
امتیاز درون محصول و تکرار یافته‌های
Aspect-based فاز دوم بررسی شدند.

اجرای مراحل:

```bash
python src/phase3_18_qualitative_errors.py
python src/phase3_19_summarize_qualitative.py
python src/phase3_20_within_product_disagreement.py
python src/phase3_21_aspect_validation.py
```

اسکریپت نمونه‌گیری کیفی فقط در صورت نبود
فایل نمونه اجرا می‌شود تا برچسب‌های موجود
بازنویسی نشوند.

خروجی‌های اصلی:

- `reports/phase3/qualitative_annotations.csv`
- `reports/phase3/qualitative_annotation_summary.csv`
- `reports/phase3/within_product_summary.csv`
- `reports/phase3/aspect_replication.csv`
- `reports/phase3/aspect_error_summary.csv`
- `figures/phase3/within_product_disagreement.png`
- `figures/phase3/aspect_replication.png`

جهت ارتباط 7 مورد از 9 Aspect فاز دوم
در مجموعه مستقل فاز سوم تکرار شد.

### 11.13. Supplementary Sensitivity Analysis

در این مرحله، حساسیت نتایج مدل‌ها نسبت به دو محدودیت
احتمالی بررسی شده است:

- وجود عبارت‌های مستقیم بیان‌کننده امتیاز در متن نظرات.
- هم‌پوشانی محدود کاربران بین مجموعه توسعه و آزمون.

اجرای تحلیل:

```bash
python src/phase3_22_sensitivity_analysis.py
```

خروجی:

- `reports/phase3/sensitivity_analysis.csv`

نتایج اصلی:

- 12.34 درصد نظرات آزمون دارای اشاره مستقیم به امتیاز هستند.
- حذف این عبارت‌ها، Macro-F1 مدل متنی را از 0.5324
  به 0.4929 کاهش داد.
- Macro-F1 مدل متنی روی کاربران مشاهده‌نشده برابر 0.5317 بود.
- نتایج اصلی Benchmark و مدل منتخب بدون تغییر باقی ماندند.

### 11.14. Reproducibility and Environment

برای بررسی سازگاری داده‌ها، پیش‌بینی‌ها و معیارهای
Benchmark نهایی:

```bash
python src/phase3_23_reproducibility_check.py
```

خروجی:

- `reports/phase3/reproducibility_audit.json`

تمام کنترل‌های سازگاری و معیارهای هشت مدل تأیید شدند.
اجرای مجدد تحلیل حساسیت نیز خروجی یکسانی تولید کرد.

محیط اجرای آزمایش‌ها:

- Python 3.12.2
- Windows
- Random seed: 42

نصب نسخه‌های اصلی مورد استفاده در فاز سوم:

```bash
python -m pip install -r requirements-phase3.txt
```

بررسی سازگاری وابستگی‌ها:

```bash
python -m pip check
```

## گزارش نهایی فاز سوم

- [گزارش نهایی فاز سوم (PDF)](reports/phase3.pdf)
- [مقایسه نهایی مدل‌ها](reports/phase3/final_test_benchmark.csv)
- [ممیزی بازتولیدپذیری](reports/phase3/reproducibility_audit.json)