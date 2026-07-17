# زمان‌بند منابع مبتنی بر یادگیری تقویتی

این پروژه یک شبیه‌ساز و چارچوب آموزشی برای زمان‌بندی منابع در محیط‌های شبیه cloud / cluster است که با یادگیری تقویتی کار می‌کند.

در این پروژه یک محیط سفارشی ساخته شده، کارها به‌صورت مصنوعی تولید می‌شوند، یک عامل RL آموزش می‌بیند، و در نهایت عملکرد آن با روش‌های کلاسیک زمان‌بندی مقایسه می‌شود.

## این پروژه چیست

این مخزن یک نمونهٔ پژوهشی و آموزشی از مدیریت منابع در محیط‌های ابری است.

هدف اصلی این است که ببینیم آیا یک زمان‌بند یادگیرنده می‌تواند در شرایط پویا از روش‌های ثابت و heuristic بهتر عمل کند یا نه.

این سؤال با ابزارهای زیر بررسی می‌شود:

- محیط سفارشی `Gymnasium`
- آموزش با `PPO` و `RecurrentPPO`
- پشتیبانی از `Action Masking`
- مقایسه با الگوریتم‌های کلاسیک مثل `First Fit`، `Best Fit`، `Round Robin` و `DRF`
- تولید گزارش‌ها، نمودارها و فایل‌های خروجی قابل تحلیل

## پروژه از کجا شروع می‌شود

نقطهٔ شروع اصلی:

- [`main.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/main.py)

این فایل کارهای اصلی را انجام می‌دهد:

1. ساخت محیط‌های آموزش و ارزیابی
2. ساخت مدل یادگیری
3. تولید دادهٔ اولیه برای warm-start
4. آموزش عامل
5. ذخیرهٔ مدل و فایل‌های کمکی در `generated/`
6. ارزیابی سیاست یادگرفته‌شده
7. تولید نمودارها و فایل‌های benchmark

منطق اصلی پروژه در `src/` قرار دارد:

- [`src/environment.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/environment.py)
- [`src/modeling.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/modeling.py)
- [`src/evaluation.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/evaluation.py)
- [`src/callbacks.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/callbacks.py)
- [`src/heuristics.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/heuristics.py)
- [`src/paths.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/paths.py)

## روش استفاده‌شده

این پروژه از یادگیری تقویتی برای زمان‌بندی منابع استفاده می‌کند.

### محیط شبیه‌سازی

محیط شامل این اجزا است:

- نودهای ناهمگن با ظرفیت CPU و Memory متفاوت
- صف کارها
- کارهای در حال اجرا و آزاد شدن منابع
- الگوهای مختلف workload مانند:
  - `cpu_heavy`
  - `memory_heavy`
  - `burst`
  - `periodic`
  - `mixed`

### عامل یادگیرنده

عامل با یکی از این دو روش آموزش داده می‌شود:

- `RecurrentPPO`
- `MaskablePPO` در صورت فعال بودن action masking

چرا این انتخاب مهم است؟

- زمان‌بندی، مسئله‌ای وابسته به زمان است
- سیاست بازگشتی می‌تواند حالت‌های قبلی کلاستر را بهتر به خاطر بسپارد
- mask کردن اکشن‌های نامعتبر از تصمیم‌های اشتباه جلوگیری می‌کند

### طراحی پاداش

پاداش طوری طراحی شده که موارد زیر را تقویت کند:

- استفادهٔ بهتر از منابع
- کاهش تصمیم‌های نامعتبر
- کاهش fragmentation
- کاهش فشار صف
- زمان‌بندی موفق کارها

و موارد زیر را جریمه کند:

- reject
- overload
- عمل نامعتبر
- رفتارهای بدون اقدام در زمان‌هایی که اقدام معتبر وجود دارد

### الگوریتم‌های مقایسه‌ای

برای اینکه نتیجه فقط به نمرهٔ آموزش محدود نشود، پروژه با این baselineها هم مقایسه می‌شود:

- First Fit
- Round Robin
- Best Fit
- Least Loaded
- Shortest Job First
- Backfilling
- DRF

## هدف پروژه

هدف فقط گرفتن reward بالا در یک شبیه‌سازی نیست.

هدف واقعی این است که یک زمان‌بند بسازیم که:

- با workloadهای مختلف سازگار شود
- از منابع محدود بهتر استفاده کند
- صف را کمتر شلوغ کند
- تصمیم‌های نامعتبر نگیرد
- قابل تحلیل و قابل بهبود باشد

به بیان ساده، این پروژه یک prototype برای زمان‌بندی هوشمند در سیستم‌های cloud-like است.

## ساختار پروژه

```text
.
├── main.py
├── src/
│   ├── callbacks.py
│   ├── core.py
│   ├── environment.py
│   ├── evaluation.py
│   ├── heuristics.py
│   ├── modeling.py
│   └── paths.py
└── generated/
    ├── benchmark_results.csv
    ├── best_model/
    ├── checkpoints/
    ├── eval_logs/
    ├── expert_dataset.pt
    ├── next_gen_scheduler.zip
    ├── ppo_diagnostics.csv
    ├── ppo_profile_timing.csv
    ├── ppo_training_curves.png
    ├── sb3_logs/
    ├── scheduler_results.png
    └── vecnormalize_stats.pkl
```

## پوشهٔ generated

همهٔ خروجی‌های زمان اجرا در `generated/` ذخیره می‌شوند.

این خروجی‌ها شامل موارد زیر است:

- مدل آموزش‌دیده
- آمار نرمال‌سازی محیط
- checkpointها
- لاگ‌های ارزیابی
- فایل‌های CSV تحلیلی
- نمودارهای نهایی
- دیتاست warm-start

این کار باعث می‌شود ریشهٔ پروژه تمیز بماند و مدیریت فایل‌ها ساده‌تر شود.

## راه‌اندازی از صفر تا اجرا

### 1. ساخت محیط مجازی

```bash
python3 -m venv .venv
source .venv/bin/activate
```

در ویندوز:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. به‌روزرسانی pip

```bash
python -m pip install --upgrade pip
```

### 3. نصب وابستگی‌های اصلی

پکیج‌های اصلی موردنیاز پروژه:

- `numpy`
- `gymnasium`
- `torch`
- `stable-baselines3`
- `sb3-contrib`
- `matplotlib`
- `pandas`

نصب پیشنهادی:

```bash
pip install numpy gymnasium torch stable-baselines3 sb3-contrib matplotlib pandas
```

اگر PyTorch روی سیستم شما build خاصی بخواهد، بهتر است اول PyTorch را با روش رسمی نصب کنید و بعد بقیهٔ بسته‌ها را اضافه کنید.

### 4. نصب از روی requirements.txt

فایل `requirements.txt` در این مخزن وجود دارد، اما خیلی گسترده و محیط‌محور است و فقط برای همین پروژه نوشته نشده.

اگر بخواهید دقیقاً همان محیط فعلی را بازسازی کنید، می‌توانید از این فایل هم استفاده کنید:

```bash
pip install -r requirements.txt
```

اما برای یک نصب تمیز و تازه، روش حداقلی بالا مناسب‌تر است.

## اجرای پروژه

از ریشهٔ مخزن:

```bash
python main.py
```

گزینه‌های رایج:

```bash
python main.py --total-timesteps 80000 --num-envs 4 --eval-episodes 5
```

حالت debug و profiling:

```bash
python main.py --debug
```

## در زمان اجرا چه اتفاقی می‌افتد

جریان اجرای برنامه این است:

1. بررسی سازگاری محیط با `check_env`
2. ساخت محیط‌های برداری برای آموزش و ارزیابی
3. تولید دادهٔ imitation از heuristicها
4. warm-start کردن مدل با آن داده‌ها
5. آموزش عامل RL
6. ذخیرهٔ مدل و آمار normalization
7. ارزیابی روی چند workload مختلف
8. ذخیرهٔ نمودارها و CSVها در `generated/`

## خروجی‌های اصلی

بعد از اجرای موفق، معمولاً این فایل‌ها و پوشه‌ها را خواهید داشت:

- `generated/next_gen_scheduler.zip`
- `generated/vecnormalize_stats.pkl`
- `generated/expert_dataset.pt`
- `generated/benchmark_results.csv`
- `generated/ppo_diagnostics.csv`
- `generated/ppo_profile_timing.csv`
- `generated/ppo_training_curves.png`
- `generated/scheduler_results.png`
- `generated/checkpoints/`
- `generated/best_model/`
- `generated/eval_logs/`
- `generated/sb3_logs/`

## تحول و کاربردهای صنعتی

این نوع پروژه در حوزه‌هایی که تصمیم‌گیری زمان‌بندی مهم است، کاربرد دارد:

- مدیریت زیرساخت cloud
- ارکستریشن کلاستر
- سیستم‌های batch job
- تخصیص workload در HPC
- تخصیص منابع در edge computing
- تحقیق در ظرفیت‌سنجی و بهره‌وری منابع

### چرا مهم است

زمان‌بندهای سنتی معمولاً rule-based هستند و وقتی الگوی workload تغییر می‌کند، نیاز به تنظیم دستی دارند.

یک زمان‌بند یادگیرنده می‌تواند در تئوری:

- به الگوهای جدید سازگار شود
- ساختار پنهان workload را یاد بگیرد
- نیاز به tuning دستی را کم کند
- بین utilization، fairness و queue delay تعادل ایجاد کند

این موضوع می‌تواند هم در سیستم‌های واقعی مفید باشد و هم به‌عنوان یک testbed پژوهشی برای ایده‌های جدید زمان‌بندی استفاده شود.

## چشم‌انداز و قدم‌های بعدی

این پروژه می‌تواند در ادامه به موارد زیر گسترش پیدا کند:

### 1. استفاده از traceهای واقعی

به‌جای workloadهای مصنوعی، از traceهای واقعی کلاستر استفاده شود.

### 2. بهینه‌سازی چندهدفه

اهداف دیگری هم اضافه شوند، مثل:

- fairness
- هزینه
- مصرف انرژی
- رعایت deadline

### 3. پیش‌بینی آینده

عامل بتواند arrival کارها و duration آنها را هم پیش‌بینی کند.

### 4. زمان‌بندی سلسله‌مراتبی

مسئله به دو لایه تقسیم شود:

- تصمیم سطح بالا
- تصمیم سطح پایین برای placement

### 5. چندعاملی شدن

چند scheduler یا چند tenant هم‌زمان مدل شوند.

### 6. پاداش پایدارتر

تابع پاداش می‌تواند با ترکیب این موارد بهتر شود:

- return بلندمدت
- penalty برای constraintها
- fairness
- delay صف

### 7. توضیح‌پذیری

سیستم می‌تواند توضیح بدهد چرا یک job روی یک node خاص قرار گرفته است.

### 8. رابط API

زمان‌بند می‌تواند پشت یک API قرار بگیرد تا مثل یک سرویس واقعی تست شود.

### 9. داشبورد بصری

یک داشبورد برای مشاهدهٔ موارد زیر اضافه شود:

- وضعیت کلاستر
- صف کارها
- نمودارهای reward
- میزان استفاده از هر node

### 10. تست مقاومت

مدل در برابر موارد زیر آزمایش شود:

- نویز در اندازه‌گیری
- تأخیر در به‌روزرسانی
- burst ناگهانی
- خرابی node

## ایده‌های خلاقانه برای توسعه

چند ایدهٔ خلاقانه که می‌تواند پروژه را قوی‌تر کند:

- اضافه کردن curriculum learning واقعی و پویا
- ساخت policy برای چند نوع SLA
- استفاده از graph neural network برای نمایش کلاستر
- اضافه کردن energy-aware scheduling
- استفاده از imitation learning از traceهای واقعی
- ساخت سیستم explainability برای هر تصمیم
- ترکیب RL با constraint solving

## نکات مهم

- این پروژه یک شبیه‌ساز است، نه یک orchestrator واقعی production.
- آموزش در این مخزن روی CPU طراحی شده است.
- منطق اصلی در `src/` نگهداری شده و خروجی‌ها در `generated/` ذخیره می‌شوند.

