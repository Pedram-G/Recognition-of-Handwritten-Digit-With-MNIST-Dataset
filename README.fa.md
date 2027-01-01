<div dir="rtl" lang="fa">

# تشخیص ارقام دست‌نویس <bdi>MNIST</bdi>: مقایسه معماری‌های <bdi>CNN</bdi>

[English](README.md)

مقایسه کنترل‌شده شش معماری شبکه عصبی پیچشی برای تشخیص ارقام دست‌نویس روی
داده <bdi>MNIST</bdi>. همه مدل‌ها با یک پروتکل یکسان آموزش دیدند:
نرمال‌سازی پیکسل‌ها، بذر ثابت، ۱۵ دوره و ارزیابی نهایی روی مجموعه تست.

## نتایج

بهترین معماری (روش دوم: <bdi>pooling</bdi> بعد از هر بلوک و
<bdi>dropout</bdi>) به دقت تست **۹۹٫۲۰٪** رسید، با حدود یک‌پنجم
پارامترهای مدل‌های تک-<bdi>pool</bdi>. آموزش چندبذری، صادرات
<bdi>ONNX</bdi>، تحلیل خطا با <bdi>Grad-CAM</bdi> و دموی تعاملی در
نسخه ۱٫۱٫۰ اضافه شدند؛ عددهای دقیق در <bdi>README</bdi> انگلیسی و
پوشه <bdi>results/</bdi> هستند.

## اجرا

</div>

<div dir="ltr">

```bash
pip install -e .
mnist-train --epochs 15 --batch-size 100 --seed 42
mnist-predict path/to/digit.png --invert
pip install -e ".[demo]" && python app.py
```

</div>

<div dir="rtl" lang="fa">

## محدودیت

<bdi>MNIST</bdi> یک بنچمارک اشباع‌شده است؛ این پروژه مطالعه حذف مؤلفه
(<bdi>ablation</bdi>) است، نه ادعای رکورد جدید.

مجوز: <bdi>MIT</bdi>

</div>
