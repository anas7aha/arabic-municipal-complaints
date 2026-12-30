import os
import random
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)
NUM_RECORDS = 3000

DISTRICTS = ["الرمال", "الشجاعية", "تل الهوى", "الزيتون", "الشيخ رضوان", "النصر"]
LANDMARKS = ["أمام المدرسة", "بجانب المسجد", "قرب السوق العام", "عند الدوار الرئيسي", "مقابل العيادة", "خلف العمارة", "في الشارع الفرعي"]
CHANNELS = ["WhatsApp", "Phone", "Website", "Walk-in"]

OPENINGS = {
    "WhatsApp": ["يعطيكم العافية", "لو سمحتوا", "مرحبا", "يا جماعة", "أرجو المساعدة", "ممكن متابعة", ""],
    "Phone": ["بلاغ هاتفي:", "مواطن يبلغ:", "اتصال وارد:", ""],
    "Website": ["نتقدم بهذه الشكوى بخصوص", "نرجو منكم النظر في", "شكوى رسمية حول", ""],
    "Walk-in": ["مراجعة شخصية:", "أبلغ المواطن حضورياً عن", ""]
}

CLOSINGS = [
    "ونأمل الحل بأسرع وقت",
    "الوضع أصبح صعباً جداً",
    "شكراً لتعاونكم",
    "ننتظر الرد والمتابعة",
    "الرجاء إرسال فريق مختص",
    "مع الشكر والتقدير",
    ""
]

# مكونات تركيبية متنوعة لكل قسم
DEPARTMENTS = {
    "المياه": {
        "urgent": [
            "انفجار خط مياه رئيسي", "كسر في الماسورة الرئيسية", "انقطاع كامل للمياه منذ أيام",
            "تسرب مياه ضخم يغرق الشارع", "اختلاط مياه الشرب بمياه الصرف", "غمر المنطقة بمياه متدفقة"
        ],
        "normal": [
            "ضعف عام في ضخ المياه", "تذبذب في ضغط المياه", "مشكلة في قراءة عداد المياه",
            "تأخر موعد وصول خط المياه", "استفسار عن تقسيط فاتورة المياه", "تسريب خفيف من محبس المياه"
        ],
        "details": [
            "والطوابق العليا لا تصلها المياه", "وهناك هدر كبير منذ الصباح", "مما يؤثر على عدة بنايات",
            "ولم يتغير الوضع منذ الأمس", "وتم التبليغ سابقاً دون استجابة", "خاصة في ساعات المساء"
        ]
    },
    "الكهرباء": {
        "urgent": [
            "انفجار محول كهرباء بالحي", "سقوط عمود كهرباء وأسلاك مكشوفة", "تماس كهربائي مستمر وشرار",
            "كابل ضغط عالي مقطوع", "انقطاع الكهرباء عن مرضى بأجهزة تنفس", "خطر صعق كهربائي من لوحة التوزيع"
        ],
        "normal": [
            "عطل في إنارة الشارع العام", "تذبذب في الجهد الكهربائي", "تأخر تركيب عداد الكهرباء",
            "طلب نقل عمود إنارة", "استفسار عن جدول وصل التيار", "ضعف عام في الإنارة الليلية"
        ],
        "details": [
            "والمنطقة مظلمة تماماً ليلاً", "ما أدى لتلف بعض الأجهزة", "ويشكل خطراً على المارة والأطفال",
            "بسبب الأحمال الزائدة مؤخراً", "ونحتاج فحصاً فنياً للمنطقة", "منذ أكثر من يومين"
        ]
    },
    "الصرف الصحي": {
        "urgent": [
            "طفح مجاري كامل يغرق الشارع", "انسداد المنهول الرئيسي ودخول المياه للبيوت", "انهيار غطاء منهول مفتوح",
            "فيضان محطة الضخ بالمنطقة", "تسرب صرف صحي قرب خزانات المياه", "تجمع برك مياه عادمة"
        ],
        "normal": [
            "انبعاث روائح كريهة من شبكة الصرف", "تجمع مياه راكدة بعد الأمطار", "طلب تنظيف غطاء المنهول",
            "انسداد جزئي في مصرف المياه", "استفسار عن موعد حملة تسليك الشبكة", "هبوط بسيط حول المنهول"
        ],
        "details": [
            "ويمنع حركة السكان والسيارات", "مع روائح خانقة تنتشر بالمكان", "قبل بدء موسم الشتاء",
            "وتسبب أذى كبيراً للمحلات المجاورة", "ومطلوب سيارة شفط وتسليك", "بشكل متكرر هذا الأسبوع"
        ]
    },
    "النفايات": {
        "urgent": [
            "حريق مشتعل في حاوية النفايات", "تراكم نفايات طبية ومخلفات خطرة", "تكدس القمامة وإغلاق الشارع بالكامل",
            "انتشار قوارض وحشرات خطيرة", "سقوط حاوية كبيرة وسط الطريق", "مخلفات متعفنة قرب مدرسة"
        ],
        "normal": [
            "سيارة جمع النفايات لم تمر", "طلب حاوية نفايات إضافية", "نقل مخلفات تقليم الأشجار",
            "غطاء حاوية القمامة مكسور", "اقتراح تعديل موعد جمع النفايات", "تجمع بعض الأكياس على الرصيف"
        ],
        "details": [
            "بسبب كثافة السكان في المربع", "منذ عدة أيام متتالية", "ما يسبب روائح غير مقبولة",
            "وتعيق حركة المشاة والسيارات", "ومطلوب تكثيف جولات النظافة", "خصوصاً في الصباح"
        ]
    },
    "الطرق": {
        "urgent": [
            "هبوط أرضي خطير وسط الشارع", "انهيار جزئي في جدار استنادي", "حفرة عميقة تسببت بحادث سير",
            "إغلاق كامل للطريق بسبب ركام", "تآكل خطير في إسفلت الجسر", "سقوط أحجار على الطريق العام"
        ],
        "normal": [
            "مطبات صناعية غير قانونية", "تلف في الأرصفة وبلاط المشاة", "بهتان خطوط المشاة وعلامات المرور",
            "طلب رصف وتعبيد شارع ترابي", "تجمع أتربة وحصى على جانب الطريق", "تشققات بسيطة في الإسفلت"
        ],
        "details": [
            "ما يعيق حركة السير يومياً", "ويتطلب تدخلاً هندسياً سريعاً", "ويضر بسيارات المواطنين",
            "خاصة لكبار السن والطلاب", "بعد الأمطار الأخيرة", "عند التقاطع الرئيسي"
        ]
    },
    "التراخيص والرقابة": {
        "urgent": [
            "بناء مخالف وآيل للسقوط", "مصنع يطلق غازات سامة", "تعدي كامل يغلق مدخل الطوارئ",
            "بيع مواد غذائية فاسدة", "مولد ضخم يشكل خطر حريق", "انهيار واجهة محل مخالف"
        ],
        "normal": [
            "استفسار عن تجديد رخصة محل", "طلب معاينة للحصول على شهادة صحية", "ضوضاء مستمرة من ورشة حدادة",
            "تأخر في إصدار رخصة البناء", "شكوى حول إعلان تجاري مخالف", "إشغال رصيف ببضائع تجارية"
        ],
        "details": [
            "رغم استكمال الرسوم المطلوبة", "وتسبب إزعاجاً مستمراً للسكان", "ونطالب بلجنة تفتيش عاجلة",
            "وفق الأنظمة والقوانين البلدية", "منذ مطلع الشهر الحالي", "بدون تصريح رسمي"
        ]
    }
}

# عبارات متداخلة عامة قد تظهر في أي قسم لتقليل سهولة الفصل التام
AMBIGUOUS_PHRASES = [
    "المشكلة تؤثر على الخدمات الأساسية",
    "الرجاء التنسيق بين الأقسام المعنية",
    "هناك خطر عام على السلامة",
    "الوضع متكرر بسبب البنية التحتية",
    "نحتاج معاينة ميدانية لتحديد السبب"
]

DEPT_EN = {
    "المياه": "Water",
    "الكهرباء": "Electricity",
    "الصرف الصحي": "Sewage",
    "النفايات": "Waste Management",
    "الطرق": "Roads",
    "التراخيص والرقابة": "Licensing & Oversight"
}

URGENCY_EN = {"عاجل": "Urgent", "عادي": "Normal"}

def build_complaint_text(dept, urgency_key, channel, district):
    opening = random.choice(OPENINGS[channel])
    core = random.choice(DEPARTMENTS[dept][urgency_key])
    detail = random.choice(DEPARTMENTS[dept]["details"])
    landmark = random.choice(LANDMARKS) if random.random() < 0.7 else ""
    closing = random.choice(CLOSINGS) if random.random() < 0.6 else ""

    # أحياناً نضيف عبارة متداخلة غامضة
    extra = random.choice(AMBIGUOUS_PHRASES) if random.random() < 0.25 else ""

    parts = [opening, core, landmark, f"في حي {district}" if random.random() < 0.7 else "", detail, extra, closing]
    text = " ".join([p for p in parts if p]).strip()

    # إضافة ضوضاء لغوية واقعية خصوصاً في WhatsApp
    if channel == "WhatsApp" and random.random() < 0.45:
        text = text.replace("ة", "ه").replace("أ", "ا").replace("إ", "ا").replace("ى", "ي")

    return text

def generate_dataset(n_records=NUM_RECORDS):
    rows = []
    start_date = datetime(2026, 1, 1)
    dept_list = list(DEPARTMENTS.keys())

    for i in range(1, n_records + 1):
        true_dept = random.choice(dept_list)
        true_urgency = "عاجل" if random.random() < 0.35 else "عادي"
        urgency_key = "urgent" if true_urgency == "عاجل" else "normal"

        district = random.choice(DISTRICTS)
        channel = random.choices(CHANNELS, weights=[0.45, 0.25, 0.20, 0.10])[0]

        complaint_text = build_complaint_text(true_dept, urgency_key, channel, district)

        # ضوضاء تسميات واقعية (Label Noise ~7%) تحاكي أخطاء التصنيف البشري السابقة
        label_dept = true_dept
        label_urgency = true_urgency
        if random.random() < 0.07:
            label_dept = random.choice([d for d in dept_list if d != true_dept])
        if random.random() < 0.07:
            label_urgency = "عادي" if true_urgency == "عاجل" else "عاجل"

        random_days = random.randint(0, 360)
        random_hours = random.randint(0, 23)
        created_at = start_date + timedelta(days=random_days, hours=random_hours)

        final_district = district if random.random() > 0.02 else None

        rows.append({
            "complaint_id": f"CMP-{i:05d}",
            "created_at": created_at.strftime("%Y-%m-%d %H:%M"),
            "channel": channel,
            "district": final_district,
            "complaint_text": complaint_text,
            "department": label_dept,
            "urgency": label_urgency
        })

    return pd.DataFrame(rows)

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    df = generate_dataset(NUM_RECORDS)
    output_path = "data/raw/municipal_complaints.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Successfully generated {len(df)} diverse records -> {output_path}")
    print(f"Unique complaint texts: {df['complaint_text'].nunique()} ({df['complaint_text'].nunique()/len(df)*100:.1f}%)")
    print("\nDepartment Distribution:")
    print(df["department"].map(DEPT_EN).value_counts())
    print("\nUrgency Distribution:")
    print(df["urgency"].map(URGENCY_EN).value_counts())