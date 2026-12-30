import os
import re
import pandas as pd

# قائمة كلمات التوقف العربية الشائعة وبعض عبارات التحية التي لا تساعد في تحديد القسم
ARABIC_STOPWORDS = {
    "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "الذي", "التي", "الذين", "ما", "ماذا", "هل", "قد", "كان", "كانت",
    "يكون", "تكون", "أن", "إن", "لا", "لم", "لن", "و", "أو", "ثم",
    "لكن", "بل", "هو", "هي", "هم", "نحن", "أنا", "أنت", "كل", "بعض",
    "عند", "منذ", "حتى", "بين", "حول", "قبل", "بعد", "جدا", "جداً",
    # عبارات عامية وبادئات شكاوى
    "يعطيكم", "العافيه", "العافية", "لو", "سمحتوا", "مرحبا", "يا", "جماعه",
    "جماعة", "وشكرا", "شكرا", "أرجو", "ارجو", "المتابعه", "المتابعة",
    "المواطن", "يبلغ", "هاتفيا", "هاتفياً", "حي"
}

def remove_diacritics(text: str) -> str:
    """إزالة التشكيل والمد (التطويل) من النص العربي."""
    arabic_diacritics = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")
    return re.sub(arabic_diacritics, "", text)

def normalize_arabic(text: str) -> str:
    """توحيد أشكال الحروف العربية لتقليل التشتت في TF-IDF."""
    # توحيد الألف (أ، إ، آ -> ا)
    text = re.sub(r"[إأآا]", "ا", text)
    # توحيد الياء والألف المقصورة (ى -> ي)
    text = re.sub(r"ى", "ي", text)
    # توحيد التاء المربوطة والهاء في نهاية الكلمات (ة -> ه)
    text = re.sub(r"ة", "ه", text)
    # توحيد الهمزات على الواو والياء
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)
    return text

def clean_text(text: str) -> str:
    """الدالة الرئيسية لتنظيف وتوحيد نص الشكوى العربية."""
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. إزالة التشكيل والتطويل
    text = remove_diacritics(text)

    # 2. إزالة الأرقام وعلامات الترقيم والرموز غير العربية
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)

    # 3. توحيد الحروف العربية
    text = normalize_arabic(text)

    # 4. إزالة المسافات الزائدة وتقسيم الكلمات
    words = text.split()

    # 5. إزالة كلمات التوقف والكلمات القصيرة جداً (حرف واحد)
    cleaned_words = [
        word for word in words
        if word not in ARABIC_STOPWORDS and len(word) > 1
    ]

    return " ".join(cleaned_words)

def preprocess_dataset(
    input_path: str = "data/raw/municipal_complaints.csv",
    output_path: str = "data/processed/municipal_complaints_clean.csv"
) -> pd.DataFrame:
    """قراءة البيانات الخام، معالجة القيم المفقودة، تنظيف النصوص، وحفظ النتيجة."""
    df = pd.read_csv(input_path, encoding="utf-8-sig")

    # معالجة القيم المفقودة في عمود district (إن وجدت)
    missing_districts = df["district"].isna().sum()
    df["district"] = df["district"].fillna("غير محدد")

    # إزالة الصفوف التي لا تحتوي على نص شكوى أو تصنيف (احتياطياً)
    df = df.dropna(subset=["complaint_text", "department", "urgency"]).copy()

    # إنشاء عمود جديد للنص المنظّف مع الإبقاء على النص الأصلي للعرض في Streamlit
    df["clean_text"] = df["complaint_text"].apply(clean_text)

    # التأكد من عدم وجود نصوص فارغة بعد التنظيف
    df = df[df["clean_text"].str.len() > 0].copy()

    # حفظ البيانات المنظّفة
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Successfully preprocessed {len(df)} records.")
    print(f"Missing 'district' values filled: {missing_districts}")
    print(f"Saved clean dataset to: {output_path}")
    return df

if __name__ == "__main__":
    preprocess_dataset()