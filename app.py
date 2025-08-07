import streamlit as st
import cv2
import numpy as np
from gtts import gTTS
from ultralytics import YOLO
import tempfile
import time
import google.generativeai as genai

# إعداد واجهة Streamlit
st.set_page_config(page_title="Signly – ساينلي", page_icon="🖐️", layout="wide")

# --- واجهة ترحيبية ---
# إنشاء الأعمدة
col_logo1, col_title, col_logo2 = st.columns([1, 4, 1])

with col_logo1:
    st.image("Nti.jpg", width=80)  # حط مسار صورة اللوجو

with col_title:
    st.markdown(
        """
        <h1 style='text-align: center;'>Signly – ساينلي</h1>
        <h3 style='text-align: center; color: gray;'>من إشارتك… إلى صوتك</h3>
        <p style='text-align: center; color: gray;'>تطبيق ذكي يحوّل لغة الإشارة إلى كلمات مسموعة</p>
        """,
        unsafe_allow_html=True
    )
with col_logo2:
    st.image("Signly .png", width=80)  # مسار صورة التطبيق
st.markdown("---")

# إعداد مفتاح Gemini API
genai.configure(api_key="your API")  # ← استبدليه بمفتاحك الخاص

# تحميل نموذج YOLO المدرب على إشارات الحروف
model = YOLO("best(2).pt")  # ← غيّري حسب اسم النموذج عندك
class_names = model.names

# خريطة تحويل أسماء الكلاسات إلى حروف عربية
class_to_arabic = {
    "Alef": "ا", "Beh": "ب", "Teh": "ت", "Theh": "ث", "Jeem": "ج",
    "Hah": "ح", "hah": "ح", "Khah": "خ", "Dal": "د", "Thal": "ذ",
    "Reh": "ر", "Zain": "ز", "Seen": "س", "Sheen": "ش", "Sad": "ص",
    "Dad": "ض", "Tah": "ط", "Zah": "ظ", "Ain": "ع", "Ghain": "غ",
    "Feh": "ف", "Qaf": "ق", "Kaf": "ك", "Lam": "ل", "Meem": "م",
    "Noon": "ن", "Heh": "ه", "Hrh": "ه", "Waw": "و", "Yeh": "ي",
    "Laa": "لا", "Al": "ال", "Teh_Marbuta": "ة", "SeenSheen": "سش", "jeemseen": "جس"
}

# تهيئة جلسة Streamlit
if "text_output" not in st.session_state:
    st.session_state.text_output = ""

if "collecting" not in st.session_state:
    st.session_state.collecting = False

# واجهة الأزرار والعناصر
start_button = st.button("▶️ بدء الكاميرا")
stop_button = st.button("⏹️ إيقاف")
frame_placeholder = st.empty()
text_placeholder = st.empty()
audio_placeholder = st.empty()

# دالة توقع الكلمة من الحروف باستخدام Gemini
def match_word_via_gemini(input_letters):
    prompt = f"""
    لديك تسلسل من الحروف المكتشفة بلغة الإشارة: {" ".join(input_letters)}.
    ما الكلمة العربية الأقرب لهذا التسلسل؟
    أرجع الكلمة فقط دون أي شرح.
    """
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        st.error(f"خطأ في Gemini API: {e}")
        return "".join(input_letters)

# دالة تشغيل الكاميرا والتعرف على الحروف
def run_camera():
    cap = cv2.VideoCapture(0)
    last_label = ""
    st.session_state.collecting = True

    while st.session_state.collecting:
        ret, frame = cap.read()
        if not ret:
            st.error("❌ تعذر الوصول إلى الكاميرا.")
            break

        # تصغير الفريم لتحسين الأداء
        resized_frame = cv2.resize(frame, (320, 240))
        results = model.predict(resized_frame, conf=0.6, imgsz=320)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            label = class_names[cls_id]

            # تجاهل التكرارات
            if label != last_label:
                st.session_state.text_output += label + " "
                last_label = label

            # رسم مربع وتسمية
            cv2.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(resized_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # عرض الفريم في ستريملت
        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(rgb_frame, channels="RGB")

        # عرض النص المجمّع
        text_placeholder.subheader("النص المُجمع:")
        text_placeholder.write(st.session_state.text_output)

        time.sleep(0.05)

    cap.release()
    cv2.destroyAllWindows()

# عند الضغط على زر بدء
if start_button:
    st.session_state.text_output = ""
    st.session_state.collecting = True
    run_camera()

# عند الضغط على زر إيقاف
if stop_button:
    st.session_state.collecting = False
    input_classes = st.session_state.text_output.strip().split()

    if input_classes:
        # ترجمة الحروف إلى الحروف العربية
        translated_letters = [class_to_arabic.get(label, label) for label in input_classes]
        matched_word = match_word_via_gemini(translated_letters)

        st.success(f"✅ الكلمة المتوقعة: **{matched_word}**")
        st.session_state.text_output = matched_word

        # توليد الصوت
        tts = gTTS(matched_word, lang='ar')
        tts_fp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(tts_fp.name)

        # تشغيل الصوت داخل Streamlit
        with open(tts_fp.name, "rb") as audio_file:
            audio_bytes = audio_file.read()
            audio_placeholder.audio(audio_bytes, format="audio/mp3")
    else:
        st.warning("⚠️ لم يتم إدخال أي حروف.")
