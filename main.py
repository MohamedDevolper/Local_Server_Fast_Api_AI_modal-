import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import h5py
import pickle
import io

# 1. إعداد تطبيق FastAPI
app = FastAPI(title="Parkinson Detection API")

# إضافة CORS عشان الموبايل (Flutter) يقدر يتصل بالسيرفر بدون مشاكل
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. تحميل موديل التصنيف (Classifier)
# تأكد من أن المسار صحيح على جهازك
MODEL_PATH = "G:/parkinson_api/parkinson_model.h5"

try:
    with h5py.File(MODEL_PATH, "r") as f:
        clf = pickle.loads(f["model"][()])
    print("✅ Classifier model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading classifier: {e}")

# 3. بناء مستخرج الخصائص (Feature Extractor) باستخدام MobileNetV3
base_model = tf.keras.applications.MobileNetV3Large(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# إضافة الطبقات اللازمة لاستخراج 256 feature
x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
x = tf.keras.layers.BatchNormalization()(x)
dense_features = tf.keras.layers.Dense(256, activation="relu")(x)

feature_extractor = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=dense_features
)
print("✅ Feature Extractor ready!")

# 4. دالة معالجة الصورة قبل التنبؤ
def preprocess_image(image):
    # تغيير حجم الصورة ليتوافق مع MobileNet
    img = image.resize((224, 224))
    img = np.array(img)

    # التحويل من RGBA إلى RGB إذا كانت الصورة تحتوي على شفافية
    if img.shape[-1] == 4:
        img = img[:, :, :3]

    # إضافة بُعد إضافي (Batch dimension)
    img = np.expand_dims(img, axis=0)

    # معالجة الصورة الخاصة بـ MobileNetV3
    img = tf.keras.applications.mobilenet_v3.preprocess_input(img)
    return img

# 5. الـ Endpoints
@app.get("/")
def home():
    return {"message": "Parkinson Detection API is Running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # قراءة الملف المرفوع
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        # معالجة الصورة
        img = preprocess_image(image)

        # استخراج الـ Features (256 features)
        features = feature_extractor.predict(img)

        # اختيار أول 64 feature فقط كما يتطلب موديل الـ Classifier الخاص بك
        features_final = features[:, :64]

        # التنبؤ النهائي باستخدام Classifier (SVM/RandomForest/etc)
        pred = clf.predict(features_final)

        # 6. تحديد النتيجة والرسائل التوضيحية
        if pred[0] == 1:
            label = "Parkinson Detected"
            message = (
                "The analysis suggests signs of Parkinson's disease. Please do not worry, "
                "but we highly recommend visiting a specialized Neurologist for a professional clinical examination."
            )
        else:
            label = "Healthy"
            message = (
                "The analysis shows that you are healthy and not suffering from neurological issues. "
                "Any slight tremors might be a result of stress, anxiety, or physical exhaustion. Rest well!"
            )

        return {
            "status": "success",
            "prediction": label,
            "message": message
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}

# 7. لتشغيل السيرفر استخدم الكوماند التالي في الـ Terminal:
# uvicorn main:app --reload --host 0.0.0.0 --port 8000