import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent / "model_training_metrics_plots_best_model"
sys.path.insert(0, str(BASE_DIR))

from src.inference.predict import load_predictor, predict_comment

model, tokenizer, device, max_len = load_predictor(BASE_DIR / "aste_outputs" / "best_model")

comments = [
    "يا خويا سيارة روعة المشكل الوحيد أنها  تستهلك الوقود",
    "لمانوال افضل للكساب",
    "الصينية مليحة فالمحرّك. العالمية فالميزات",
    "سيارة جيدة بالنسبة لسعر تعها يعني قيمة مقابل سعر",
    "استهلاك غير طبيعي للبنزين وسط المدينة أو وسط الزحمة،  كما أنصح المقبلين على شراء هذه السيارة ان يفضلو علبة سرعات يدوية افضل من الاتوماتكية.  لأنها فراجيل بزاف الاتوماتيك  مقارنة بالسيارات اليابانية والالمانية",
    "Nînæ Cĥ راني كاسب المانيال متعة  يجي موتور سامل مافيهش خالوطة  1.5 essence sans turbo",
    "بصحتك اختيار ذكي، صح المانيال ناجحة ما شاء الله و تمشي في الطريق خير من اوطو",
    "سيارة عادية"
]




for c in comments:
    preds = predict_comment(c, model, tokenizer, max_len, device)
    print(c, "->", [(p["target"], p["opinion"], p["sentiment"]) for p in preds])