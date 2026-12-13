# تشغيل Option 1

فك الضغط وثبّت requirements.txt في بيئة Python مناسبة لـPyTorch. الأمر التالي يشغّل تجربة واحدة على GPU. غيّر مجلد النتائج لكل تجربة.

```sh
python -m pip install -r requirements.txt
python train.py --architecture scratch --task lid --view normalized --lr 0.001 --output runs/scratch_lid_normalized
```

لمقارنة التطبيع غيّر view إلى raw، واستخدم مجلد نتائج جديدًا. اختَر task بقيمة sentiment لمشاعر EESA. لإضافة خصائص الحروف إلى Transformer من الصفر، أضف characters.

```sh
python train.py --architecture scratch --task sentiment --view normalized --characters --lr 0.001 --output runs/scratch_sentiment_characters
python train.py --architecture xlmr --task lid --paired --view normalized --output runs/xlmr_lid
python train.py --architecture xlmr --task sentiment --paired --view normalized --output runs/xlmr_sentiment
python train.py --architecture xlmr --task joint --view normalized --output runs/xlmr_joint
```

XLM-R يحتاج تنزيل النموذج والـtokenizer من Hugging Face. defaults تحفظ النقاط وتستخدم حد خمس دورات، ويمكن تغيير epochs وpatience. الاستكمال بإضافة resume مع نفس البيانات والإعدادات ومجلد النتائج.

## الملفات

| الملف داخل data/prepared_franco750 | استخدامه |
|---|---|
| train.jsonl | بيانات تدريب تحديد اللغة والمشاعر |
| dev.jsonl | التحقق واختيار الإعدادات |
| lexicon.json | 734 تحويلًا لتطبيع الفرانكو في مدخل النموذج |
| franco_pairs.csv | كل الـ750 مدخلًا بالمعنى والمثال وسبب الإدراج أو الاستبعاد |
| normalization_train.jsonl | 734 زوج input/target جاهزًا لتجربة تطبيع الكلمات |
| manifest.json | بصمات البيانات وعدد الأمثلة وتغطية القاموس |

بيانات التدريب فيها 4002 منشور لتحديد اللغة و2461 للمشاعر. التحقق فيه 500 لتحديد اللغة و818 للمشاعر. الكود يتجاهل الوسوم غير المتاحة عند تدريب كل مهمة. جمل الإكسل مؤلفة بمساعدة AI والمعاني للتفسير. القاموس مصدر مساعد ثابت، ويحتاج مراجعة لغوية مصرية قبل اعتماد تقييم نهائي. الأمثلة البشرية المعلّمة تظل مطلوبة لقياس دقة التطبيع وعينة الفريق.

القاموس يغير 10 مواضع فقط في تدريب EESA و5 في التحقق. تقييم أثره على المشاعر يحتاج عينة فيها فرانكو كافٍ. قواعد منع التباس الكلمات القصيرة والإنجليزية تقريبية، ويُستخدم نفس القاموس في التدريب والتوليد والتقييم.

فُحصت نقاط القراءة وتجهيز الدفعات والحساب والتدرجات للنموذج من الصفر. التدريب الكامل ونتائج الجودة تتطلب تشغيل التجارب. جهّز الاختبار المنفصل بعد اختيار الإعدادات.

## مصادر البيانات والكود

تحديد اللغة من https://github.com/HaifaCLG/Arabizi وhttps://github.com/CSabty/Arabic-English-Intra-Word-Code-Switching-Corpus .
المشاعر من https://github.com/ASTalaat/EESA-Corpus .
الكود من تنفيذ المشروع السابق ويشمل مساعدات AI. يوثق manifest.json بصمات المدخلات وتضمين القاموس.
