# CV entry

**One line**

مرشد أكاديمي RAG للوائح كلية الذكاء الاصطناعي (7 لوائح، استرجاع هجين BM25 + كثيف، اقتباس حرفي بالمادة والصفحة، تقييم على 63 سؤال طلابي: Recall@5 = 0.86).

**Paragraph**

بنيت نظام استرجاع معزّز (RAG) يجيب أسئلة طلبة كلية الذكاء الاصطناعي من نصوص
اللوائح الرسمية بدل التخمين: استخراج النص من PDF وWord مع إصلاح تلف الحروف العربية
(ligature) وإعادة بناء الكلمات المقطوعة، وتقسيم يعتمد على المواد ويحفظ أرقام
الصفحات، وفهرسة 7 لوائح (199 مادة، 689 مقطع). الاسترجاع هجين بين BM25 والتمثيلات
الكثيفة (multilingual MiniLM عبر ONNX) بدمج RRF، مع تفضيل اللائحة السارية لكل
مرحلة. كل إجابة اقتباس حرفي مع اسم اللائحة ورقم المادة والصفحة، ورفض صريح عندما
لا تنص اللائحة. التقييم على 63 سؤالًا طلابيًا مُعنونًا: Recall@5 = 0.857،
MRR@10 = 0.776، nDCG@10 = 0.797 في البحث داخل اللائحة الصحيحة، و0.667 عند خلط
كل اللوائح، وهو الرقم الذي يفسر وجود محدد للبرنامج في الواجهة. الواجهة Streamlit
عربية من اليمين لليسار.

**Short English version**

Built a retrieval-augmented advisor over seven official faculty bylaws (199
articles, 689 chunks): Arabic text repair, article-aware chunking with page
anchors, hybrid BM25 + dense retrieval with reciprocal rank fusion, and
verbatim cited answers that refuse when the regulations are silent. Measured on
63 labelled student questions: Recall@5 0.857, MRR@10 0.776, nDCG@10 0.797
within the right document, 0.667 across all documents.
