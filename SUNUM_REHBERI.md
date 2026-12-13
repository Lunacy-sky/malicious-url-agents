# Sunum rehberi: sistemi anlamak ve değiştirmek

Bu dosya sizin için. Teslim zip'ine koymanız gerekmez.

## 1. Sistem tek paragrafta

Kullanıcı ana ajana doğal dille bir istek yazar. Ana ajan bir plan sunar, onay alır ve altı görev ajanını **sırayla, birer birer** başlatır. Her görev ajanı kendi araçlarını (Python fonksiyonları) çağırır, sonuçları bir klasöre yazar ve ana ajana rapor verir. Sonunda üç algoritma (Naive Bayes, karar ağacı, random forest) aynı veride eğitilmiş ve karşılaştırılmış olur.

Akılda tutulacak cümle: **Kararı LLM verir, hesabı araçlar yapar, kuralları program uygular.**

## 2. Temel kavramlar

**LLM (dil modeli).** Qwen3 8B. Ollama programı üzerinden bu bilgisayarda çalışır, internete veri gitmez.

**Araç (tool).** LLM'in çağırabildiği bir Python fonksiyonu. LLM kodu çalıştırmaz; yalnızca "şu aracı şu parametrelerle çağır" der. Çalıştıran programdır.

**Ajan.** Bir döngü: LLM'e sor → istediği aracı çalıştır → sonucu LLM'e göster → tekrar sor. LLM `final_answer` deyince döngü biter. Bu döngüyü smolagents kütüphanesinin `ToolCallingAgent` sınıfı sağlar.

**Ana ajan da aynı tür bir ajandır.** Farkı, "araç" listesinde görev ajanlarının ve `ask_user`'ın (kullanıcıya soru sorma) bulunmasıdır. smolagents buna `managed_agents` der.

### Bir görev ajanının tam döngüsü (Ajan 1)

| Adım | LLM'e giden | LLM'in yanıtı | Programın yaptığı |
| --- | --- | --- | --- |
| 1 | Rol, kurallar, araç listesi, görev: "Load the data with sample_percent=10." | `load_csv(sample_percent=10)` | CSV'yi okur, dosyaya yazar, sayıları JSON olarak döndürür |
| 2 | Öncekilerin hepsi + 1. adımın sonucu | `normalize_urls()` | Çalıştırır |
| 3 | Öncekiler + 2. adımın sonucu | `encode_labels()` | Çalıştırır |
| 4 | Öncekiler + 3. adımın sonucu | `final_answer("The data was loaded…")` | Raporu denetler, ana ajana iletir |

Yani Ajan 1 = 4 LLM çağrısı. Baştan sona bir çalıştırma yaklaşık 28–30 LLM çağrısıdır.

## 3. Baştan sona bir çalıştırma

1. Kullanıcı arayüzde isteği yazar. `Session.submit()` ana ajanı arka planda başlatır.
2. Ana ajan `ask_user` ile numaralı planı gösterir ve **durur**. "Yes" gelmeden hiçbir ajan başlayamaz.
3. Ajan 1 → 2 → 3 → 4 sırayla çalışır. Her rapor ana ajana döner, ana ajan sıradakini seçer.
4. Ajan 4 aykırı değerleri yalnızca **işaretler**. Ana ajan "796 kayıt bulundu, sileyim mi?" diye sorar.
   - Evet: Ajan 4 ikinci kez başlar ve siler.
   - Hayır: kayıtlar kalır, Ajan 5'e geçilir.
5. Ajan 5 üç modeli eğitir, Ajan 6 test verisinde ölçer.
6. Ana ajan özeti yazar. Takip isteği gelirse yalnızca gereken ajanlar yeniden çalışır.

### Altı görev ajanı

| # | Ajan | Araçları | Okuduğu → yazdığı dosya | Ne yapar |
| --- | --- | --- | --- | --- |
| 1 | Data Transformation | `load_csv`, `normalize_urls`, `encode_labels` | CSV → `1_transformed` | Örneklem alır, `http://` ve `www.` önekini ayırır, sınıfları 0–3 sayılarına çevirir |
| 2 | Data Filtering | `remove_invalid`, `remove_duplicates`, `split_train_test` | `1_transformed` → `2_train`, `2_test` | Bozuk, tekrarlı ve çelişkili etiketli URL'leri atar, %80/%20 böler |
| 3 | Feature Extraction | `extract_url_features` | `2_*` → `3_train`, `3_test` | Her URL'den 20 sayı üretir: uzunluklar, nokta/tire/rakam sayısı, entropi, IP mi, şüpheli kelime… |
| 4 | Outlier Detection | `detect_outliers`, `remove_outliers` | `3_train` → `4_flagged`, `4_train` | Isolation Forest + URL uzunluğunda IQR kuralı. Yalnızca eğitim verisinde |
| 5 | Algorithm Execution | `train_models` | `4_train` → `5_pred_*`, `models/` | Üç modeli eğitir; süre ve belleği ölçer |
| 6 | Evaluation | `evaluate_models` | `5_pred_*` → `6_evaluation.json` | Accuracy, precision, recall, F1, karışıklık matrisi, çapraz doğrulama, McNemar testi |

Ajanlar birbirine **veri göndermez**. Veri `workspace/` klasöründeki dosyalardadır. LLM yalnızca sayıları ve dosya adlarını görür, veri setini hiç görmez.

## 4. Programın uyguladığı kurallar

LLM hata yapabilir. Bu kurallar prompt'ta da yazar, ama asıl güvence koddadır (`urlagents/session.py`).

| Kural | Fonksiyon |
| --- | --- |
| Onaysız hiçbir şey başlamaz; sıra atlanmaz; görev en fazla 2 kez denenir | `why_not_start` |
| Aykırı değer kararı verilmeden eğitim başlamaz | `why_not_start` |
| Onaysız silme yapılmaz | `remove_outliers` (`steps/outliers.py`) |
| Plan numaralı liste olmalı | `_ask` |
| Araçlarını çalıştırmayan ajan rapor veremez | `tools_were_used` |
| Rapordaki sayılar araç sonuçlarında olmalı | `numbers_come_from_tools` → `number_check.py` |
| Raporda zorunlu alan eksikse program ekler | `missing_fields` (`number_check.py`) |
| Değerlendirme yapılmadıysa kalite iddiası işaretlenir | `quality_unknown` |
| Kullanıcının istemediği parametre değeri reddedilir | `parameter_check.py` |

**Anlatmaya değer iki gerçek örnek**

*Onay kuralı:* Ana ajan bir testte Ajan 4'e "aykırıları bul ve sil" dedi. Ajan `remove_outliers` aracını üç kez çağırdı, program üçünü de reddetti. Ana ajan bunun üzerine kullanıcıya sordu.

*Parametre kuralı:* Başka bir testte Ajan 3, kimse istemeden `use_scheme_features=True` verdi. Naive Bayes'in F1'i 0,39'dan 0,67'ye çıktı. Raporlanan sayılar doğruydu ama deney yanlıştı. Parametre denetimi bunun üzerine eklendi.

## 5. Dosyalar

### Hangi dosyaya ne kadar hakim olmalı?

Hoca demoda üç tür değişiklik ister (PDF bölüm 7): **parametre değiştir**, **bir ajanın raporuna alan ekle**, **bir ajanı kapat**. Ardından etkisini açıklamanızı bekler. Öncelik sırası buna göre:

| Öncelik | Dosyalar | Neden |
| --- | --- | --- |
| 1: ezbere bilin | `config.yaml`, `urlagents/prompts.py`, `urlagents/steps/*.py` (her ajanın `ws.record(...)` satırı) | Üç değişiklik türünün hepsi bu dosyalarda yapılır |
| 2: akışını anlatabilin | `urlagents/session.py`, `urlagents/tools.py` | Ana ajan, görev ajanları, kurallar ve araçlar. "Nasıl çalışıyor?" sorusunun cevabı |
| 3: ne yaptığını bilin | `llm.py`, `workspace.py`, `number_check.py`, `parameter_check.py`, `runlog.py`, `gui/*.py` | LLM iletişimi ve log (PDF 2.6), ortak klasör, denetimler, üç ekran (PDF 2.7) |
| 4: varlığını bilin | `experiments/`, `scripts/`, `charts.py`, `tests/` | Performans analizi (PDF 4), yardımcı betikler |

Kodun içindeki yorumlar şu etiketlerle başlar. Editörde arayarak ilgili yerleri hemen bulabilirsiniz:

- `[DEMO]`: hocanın isteyebileceği bir değişikliğin yapıldığı yer
- `[PDF x.y]`: ödev PDF'indeki o maddeyi karşılayan kod
- `[TR]`: Türkçe açıklama

Yorumlar kodun davranışını değiştirmez. `tools.py` içindeki docstring'ler ve `prompts.py` içindeki üç tırnaklı metinler LLM'e gider. Açıklama eklemek isterseniz bunlara değil, yalnızca `#` satırlarına yazın.

### Çekirdek: `urlagents/`

| Dosya | Görevi |
| --- | --- |
| `session.py` | **Sistemin kalbi.** `TaskAgent`: bir görev ajanı; `__call__` görevi başlatır, raporu denetler. `Session`: ana ajanı kurar (`_build_agents`), araçları çalıştırır (`_run_tool`), kullanıcıya sorar (`_ask`), kuralları uygular (`why_not_start`), bir isteği baştan sona yürütür (`handle`) |
| `prompts.py` | Ajanlara verilen talimatlar. `TASK_AGENTS`: her görev ajanının rolü, araç sırası, çalışma biçimi ve raporunda bulunması gereken alanlar. `MAIN_AGENT_PROMPT`: ana ajanın kuralları |
| `tools.py` | LLM'in gördüğü araçlar. Fonksiyonların İngilizce açıklamaları LLM'e gider; LLM aracı bunlara bakarak seçer. Asıl işi `steps/` yapar |
| `steps/*.py` | Veri işlemleri; her ajan için bir dosya. Burada LLM yoktur, düz pandas ve scikit-learn kodudur |
| `steps/train_worker.py` | Her algoritmayı ayrı bir süreçte eğitir. Böylece bellek ölçümleri birbirine karışmaz |
| `llm.py` | LLM bağlantısı. Her çağrıyı loga yazar. Yanıttaki **ilk** araç çağrısını alır, gerisini atar: "aynı anda tek ajan" kuralı buradan gelir |
| `workspace.py` | Ortak klasör ve `state.json` (her adımın durumu ve sonucu). Bir adım yeniden çalışınca sonrakileri "stale" (güncel değil) işaretler |
| `runlog.py` | Log: `logs/<tarih>/events.jsonl` (mesajlar) ve `llm_calls.jsonl` (her LLM çağrısı) |
| `number_check.py` | Rapordaki sayıları ve zorunlu alanları denetler |
| `parameter_check.py` | Parametre değerlerinin kaynağını denetler |
| `charts.py` | Bütün grafikler |
| `config.py` | `config.yaml` dosyasını okur; sınıf ve algoritma listeleri |

### Diğerleri

| Dosya | Görevi |
| --- | --- |
| `config.yaml` | Bütün ayarlar ve ajan anahtarları |
| `app.py`, `gui/` | Streamlit arayüzü; her ekran bir dosya. `shared.py` üç ekranın aynı oturumu kullanmasını sağlar |
| `run_cli.py` | Aynı konuşma, terminalde. Arayüz açılmazsa **yedek plan** |
| `scripts/setup_ollama.py` | Modeli indirir ve hazırlar (bir kez) |
| `scripts/run_pipeline.py` | Altı adımı LLM'siz çalıştırır |
| `experiments/` | Rapor için deneyler, sonuç CSV'leri ve grafikler |
| `tests/` | 38 otomatik test. LLM yerine senaryolu bir taklit kullanır |

## 6. Değişiklik nasıl yapılır

**Altın kural:** `config.yaml` değişti → arayüzde **New session**. Bir `.py` dosyası değişti → terminalde `Ctrl+C`, uygulamayı **yeniden başlat**.

**New session ve Clear results farkı:** New session sohbeti temizler ve `config.yaml`'ı yeniden okur, ama çalışma alanındaki sonuçlar kalır (sağdaki ajanlar "done" görünmeye devam eder; değişen parametreden etkilenen adımlar "stale" olur ve yalnızca onlar yeniden çalışır). **Clear results** buna ek olarak `workspace/` içindeki eski sonuçları siler: bütün ajanlar "pending" olur, Results ekranı boşalır. Ajanlar çalışırken Clear results düğmesi kapalıdır (`gui/shared.py` → `clear_results`).

### A. Parametre değiştirmek

**Sohbetten (en hızlısı):** *Set max_depth to 10 and run only the last two agents again.* Yalnızca Ajan 5 ve 6 çalışır, yaklaşık 1 dakika.

**Dosyadan:** `config.yaml` içinde değeri değiştir → kaydet → **New session** → isteği yaz.

| Parametre | Ne işe yarar | Çalışması gereken ajanlar | Beklenen etki |
| --- | --- | --- | --- |
| `max_depth` | Ağaçların en fazla derinliği | 5–6 | Küçülünce ağaçlar basitleşir, F1 düşer |
| `n_estimators` | Ormandaki ağaç sayısı | 5–6 | Süre ve bellek artar, F1 çok az değişir |
| `min_samples_leaf` | Karar ağacının yaprağındaki en az kayıt | 5–6 | Büyüyünce ağaç daha genel olur |
| `var_smoothing` | Naive Bayes'in varyansa eklediği pay | 5–6 | Yalnızca Naive Bayes değişir |
| `cv_folds` | Çapraz doğrulama kat sayısı | 6 | Test skorları değişmez |
| `contamination` | Aykırı sayılacak kayıt oranı | 4–6 | Daha çok kayıt işaretlenir |
| `iqr_factor` | URL uzunluğu sınırı | 4–6 | Küçülünce daha çok uzun URL işaretlenir |
| `use_scheme_features` | `http/https` özellikleri | 3–6 | Skorlar yapay olarak yükselir |
| `test_size` | Test payı | 2–6 | Eğitim ve test boyutu değişir |
| `sample_percent` | Verinin yüzdesi | 1–6 | Veri arttıkça ağaçların F1'i artar |

**Türkçe yazmak:** Türkçe istekler de çalışıyor. Denenmiş cümleler:

- *Verinin %5'i ile analizi çalıştır ve üç algoritmayı karşılaştır.*
- *Ağaç derinliğini 10 yap ve sadece son iki ajanı tekrar çalıştır.*
- *Rastgele ormandaki ağaç sayısını 50'ye düşür ve tekrar eğit.*
- *Aykırı değer oranını %2 yapıp gerekli ajanları yeniden çalıştır.* (Yeni plan sorar. Planda veri yüzdesi 100 çıkabilir; istemiyorsan "Hayır, verinin %5'i ile" yaz.)

Parametre adını İngilizce yazmak (`max_depth`, `contamination`) en güvenlisidir. Demoda İngilizce cümleleri tercih et. Onay vermeden önce plandaki sayıları oku. Cevabın altında *no agent ran for this request* yazıyorsa hiçbir ajan çalışmamıştır; isteği daha açık yaz.

Not: Sohbetten verilen `max_depth` hem karar ağacını hem ormanı değiştirir. `config.yaml` içinde ikisi ayrı satırdır.

### B. Bir ajanın raporuna alan eklemek

Örnek: Ajan 4 en uzun URL'nin uzunluğunu da raporlasın. Gerçek modelle denendi, çalışıyor.

1. `urlagents/steps/outliers.py`, `detect_outliers` içindeki `ws.record(...)` sözlüğüne ekle:
   ```python
   "longest_url": int(df["url_length"].max()),
   ```
2. `urlagents/prompts.py`, `outlier_detection` altındaki `must_report` listesine adını ekle:
   ```python
   "must_report": ["longest_url", "outliers_found", "outliers_removed"]},
   ```
3. Uygulamayı yeniden başlat ve çalıştır.

Yeni alan raporda ve raporun altındaki **All fields of this report** bölümünde görünür. Diğer ajanlarda da yöntem aynı: `steps/<ajan>.py` → `ws.record`, sonra `prompts.py` → `must_report`. Değer tam sayıysa `int(...)`, ondalıksa `round(float(...), 4)` ile yaz; pandas'ın kendi sayı türleri JSON'a çevrilemez.

**Hangi ajan, hangi dosya?** Alanı, ajanın `ws.record(...)` satırının hemen altına ekle. Aşağıdaki satırlar denendi:

| Ajan | Dosya ve satır | Eklenebilecek örnek alan |
| --- | --- | --- |
| 1 Transformation | `urlagents/steps/transformation.py:42` | `"different_urls": int(df["url"].nunique()),` |
| 2 Filtering | `urlagents/steps/filtering.py:24` | `"invalid_percent": round(100 * float((~valid).mean()), 2),` |
| 3 Feature Extraction | `urlagents/steps/features.py:82` | `"longest_test_url": int(features["url_length"].max()),` |
| 4 Outlier Detection | `urlagents/steps/outliers.py:48` | `"longest_url": int(df["url_length"].max()),` |
| 5 Algorithm Execution | `urlagents/steps/execution.py:77` | `"total_train_seconds": round(sum(r["train_seconds"] for r in results.values()), 2),` |
| 6 Evaluation | `urlagents/steps/evaluation.py:101` | `test_records` zaten hesaplanıyor, aşağıdaki nota bak |

**Önce şuna bak:** İstenen değer `ws.record(...)` içinde zaten varsa yalnızca adını `must_report` listesine yazman yeter. Örneğin `outliers_percent` (Ajan 4), `test_size` (Ajan 2), `test_records` (Ajan 6).

### C. Bir ajanı kapatmak

`config.yaml` → `agents` → `outlier_detection: false` → **New session** → analizi çalıştır.

| Kapatılan | Sonuç |
| --- | --- |
| 4 Outlier Detection | Sorunsuz. Ajan 5, Ajan 3'ün dosyasını kullanır. Naive Bayes biraz kötüleşir, ağaçlar neredeyse aynı kalır |
| 6 Evaluation | Modeller eğitilir, kalite ölçülmez. Sonuç ekranı boş kalır |
| 1, 2, 3 veya 5 | Sonraki ajan girdisini bulamaz, iki denemeden sonra iş durur ve kullanıcıya söylenir. Beklenen davranış budur: bu adımlar zorunlu |

### D. Olası başka istekler

| İstek | Yer |
| --- | --- |
| Yeni bir URL özelliği | `steps/features.py`, `build_features`. Örnek: `f["n_colons"] = [u.count(":") for u in url]` |
| Yeni şüpheli kelime | `steps/features.py`, `SUSPICIOUS_WORDS` |
| scikit-learn'ün başka bir parametresi | `config.yaml`'da algoritmanın altına satır ekle. Örnek: `decision_tree` altına `criterion: entropy` |
| Ajanın davranışı veya dili | `prompts.py` |
| Yeniden deneme sayısı | `config.yaml`, `max_attempts_per_task` |
| Anlamlılık düzeyi | `config.yaml`, `alpha` |
| Başka bir model | `config.yaml`, `llm` |

## 7. Sonuçlar ve "etkisini açıkla" sorusu

Tam veri, 125.437 test kaydı:

| | Macro F1 | Accuracy | Eğitim | Bellek |
| --- | --- | --- | --- | --- |
| Naive Bayes | 0,354 | 0,270 | 0,08 sn | 51 MB |
| Karar ağacı | 0,751 | 0,782 | 2,4 sn | 24 MB |
| Random forest | 0,809 | 0,824 | 10,6 sn | 751 MB |

| Değişiklik | Naive Bayes | Karar ağacı | Random forest |
| --- | --- | --- | --- |
| Varsayılan (derinlik 20, 100 ağaç, aykırılar silinmiş) | 0,354 | 0,751 | 0,809 |
| `max_depth` = 5 | 0,354 | 0,364 | 0,641 |
| `max_depth` = 10 | 0,354 | 0,632 | 0,719 |
| `max_depth` = 30 | 0,354 | 0,755 | 0,825 |
| `n_estimators` = 10 | 0,354 | 0,751 | 0,803 |
| Aykırılar silinmemiş | 0,304 | 0,754 | 0,811 |
| `http` özellikleri açık | 0,679 | 0,852 | 0,888 |

- **Derinlik azalınca F1 neden düşer?** Ağaç daha az soru sorabilir, sınıfları ayıramaz (underfitting). Orman daha az etkilenir, çünkü 100 ağacın oyu hataları dengeler.
- **Derinlik Naive Bayes'i neden değiştirmez?** Ağaç kullanmaz.
- **Aykırıları silmek neden yalnızca Naive Bayes'e yarar?** Naive Bayes her özellik için ortalama ve varyans hesaplar; birkaç çok uzun URL bunları bozar. Ağaçlar yalnızca "eşikten büyük mü" diye bakar, uç değerin ne kadar uç olduğu önemli değildir.
- **Ağaç sayısı neden az etkiler?** Yaklaşık 10 ağaçtan sonra oylama büyük ölçüde oturur. Süre ve bellek ise artmaya devam eder.

## 8. Hocanın sorabileceği sorular

**Neden macro F1, accuracy değil?** Veri dengesiz: test verisinin %67'si benign. Her şeye "benign" diyen bir model %67 accuracy alır. Macro F1 dört sınıfa eşit ağırlık verir.

**Veri dengesizliğini nasıl çözdünüz?** Üç önlem var. (1) Karar ağacı ve rastgele orman `class_weight="balanced"` ile eğitilir (`execution.py:42` ve `:45`): az görülen sınıfın hatası daha ağır sayılır. Eğitim verisinde malware'in ağırlığı 6,65, benign'in 0,37. (2) Veri sınıf oranları korunarak bölünür (stratified); malware eğitimde de testte de %3,8. (3) Başarı macro F1 ve sınıf bazında ölçülür. Veri çoğaltılmaz veya atılmaz. Naive Bayes'te ağırlık yoktur.

Ağırlığın etkisi (tüm veri, aykırılar silinmeden, rastgele orman):

| | Ağırlıklı (bizimki) | Ağırlıksız |
| --- | --- | --- |
| Yakalanan malware (recall) | %88,8 | %83,4 |
| Yakalanan phishing (recall) | %81,9 | %52,7 |
| Yanlış alarm verilen benign | %18,8 | %2,5 |
| Macro F1 | 0,811 | 0,820 |
| Accuracy | 0,827 | 0,869 |

Yani ağırlık F1'i yükseltmez; daha çok tehlikeli URL yakalar, karşılığında daha çok yanlış alarm verir. Güvenlikte kaçırılan saldırı daha pahalı olduğu için bunu seçtik.

**Naive Bayes neden bu kadar kötü?** İki varsayımı da tutmuyor. Özellikler bağımsız değil (URL uzunluğu ile harf sayısı birlikte artar) ve çan eğrisi gibi dağılmıyor (çoğu sayım 0). Accuracy'si, hep "benign" demekten bile düşük. Baseline olarak bunu göstermesi işe yarar.

**Karmaşıklıkları?** n kayıt, d özellik, T ağaç için eğitim: Naive Bayes O(n·d); karar ağacı yaklaşık O(d·n·log n); random forest bunun T katı, ama her bölmede yalnızca √d özelliğe bakar ve ağaçlar paralel eğitilir.

**`http://` önekini neden çıkardınız?** Defacement kayıtlarının %100'ünde, benign kayıtların %8'inde var. Bu, dosyanın nasıl toplandığını gösterir, sayfanın zararlı olup olmadığını değil. Model bunu kopya gibi kullanırdı (data leakage).

**Aykırı değerleri neden yalnızca eğitim verisinde siliyorsunuz?** Test verisi gerçek hayatı temsil eder. Zor kayıtları ondan silmek sonucu olduğundan iyi gösterirdi.

**McNemar testi nedir?** İki modelin **aynı** test kayıtlarındaki hatalarını karşılaştırır: yalnızca birinin bildiği kayıtlar ile yalnızca diğerinin bildiği kayıtlar dengeli mi? Üç çift için de fark anlamlı çıktı.

**LLM sayı uydurursa?** Rapordaki her sayı araç sonuçlarında aranır. Yoksa ajan iki kez uyarılır; düzelmezse rapor işaretlenir. Denetim 10'a kadar olan tam sayılara bakmaz ("5 folds" gibi).

**Sistemin zayıf yanı ne?** Program sayıları denetler, yorumları denetlemez. Model bir testte en yavaş tahmin yapan algoritmaya "en hızlı" dedi. Kesin bilgi için Results & Analysis ekranına bakılır; oradaki her şey doğrudan araçlardan gelir.

**Sıra belliyse neden LLM?** Sabit bir betik serbest metinle yazılmış isteği, takip isteklerini ve başarısız bir görevden sonra ne yapılacağını anlayamaz. Bedeli süre: LLM çağrıları toplam sürenin büyük kısmını alır.

**Neden yerel model?** Ücretsiz, internetsiz çalışır, veri dışarı çıkmaz. Bedeli: küçük model daha çok hata yapar, bu yüzden program denetimleri gerekir.

## 9. Demo planı (4–5 dakika)

**Derste, sıra gelmeden önce**
1. Ollama açık mı? Bilgisayar prize takılı mı? Tarayıcıyı (uygulamanın sekmesi hariç), Wallpaper Engine'i ve ekran kartını kullanan diğer programları kapat; açık kalınca model belirgin biçimde yavaşlıyor.
2. Uygulamayı başlat: `.venv\Scripts\python -m streamlit run app.py`
3. %10 ile tam analizi bir kez çalıştır. Hem model belleğe yüklenir hem de sonuçlar hazır olur.

**Sunumda**
1. *Dataset Manager* (30 sn): 651.191 kayıt, 4 sınıf, `http` önekindeki tuzak.
2. *Workflow Runner* (1,5 dk): bitmiş çalıştırmanın mesajlarını göster. Sonra canlı olarak yaz: *Set max_depth to 10 and run only the last two agents again.*
3. *Results & Analysis* (1 dk): tablo, karışıklık matrisi, en iyi model ve bedeli.
4. Hocanın istediği değişiklik.

**Bir şey ters giderse**

| Belirti | Çözüm |
| --- | --- |
| "Connection error" | Ollama kapalı. Başlat menüsünden aç |
| İlk yanıt çok yavaş | Model belleğe yükleniyor, bekle |
| Değişiklik etkisiz | `config.yaml` için New session, `.py` için yeniden başlatma |
| Ana ajan isteği yanlış anladı | Plana "No" de ve ne istediğini yaz. Örnek: *No. Run only the last two agents with max_depth=20.* |
| Ana ajanın yorumu yanlış | *Which class is the hardest?* gibi sorularda olabiliyor. *Results & Analysis* ekranındaki tabloyu esas al |
| Ajan aynı hatayı tekrarlıyor | Stop → isteği daha açık yaz, parametreyi adıyla ver |
| Arayüz açılmıyor | `.venv\Scripts\python run_cli.py` |

## 10. Kendinizi sınayın

Demodan önce ikiniz de şunları **kendi başınıza** bir kez yapın:

1. `n_estimators` değerini 50 yapıp analizi %5 veriyle çalıştırın.
2. Ajan 3'ün raporuna bir alan ekleyin (örneğin eğitim verisindeki ortalama URL uzunluğu).
3. Ajan 4'ü kapatıp sonucu karşılaştırın. Sonra geri açın.
4. Bir LLM çağrısını ekranda açıp gönderilen mesajı ve yanıtı birbirinize anlatın.
