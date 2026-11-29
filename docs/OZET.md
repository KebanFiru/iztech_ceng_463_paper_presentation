# Semantic Energy: özet ve değerlendirme

Makale: Ma ve ark., *Semantic Energy: Detecting LLM Hallucination Beyond Entropy*,
[arXiv:2508.14496v3](https://arxiv.org/abs/2508.14496).

**Bu projenin amacı:** makalenin bir kopyasını (replikasyon) oluşturmak, sonuçlarını sınamak ve
yöntemin iyi ve kötü yanlarını karşılaştırmak.

## 1. Makale ne öneriyor?

Bir soruya birden çok cevap örneklenir ve aynı anlama gelenler kümelenir.

- **Semantic Entropy (karşılaştırılan yöntem):** küme olasılıklarının entropisi. Tüm cevaplar tek
  kümedeyse entropi 0'dır; model tutarlı biçimde yanlış olsa da "emin" görünür.
- **Semantic Energy (önerilen):** softmax sonrası olasılık yerine ham logit kullanır
  (enerji ≈ −logit, Boltzmann dağılımından esinlenerek). Düşük enerji daha güvenilir sayılır.

Deneyler: Qwen3-8B ve ERNIE-21B-A3B; CSQA (Chinese SimpleQA, Çince) ve TriviaQA (İngilizce). Metrikler: AUROC,
AUPR (yüksek iyi), FPR@95 (düşük iyi).

### Veri nereden geliyor?

CSQA ve TriviaQA makalenin test setleridir. Veri setlerini ayrıca indirmedik; yazarların
README'de paylaştığı `cache_data.tar.gz` arşivini kullandık. Arşivde sorular, doğru cevaplar,
iki modelin ürettiği cevaplar, token logitleri, doğruluk etiketleri ve kümeler bulunur. Yerel deney
soruları ve doğru cevapları buradan alır, cevapları ve logitleri yeniden üretir.

## 2. Ne yaptık?

1. Yazarların ara çıktılarından Tablo 1 ve 2'yi kendi kodumuzla yeniden hesapladık.
2. Makalede olmayan kontrol deneyleri ekledik (`scripts/analysis.py`).
3. Ollama + llama.cpp ile yerel modelde uçtan uca bir hat ve inceleme arayüzü kurduk.

Skorlama kuralını ve token kesmeyi yazarların notebook'undan aldık; kod bağımsız yeniden yazımdır.

## 3. Replikasyon sonucu (AUROC, %)

| Model / veri | Makale: Entropy → Energy | Biz: Entropy → Energy | Fark %95 güven aralığı |
|---|---|---|---|
| Qwen3 / CSQA | 71.6 → 76.1 | 70.7 → 75.7 | +3.6 … +6.4 |
| Qwen3 / TriviaQA | 69.6 → 74.8 | 71.2 → 79.0 | +6.7 … +8.8 |
| ERNIE / CSQA | 77.4 → 80.2 | 77.3 → 80.2 | +1.5 … +4.0 |
| ERNIE / TriviaQA | 75.1 → 81.0 | 75.2 → 81.0 | +4.7 … +6.8 |

Ana iddia (Energy > Entropy) dört kombinasyonda da doğrulanıyor. ERNIE Energy sayıları birebir
aynı; Qwen sayıları farklı (nedenleri için README, "Yeniden üretim notları"). Güven aralıkları
sorular üzerinde eşli bootstrap (1000 tekrar) ile hesaplandı.

## 4. Kontrol deneyleri (AUROC, %, tüm sorular)

| Skor | Qwen CSQA | Qwen TriviaQA | ERNIE CSQA | ERNIE TriviaQA |
|---|---|---|---|---|
| Semantic Energy | **75.7** | **79.0** | **80.2** | **81.0** |
| Semantic Entropy (notebook) | 70.7 | 71.2 | 77.3 | 75.2 |
| Entropy, yalnız küme frekansı | 72.3 | 72.9 | 80.0 | 76.1 |
| Yalnız en büyük kümenin boyutu | 71.8 | 72.8 | 79.6 | 75.8 |
| Energy, küme toplamı yerine ortalaması | 58.9 | 66.1 | 57.5 | 65.7 |
| Energy, kümelemesiz (ilk cevap) | 63.8 | 68.6 | 63.5 | 69.3 |
| Olasılık, kümelemesiz (ilk cevap) | 55.5 | 65.4 | 63.3 | 70.7 |

Tek kümeli sorular:

| Skor | Qwen CSQA | Qwen TriviaQA | ERNIE CSQA | ERNIE TriviaQA |
|---|---|---|---|---|
| Semantic Energy | **64.4** | **67.7** | **58.9** | **65.8** |
| Semantic Entropy | 50.0 | 50.0 | 50.0 | 50.0 |
| Energy, yalnız ilk cevap | 64.1 | 67.2 | 58.4 | 65.3 |
| Olasılık, yalnız ilk cevap | 57.5 | 64.5 | 55.1 | 61.1 |

### Uzunluk kontrolü

Notebook'taki Entropy cevap uzunluğuna göre normalize edilmemiş olasılık çarpımı kullanır; Energy
ise token başına ortalama logit kullanır. Entropy'yi de normalize edince:

| Tüm sorular | Qwen CSQA | Qwen TriviaQA | ERNIE CSQA | ERNIE TriviaQA |
|---|---|---|---|---|
| AUROC: Entropy, normalize | 72.7 | 72.9 | 79.0 | 76.2 |
| AUROC: Energy | 75.7 | 79.0 | 80.2 | 81.0 |
| FPR@95: Entropy, normalize | **73.7** | **66.3** | **61.8** | **60.6** |
| FPR@95: Energy | 74.0 | 69.5 | 65.0 | 63.7 |

AUROC farkı 1.2–6.1 puana iniyor; FPR@95'te normalize Entropy dört kombinasyonda da Energy'den iyi.
Bu satırlar için güven aralığı hesaplanmadı.

## 5. İyi yanlar

- **Sonuç tekrarlanabiliyor:** yayımlanan ara çıktılarla ERNIE Energy değerleri Tablo 1 ve 2'de
  aynen elde ediliyor; Energy her kombinasyonda Entropy'yi geçiyor.
- **Gerçek bir kör noktayı kapatıyor:** tek kümeli sorularda Entropy ayrım yapamazken Energy
  8.9–17.7 puan üstünde (ortalama 14.2; makale ">%13" diyor).
- **Logit, olasılıktan daha bilgili görünüyor:** tek kümeli sorularda tek bir cevabın ortalama
  logiti, aynı cevabın olasılığından 2.7–6.6, uzunluğa göre normalize log-olasılığından 2.3–5.2
  puan iyi.
- **Ucuz ve basit:** Semantic Entropy hattı zaten varsa ek model çağrısı gerekmez; yalnızca
  logitleri saklamak yeterlidir.
- Yazarlar kod defterini ve ara çıktıları paylaşmış.

## 6. Kötü yanlar ve açık noktalar

- **Karşılaştırma uzunluk açısından eşit değil.** Bölüm 4'teki uzunluk kontrolü, temel yöntem
  normalize edilince AUROC farkının küçüldüğünü ve FPR@95 üstünlüğünün tersine döndüğünü gösteriyor.

- **Tüm sorulardaki skor büyük ölçüde küme büyüklüğüne dayanıyor.** Skor küme üyelerinin
  *toplamı* olduğundan kalabalık küme avantajlı. Ortalamaya geçince AUROC 57.5–66.1'e düşüyor.
  Logit kullanmayan "küme boyutu" skoru 71.8–79.6 veriyor; ERNIE CSQA'da Energy ile farkı
  anlamlı değil (%95 GA −0.4 … +1.4). Diğer üçünde Energy yine anlamlı biçimde önde.
- **Karşılaştırılan temel yöntem zayıf kalmış olabilir.** Hiç olasılık kullanmayan, yalnız küme
  frekansına dayanan entropi, dört kombinasyonda da notebook'taki Semantic Entropy'den iyi.
  README'deki örnek kod olasılıkları `output_scores`'tan alıyor; bunlar sıcaklık ve top-k/top-p
  sonrası değerlerdir ve birçok token 1.0 olur (ERNIE TriviaQA'da cevapların %21.5'inde tüm
  token olasılıkları 1.0). Bunun neden olduğu makul ama ayrıca sınanmadı.
- **Kuramsal gerekçe sezgisel.** Softmax, tüm logitlere sabit eklenince değişmez; dolayısıyla
  logitin mutlak düzeyi eğitim kaybıyla belirlenmez. "Enerji = −logit" eşlemesi ampirik
  çalışıyor, ama modeller arası karşılaştırılabilir bir ölçek ya da garanti vermiyor.
- **Tek kümeli üstünlüğün ölçütü düşük.** Entropy orada tanım gereği sabit (AUROC 50), yani
  bilgi taşıyan her skor onu geçer. Mutlak değerler (58.9–67.7) orta düzeyde. Bu alt kümede
  kümelemenin katkısı da küçük (yalnız ilk cevapla neredeyse aynı sonuç).
- **Maliyet:** soru başına çok sayıda örnek ve kümeleme için ikinci bir model gerekiyor.
- **Replikasyon eksikleri:** Qwen için 10 örneğin 9'unun cevabı arşivde, küme dosyalarında
  tekrarlı satırlar var, notebook'taki yollar tutarsız, üretim kodu yalnızca README parçaları
  halinde ve repoda lisans dosyası yok.
- **Etiketler bir model tarafından veriliyor;** doğruluk ölçümü o modelin hatalarını taşıyor.

## 7. Değerlendirmemizin sınırları

- Makaledeki karşılaştırmada normalize edilmiş ve edilmemiş skorlar birlikte kullanılıyor.

- Kontrol skorları (küme boyutu, frekans entropisi, küme ortalaması) bizim tasarımımız; makalede yok.
- Her yöntem kendi seçtiği cevabın etiketiyle ölçülüyor (notebook böyle); tüm sorularda
  Energy ile Entropy'nin etiketi soruların %1.7–4.2'sinde farklı.
- Analiz yalnızca yazarların örneklerine dayanıyor; bağımsız örneklemeyle doğrulama henüz yapılmadı.
- Makalenin "thinking" modu deneyini (§4.3.3) tekrarlamadık.

## 8. Yerel deney

Ollama (qwen3:8b, 4-bit) cevap üretir, llama.cpp aynı model dosyasından logitleri hesaplar; ilk
denemelerde iki motorun log-olasılık farkı ortalama 0.01–0.07 çıktı. Güncel soru sayısı ve
metrikler: [../local_results/README.md](../local_results/README.md). En fazla 20 soruluk bu koşu,
yöntemleri karşılaştırmak için çok az. Hakem modelinin güvenilirliği README'de.

## Yeniden üretmek için

```bash
docker compose run --rm app python -m se.cli reproduce      # bölüm 3
docker compose run --rm app python scripts/analysis.py      # bölüm 3 (güven aralığı) ve 4
```
