# Semantic Energy demo

Ma ve ark., *Semantic Energy: Detecting LLM Hallucination Beyond Entropy*
([arXiv:2508.14496](https://arxiv.org/abs/2508.14496),
[yazarların reposu](https://github.com/MaHuanAAA/SemanticEnergy)) için yeniden üretim ve demo ortamı.

## Amaç

Bu makalenin bir kopyasını (replikasyon) oluşturmak ve yöntemin **iyi ve kötü yanlarını
karşılaştırmak**. Ayrıntılı özet ve kanıtlar: **[docs/OZET.md](docs/OZET.md)**.

| İyi yanlar | Kötü yanlar / açık noktalar |
|---|---|
| Energy, dört model/veri kombinasyonunda da Entropy'yi geçiyor | Tüm sorulardaki skor büyük ölçüde küme büyüklüğüne dayanıyor |
| ERNIE Energy sonuçları birebir tekrarlanıyor | Logit kullanmayan frekans entropisi, notebook'taki Entropy'den iyi: temel yöntem zayıf kalmış olabilir |
| Entropy'nin kör kaldığı tek kümeli sorularda 8.9–17.7 puan üstün | O alt kümede mutlak başarı orta (AUROC 59–68) |
| Mevcut hatta neredeyse ek maliyet yok | Örnekleme ve kümeleme maliyeti sürüyor; Qwen sonuçları birebir tutmuyor |

**Uzunluk kontrolü:** Entropy cevap uzunluğuna göre normalize edilince FPR@95'te Energy'yi geçiyor,
AUROC farkı da küçülüyor (OZET, bölüm 4).

Sonuçlar: [original_results/](original_results/README.md) (makalenin verisinden yeniden üretim),
[local_results/](local_results/README.md) (yerel koşumuz). Hepsini üretmek için: `scripts/finish.sh`.
Büyük veri dosyaları repoya eklenmez; `se.cli download` indirir.

## Kurulum

Gerekenler: Docker + Compose; GPU için NVIDIA Container Toolkit (CDI).
GPU yoksa `docker-compose.yml` içindeki `devices` satırlarını silin.

```bash
cp .env.example .env                      # isteğe bağlı
docker compose up -d --build
docker compose run --rm app python -m se.cli download    # yazar verisi, 131 MB (açılınca ~650 MB)
docker compose run --rm app python -m se.cli pull        # qwen3:8b, ~5.2 GB (yalnız yerel deneyler için)
```

Arayüz: <http://localhost:8501> · durdurmak: `docker compose down`

## Kullanım

| Komut (`docker compose run --rm app …`) | İş |
|---|---|
| `python -m se.cli reproduce` | Tablo 1 ve 2'yi terminalde hesaplar (GPU gerekmez) |
| `python -m se.cli run --n 20` | Yerel modelle 20 TriviaQA sorusu koşar |
| `python -m se.cli run --n 20 --dataset csqa --name csqa20` | Çince veri seti |
| `python scripts/analysis.py` | Kontrol deneyleri ve güven aralıkları |
| `python scripts/compare_variants.py` | Tüm ön işleme seçeneklerini karşılaştırır |
| `python -m pytest` | Testler |

`run` her sorudan sonra `data/runs/<ad>.jsonl` dosyasına yazar; kesilirse aynı komutla devam eder.
Yeni koşular sayfa yenilenince kenar çubuğunda görünür.

Arayüz sekmeleri: makale/yeniden üretim karşılaştırması, ROC/PR ve skor dağılımları,
kümeleme ve skor seçenekleri, soru ve token inceleyici, tek soruluk canlı deneme.

## Nasıl çalışıyor

```
soru ──► Ollama (n örnek) ──► llama-cpp-python (aynı GGUF, ham logitler, CPU)
                 │                              │
                 └──► Ollama: kümeleme + doğru/yanlış ──► skorlar ──► AUROC / AUPR / FPR@95
```

Ollama API'si yalnızca log-olasılık verir; Semantic Energy ham logit ister. Bu yüzden her cevap
aynı model dosyasıyla yeniden puanlanır. `check_mae` alanı iki motorun log-olasılık farkını tutar
(ilk denemelerde ortalama 0.01–0.07).

- **Semantic Energy skoru:** küme içindeki cevapların ortalama token logitlerinin toplamı;
  en yüksek skorlu küme seçilir (yüksek = düşük enerji = güvenilir).
- **Semantic Entropy skoru:** küme olasılıklarının entropisinin eksilisi.
- Etiket, seçilen kümenin ilk cevabının doğruluğudur (yazar notebook'undaki gibi).

## Yeniden üretim notları

`reproduce` çıktısı, AUROC (%):

| Model / veri | Energy: makale → biz | Entropy: makale → biz |
|---|---|---|
| ERNIE / CSQA | 80.2 → 80.2 | 77.4 → 77.3 |
| ERNIE / TriviaQA | 81.0 → 81.0 | 75.1 → 75.2 |
| Qwen3 / CSQA | 76.1 → 75.7 | 71.6 → 70.7 |
| Qwen3 / TriviaQA | 74.8 → 79.0 | 69.6 → 71.2 |

- **ERNIE:** notebook'un token kesmesiyle (ilk iki token'dan sonraki ilk `23` id'sinde) Energy
  değerleri Tablo 1 ve 2'de birebir aynı.
- **Qwen3:** birebir tutmuyor. Arşivde 10 örneğin 9'u var ve küme dosyalarında tekrarlı satırlar
  bulunuyor. Notebook küme satırını sıra numarasıyla okuyor; biz soru kimliğiyle eşliyoruz
  (`position` seçeneği TriviaQA'da makaleye yaklaşır, CSQA'da sonucu bozar). Farkın nedeni kesin değil.
- **Tek kümeli Entropy FPR@95:** tüm skorlar eşit olduğundan bizde 100, makalede 95.
- **Küme toplamı önemli:** toplam yerine küme *ortalaması* kullanılırsa Qwen3/CSQA'da AUROC
  75.7'den 58.9'a düşer. Yani tüm sorulardaki üstünlüğün bir kısmı küme büyüklüğünden gelir.
  Tek kümeli sorularda ikisi aynıdır.

## Yerel deneylerin makaleden farkları

Yerel sayılar makaleyle doğrudan karşılaştırılamaz:

- Model Ollama'nın 4-bit (Q4_K_M) Qwen3-8B'si.
- Kümeleme/etiketleme `TIGER-Lab/general-verifier` yerine `JUDGE_MODEL` ile yapılır
  (varsayılan: üretici modelin kendisi). Yazar etiketleriyle uyumu aşağıdaki tabloda.
- Cevaplar `--max-tokens` (128) ile sınırlıdır.
- Entropy olasılıkları sıcaklıkla ölçeklenir, top-k/top-p süzmesi uygulanmaz.
- Küçük koşularda (n < 100) AUROC çok gürültülüdür.
- Yalnızca Qwen (ChatML) modelleri; `qwen3:4b` "thinking" sürümü olduğundan uygun değil.

### Hakem modelinin güvenilirliği

`python scripts/judge_check.py` (`--dataset csqa`), `qwen3:8b` hakem, 60'ar örnek, yazarların
Qwen verisi, her sınıftan eşit sayıda:

| Veri | Doğru/yanlış uyumu | Aynı/farklı küme uyumu |
|---|---|---|
| TriviaQA | 59/60 | 51/60 |
| CSQA | 48/60 | 38/60 |

TriviaQA'da etiketler yazarlarınkine yakın; kümeleme daha gürültülü. CSQA'da (özellikle kümeleme)
zayıf, bu yüzden yerel CSQA sonuçlarına güvenmeyin. Yazar etiketleri de kusursuz olmayabilir.

**Bellek:** terminalde `run` sürerken "Canlı deneme" sekmesini kullanmayın; llama.cpp modelin
ikinci bir kopyasını (~5 GB) yükler.

Yazar reposunda lisans dosyası yoktu; indirilen veri `data/` altında kalır ve git'e eklenmez.
