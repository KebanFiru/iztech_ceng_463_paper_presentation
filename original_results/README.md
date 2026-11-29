# Orijinal makalenin sonuçları (yeniden üretim)

Makale: **Semantic Energy: Detecting LLM Hallucination Beyond Entropy**, Ma ve ark., [arXiv:2508.14496](https://arxiv.org/abs/2508.14496).
Yazarların reposu: <https://github.com/MaHuanAAA/SemanticEnergy>

Bu klasör **orijinal makaleye** aittir: veriler yazarların yayımladığı ara çıktılardır
(`cache_data.tar.gz`: cevaplar, logitler, etiketler, kümeler). Grafikler ve CSV'ler bu veriden
**bizim kodumuzla yeniden hesaplanmıştır**; makaleden kopyalanmış şekiller değildir.
`paper_*` sütunları ve "paper" çubukları makalede bildirilen değerlerdir.

## Tablo 1

| Model / veri | Yöntem | AUROC (makale → biz) | AUPR | FPR@95 |
|---|---|---|---|---|
| Qwen3-8B / Chinese SimpleQA | energy_notebook | 76.1 → 75.7 | 61.4 → 60.6 | 74.6 → 74.0 |
| Qwen3-8B / Chinese SimpleQA | entropy | 71.6 → 70.7 | 53.6 → 51.6 | 77.0 → 80.2 |
| Qwen3-8B / TriviaQA | energy_notebook | 74.8 → 79.0 | 79.2 → 83.1 | 74.7 → 69.5 |
| Qwen3-8B / TriviaQA | entropy | 69.6 → 71.2 | 73.5 → 74.6 | 79.1 → 76.0 |
| ERNIE-21B-A3B / Chinese SimpleQA | energy_notebook | 80.2 → 80.2 | 77.5 → 77.5 | 65.0 → 65.0 |
| ERNIE-21B-A3B / Chinese SimpleQA | entropy | 77.4 → 77.3 | 73.2 → 73.1 | 70.9 → 70.9 |
| ERNIE-21B-A3B / TriviaQA | energy_notebook | 81.0 → 81.0 | 89.9 → 89.9 | 63.7 → 63.7 |
| ERNIE-21B-A3B / TriviaQA | entropy | 75.1 → 75.2 | 85.0 → 85.1 | 69.9 → 69.9 |

![AUROC](table1_auroc.png)

![Tek kümeli sorular](table2_auroc.png)

## Dosyalar

- `tables_1_2.csv`: Tablo 1 ve 2, makale ve yeniden üretim
- `all_methods.csv`: bizim eklediğimiz kontrol skorları dahil tüm yöntemler
- `table*_*.png`: karşılaştırma grafikleri
- `curves_*.png`: ROC, Precision-Recall ve skor dağılımları

Yorum ve sınırlılıklar: [../docs/OZET.md](../docs/OZET.md)

Yeniden üretmek için: `scripts/finish.sh`
