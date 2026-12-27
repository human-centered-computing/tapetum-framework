# RetinexNet — RetinexNet-Dataset model ağırlıkları

Standart yol: `models/RetinexNet/RetinexNet-Dataset/checkpoints/`.

- `Decom/`: DecomNet ağırlıkları.
- `Relight/`: RelightNet ağırlıkları.
- `Resume/`: Eğitime devam etmek için kayıtlar.
- `protocol.json`, `Hyperparameters.json`, `complete.json`: Gerçek eğitim koşulları, kaynak izi ve tamamlanma kayıtları.

Veri seti: 485 gerçek LOL-v1 ve 1.000 sentetik BrighteningTrain eğitim çifti, 15 LOL-v1 test çifti. Ayrıntılar: [veri seti belgesi](../../../../datasets/RetinexNet-Dataset/README-TR.md).

Result modunda ağırlıklar burada, değerlendirme çıktıları `results/RetinexNet/RetinexNet-Dataset/` altında saklanır. Test modunda ağırlıklar ve değerlendirme tarihli ayrı bir `tests/RetinexNet/RetinexNet-Dataset/` denemesinde kalır. Boş klasörler eğitilmiş model anlamına gelmez. Başka veri setinin ağırlıkları buraya aktarılmaz.
